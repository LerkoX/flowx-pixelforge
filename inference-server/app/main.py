"""FlowX 推理服务 = 远程能力运行时（ComfyUI 语义的公共能力层）。

接口：
- 系统：/health、/gpu（NVML 硬件指标：利用率/温度/功耗/风扇/PCIe/时钟）、
  /metrics/history（服务端采样历史：监控页图表数据源）、/monitor（监控页）、
  /images/{id}（PNG 下载 / thumb 缩略图）、/videos/{id}（mp4 下载）、
  POST /images（图片上传）、POST /videos（视频上传，字节入站 + 返回服务端路径）、
  /gc（清对象仓库+缓存）、/model/unload（显式卸载常驻模型，等价 model.unload 算子）
  /model/policy（读/写显存淘汰策略旋钮，运维节点 vram-ops 用）
- 能力运行时（同步）：/ops（列出算子）、/op（单算子）、/graph（整图执行，带缓存）
- 能力运行时（异步）：POST /jobs 提交 → GET /jobs/{id} 轮询状态/进度 →
  POST /interrupt 取消；视频等分钟级任务走此通道（同步 HTTP 会超时）

新增能力不再动本文件：算子全部由节点包携带 server_op.py 经 POST /admin/plugins
自注册（见节点仓 flowx-pixelforge-nodes 的 */server_op.py）；本服务只保留引擎/对象仓库/任务体系/模型管理
与插件机制本身。
"""
import gc as _gc  # 别名：与下方 /gc 端点函数名冲突
import asyncio
import io
import os
import queue
import re
import sys
import threading
import time

# 显存分配器换 expandable_segments：虚拟内存映射让空闲段可原地扩展/合并，
# 根治长跑服务的碎片化 OOM（"已淘汰全部可淘汰仍不足"但空闲总量够的假性 OOM，
# exec 880 的 1152x2016 VAE 解码事故）。必须在 import torch 之前设置——
# 分配器配置在首次 CUDA 初始化时锁定，之后改环境变量无效。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from . import engine, events, ext_engines, gpu_probe, lease, metrics_history, ops, plugins, policy, preview, sniff, sys_probe
from . import model_manager as _mm
from .jobs import JobManager
from .model_manager import OFFLOAD_MODE, QUANTIZATION, ModelManager
from .object_store import ObjectStore
from .object_cache import from_env as _disk_cache_from_env
from .checkpoints import from_env as _checkpoints_from_env, CheckpointError
from .registry import Registry

TOKEN = os.environ.get("INFERENCE_TOKEN", "")
if not TOKEN:
    # 硬依赖（算子全面插件化起）：核心不再内置任何算子，全部经节点包
    # server_op.py → POST /admin/plugins 自注册；无 token 时 /admin/* 关闭，
    # 服务启动后注册表为空、任何节点都跑不动，等价不可用——宁可启动即失败。
    raise RuntimeError(
        "INFERENCE_TOKEN 未配置：算子已全面插件化（节点包 server_op.py 经 "
        "/admin/plugins 自注册），无 token 时 /admin/* 关闭、服务无任何算子可用。"
        "请设置 INFERENCE_TOKEN 环境变量后重启，并在流水线节点的 service_token "
        "参数填入同一值。")
VIDEO_DIR = os.environ.get("VIDEO_DIR", "/videos")
# 视频上传落盘目录（POST /videos）：load-video 节点把 FlowX 侧本地视频经此送入
# 服务端，随后由 video.load 算子解码成 VIDEO 对象；与 VIDEO_DIR（对象 mp4 落盘）
# 分开——上传物是「原片」，对象目录是「仓库产物」，两者生命周期不同。
VIDEO_INPUT_DIR = os.environ.get(
    "VIDEO_INPUT_DIR", os.path.join(os.environ.get("INPUT_DIR", "/input"), "videos"))
# 插件算子目录：默认放 MODELS_DIR 下（bind-mount 持久化，重建容器不丢）
PLUGINS_DIR = os.environ.get("PLUGINS_DIR", "/models/plugins.d")
# 监控页等静态资源（GET /monitor）；随 COPY app/ 进镜像，按本文件路径定位
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
# 插件算子名 -> {"file": 文件名, "sha256": 内容哈希}；/ops 透出供客户端版本比对
plugin_ops = {}
# 路由归属簿（契约 v2）：文件名 → 该插件已注册的路由对象列表。
# 与 plugin_ops 同理：重传删减路由时摘旧、DELETE 插件时摘除。
plugin_routes = {}
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "32")) * 1024 * 1024
# 视频上传另有体积上限（原片动辄数百 MB，不宜与图片共用 32MB 闸门）
MAX_VIDEO_UPLOAD_BYTES = int(os.environ.get("MAX_VIDEO_UPLOAD_MB", "512")) * 1024 * 1024

app = FastAPI(title="flowx-inference-server")
models = ModelManager()
store = ObjectStore(ttl_seconds=int(os.environ.get("OBJECT_TTL_SECONDS", "3600")),
                    video_dir=VIDEO_DIR,
                    # B2：孤儿对象回收（租约结束 + 龄期超限 → 回收）。
                    # 实测环境 OBJECT_TTL_SECONDS=86400（24h），没有这层回收的话，
                    # 上一轮流水线留下的 model/clip/vae 视图能把 7.4GB 常驻条目
                    # 钉一整天（exec 795：靠人工 model.unload 才松开）。
                    lease_alive=lambda lid: models.leases.is_active(lid),
                    # 300s：配合 _auto_reclaim 后台线程，执行结束后 ~5 分钟即归还显存。
                    # 太短会削掉"续跑窗口"（execution continue 依赖 success 节点的输出对象）。
                    orphan_ttl_seconds=int(os.environ.get(
                        "OBJECT_TTL_ORPHAN_SECONDS", "300")),
                    # P0 磁盘缓存（默认关）：重启后对象可回载，见 object_cache.py
                    disk_cache=_disk_cache_from_env(VIDEO_DIR))
# P1 显式存档：checkpoint-save/restore 节点与 /checkpoints API
checkpoints = _checkpoints_from_env(store, store.disk_cache, VIDEO_DIR)
# 模型淘汰联动：LRU 顶掉的管道仍被对象仓库的 model/clip/vae 视图钉住，
# 必须在 evict 时按对象身份断开引用（先断引用后 GC，见 ModelManager._evict_if_needed）
models.on_evict = lambda pipe: store.discard_where(lambda d: d is pipe)
# 反向保护：对象仓库仍引用的常驻条目视同执行中 pin，淘汰计划跳过
# （并发加载竞态：后完成的大模型入驻检查不得淘汰先完成、对象已被下游
# 绑定待消费的模型——exec442 的 InstantID CN 误杀事故）
# B2 修正（exec 795）：只保护**本租约**创建的对象。原先不看租约，把上一轮/另一条
# 流水线遗留的 model/clip/vae 视图也当“不可淘汰”（配上 24h 对象 TTL ⇒ flux 的
# 7.4GB 常驻条目钉了一整天，与 SDXL+CN 一起把 8GB 顶爆）。跨租约的保护由
# lease.keys_of_others 负责，不靠这一层。
models.extra_pinned = lambda: models.keys_of(
    store.referenced_data(lease.current()))
# 显存护栏注入引擎：算子执行期间 pin 在用模型（淘汰跳过），OOM 时淘汰非在用条目后重试
engine.set_vram_guard(_mm.VramGuard(models))
registry = Registry()
os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(VIDEO_INPUT_DIR, exist_ok=True)


def auth(authorization: str = Header(default="")):
    if TOKEN and authorization != f"Bearer {TOKEN}":
        raise HTTPException(status_code=401, detail="invalid token")


def _route_registrar():
    """插件契约 v2：register_routes(add_route) 的实参工厂（每个插件一个，
    回滚只影响自己）。/ext/ 前缀与 auth 挂接在 RouteRegistrar 里强制。"""
    return plugins.RouteRegistrar(app, auth, Depends)


def admin_auth(authorization: str = Header(default="")):
    """管理接口闸门：TOKEN 未配置时整个 /admin/* 不可用（404 而非 401，
    避免暴露能力存在性）；配置后与 auth 同规则。代码上传=远程执行能力，
    公网隧道场景必须配 token 才允许开启。"""
    if not TOKEN:
        raise HTTPException(status_code=404, detail="admin API disabled "
                            "(set INFERENCE_TOKEN to enable)")
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(status_code=401, detail="invalid token")


def _bind_lease(x_flowx_lease: str):
    """X-FlowX-Lease 头 → 当前线程租约绑定 + 活动刷新（TTL 滑动）。
    返回净化后的租约 id（无头/非法 → None，调用方行为与租约机制引入前一致）。"""
    lid = lease.sanitize(x_flowx_lease)
    lease.bind(lid)
    if lid:
        models.leases.touch(lid)
    return lid


# ---------- 插件算子（启动扫描 + 运行时上传热加载） ----------

# 启动扫描：plugins.d 下既有插件全量注册（核心不再内置算子，reserved 恒为空集，
# 保留参数位防未来重新引入核心算子时失去防遮蔽告警）
_core_ops = set(registry._ops)
for _fn, _op_names in plugins.scan_plugins(
        PLUGINS_DIR, registry, reserved=_core_ops,
        route_registrar_factory=_route_registrar).items():
    _p = os.path.join(PLUGINS_DIR, _fn)
    with open(_p, "rb") as _f:
        _h = plugins.sha256_of(_f.read())
    for _n in _op_names:
        plugin_ops[_n] = {"file": _fn, "sha256": _h}


class PluginUpload(BaseModel):
    filename: str
    content: str
    sha256: str
    force: bool = False  # 显式接管跨文件重名算子（默认拒绝 409）


# 上传互斥锁（2026-11-20 并发修复）：同族多节点并发 ensure_plugin 时，
# load_plugin 的「实例属性遮蔽 registry.register + del 恢复」非线程安全——
# 请求 A 摘除后请求 B 的 del 报 AttributeError（500），算子注册丢失。
_UPLOAD_LOCK = threading.Lock()


@app.post("/admin/plugins", dependencies=[Depends(admin_auth)])
def upload_plugin(p: PluginUpload):
    with _UPLOAD_LOCK:
        return _upload_plugin_locked(p)


def _upload_plugin_locked(p: PluginUpload):
    """上传插件（节点自注册通道）：hash 校验 → 语法检查 → 原子落盘 → 热加载。
    加载失败回滚文件；同文件重传为幂等更新；
    跨文件重名/遮蔽核心算子默认 409（全量回滚），force=true 显式接管
    （归属簿转移；旧文件仍在盘上，重启扫描顺序可能改变归属，建议尽快删除旧文件）。"""
    content = p.content.encode("utf-8")
    if plugins.sha256_of(content) != p.sha256:
        raise HTTPException(status_code=400, detail="sha256 mismatch")
    # ---------- 上传通道守卫（2026-11-16 用户纪律）----------
    # 只接受节点自注册：文件名必须带版本戳（<family>_<hash12>.py）。
    # 裸名文件（wan.py 等）= ssh 直传/手工拷贝，一律 403。
    _fam = plugins._family_of(p.filename)
    if _fam is None:
        raise HTTPException(
            status_code=403,
            detail=f"上传被拒：'{p.filename}' 不带版本戳。插件只能由节点"
                   f"运行时自注册（ensure_plugin 内容寻址命名）。部署请走"
                   f" deploy-nodes.sh；改服务端代码请走 git pull + restart。")
    # 版本守卫：同族已有更新的版本戳时拒绝旧版（防旧节点包顶掉新版）
    _ver = plugins._parse_op_version(content)
    if _ver:
        for _f in os.listdir(PLUGINS_DIR):
            if not _f.endswith(".py") or not _f.startswith(_fam + "_"):
                continue
            _m = re.match(rf"{_fam}_([0-9a-f]{{12}})\.py$", _f)
            if _m and _m.group(1) > _ver:
                raise HTTPException(
                    status_code=409,
                    detail=f"版本守卫：{_fam} 已有更新的插件 {_m.group(1)}"
                           f"（本次 {_ver}）。旧版本不允许覆盖新版——请对"
                           f"所有 {_fam} 族节点重新 node import 后重试。")
    err = plugins.check_plugin_source(p.filename, content)
    if err:
        raise HTTPException(status_code=400, detail=err)
    os.makedirs(PLUGINS_DIR, exist_ok=True)
    path = os.path.join(PLUGINS_DIR, p.filename)
    backup = None
    if os.path.isfile(path):
        with open(path, "rb") as f:
            backup = f.read()
    # tmp 名必须按请求唯一（2026-11-20 并发竞态修复）：同族多个节点并发
    # ensure_plugin 会上传同名文件，旧实现 tmp 名固定为 path+".tmp"，
    # 请求 A 刚写完 tmp、请求 B 的 os.replace 已把它搬走 → A 的 replace
    # 报 FileNotFoundError（500），节点侧 unknown op 连锁失败。
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as f:
        f.write(content)
    os.replace(tmp, path)
    before = dict(registry._ops)  # 注册表快照（Op 对象不可变，浅拷贝足够）
    rr = _route_registrar()
    try:
        claimed = plugins.load_plugin(path, registry, route_registrar=rr)
    except Exception as e:
        # 回滚：恢复旧文件或删除；注册表全量恢复快照
        registry._ops.clear()
        registry._ops.update(before)
        sys.modules.pop(plugins.plugin_module_name(p.filename), None)
        if backup is not None:
            with open(path, "wb") as f:
                f.write(backup)
        else:
            os.unlink(path)
        raise HTTPException(status_code=400,
                            detail=f"plugin load failed (rolled back): {e}")
    # 幽灵归属（A1）：归属簿写的文件已不在盘上（手工 rm 后未重启）⇒ 不算冲突，
    # 否则新文件被"已删除的文件"假 409 拦住、且 DELETE 反 404 清不掉。这里只在
    # **本地视图**里剔除幽灵（不动全局 plugin_ops，失败路径必须零副作用）。
    stale = plugins.stale_owners(claimed, p.filename, plugin_ops, PLUGINS_DIR)
    stale_set = set(stale)
    if stale:
        print(f"[plugins] WARN: {p.filename} 发现幽灵归属 {stale}"
              f"（归属簿指向已不存在的文件）——本次视为空闲，接管后清理", flush=True)
    owner_view = {k: v for k, v in plugin_ops.items() if k not in stale_set}
    before_view = {k: v for k, v in before.items() if k not in stale_set}
    conflicts = plugins.detect_conflicts(claimed, p.filename, owner_view, before_view)
    if conflicts and not p.force:
        # 冲突拒绝：注册表 + 路由 + 文件 + 模块缓存全量回滚，409 报明归属
        registry._ops.clear()
        registry._ops.update(before)
        rr.rollback()
        sys.modules.pop(plugins.plugin_module_name(p.filename), None)
        if backup is not None:
            with open(path, "wb") as f:
                f.write(backup)
        else:
            os.unlink(path)
        raise HTTPException(status_code=409, detail={
            "error": "op conflicts (rolled back)",
            "conflicts": conflicts,
            "hint": "同文件重传为幂等更新；确需接管其他文件的算子请显式传 "
                    "force=true（接管后建议删除旧文件，避免重启扫描顺序漂移）"})
    h = plugins.sha256_of(content)
    took_over = [c["op"] for c in conflicts]  # force 路径才有
    if took_over:
        print(f"[plugins] WARN: {p.filename} force 接管算子 {took_over}；"
              f"旧文件仍在盘上，重启后归属按扫描顺序可能漂移，建议删除旧文件",
              flush=True)
    # 归属簿对账（A2）：摘除本文件"上次声明、这次不再声明"的陈旧算子（旧实现从不摘，
    # 改名后旧算子永久留在注册表），再登记本次声明的归属。
    rep = plugins.reconcile(p.filename, claimed, registry, plugin_ops, sha256=h)
    if rep["stale_removed"]:
        print(f"[plugins] {p.filename} 摘除陈旧算子 {rep['stale_removed']}", flush=True)
    # 路由归属簿对账：重传同文件时先摘旧路由再登记本次新增（路由无 reconcile，
    # 全靠这里的“全摘旧、登全部新”保证不残留）
    for _r in plugin_routes.pop(p.filename, []):
        try:
            app.router.routes.remove(_r)
        except ValueError:
            pass
    plugin_routes[p.filename] = list(rr.added)
    # 幽灵条目：文件已不在盘上；本次没接着声明的名字，注册表里也要摘掉（避免无主算子）
    adopted = []
    for n in stale:
        if n in set(claimed):
            adopted.append(n)
        else:
            registry._ops.pop(n, None)
            plugin_ops.pop(n, None)
    print(f"[plugins] uploaded {p.filename} -> {claimed}", flush=True)
    routes_added = [getattr(r, "path", "?") for r in rr.added]
    if routes_added:
        print(f"[plugins] {p.filename} routes -> {routes_added}", flush=True)
    return {"plugin": p.filename, "ops": claimed, "sha256": h,
            "routes": routes_added,
            "took_over": took_over, "stale_removed": rep["stale_removed"],
            "adopted_stale": sorted(adopted)}


@app.get("/admin/plugins", dependencies=[Depends(admin_auth)])
def list_plugins():
    files = {}
    for name, info in plugin_ops.items():
        ent = files.setdefault(info["file"], {"sha256": info["sha256"], "ops": [],
                                              "missing_file": True})
        ent["ops"].append(name)
        if os.path.isfile(os.path.join(PLUGINS_DIR, info["file"])):
            ent["missing_file"] = False
    return {"plugins_dir": PLUGINS_DIR, "plugins": files}


@app.delete("/admin/plugins/{filename}", dependencies=[Depends(admin_auth)])
def delete_plugin(filename: str):
    """卸载插件：删文件 + 从注册表摘除其算子（被引用中的执行不受影响）。"""
    if os.path.basename(filename) != filename:
        raise HTTPException(status_code=400, detail="bad filename")
    path = os.path.join(PLUGINS_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="plugin not found")
    removed = [n for n, info in list(plugin_ops.items())
               if info["file"] == filename]
    for n in removed:
        registry._ops.pop(n, None)
        plugin_ops.pop(n, None)
    old = plugin_routes.pop(filename, [])
    removed_routes = [getattr(r, "path", "?") for r in old]
    for r in old:
        try:
            app.router.routes.remove(r)
        except ValueError:
            pass
    os.unlink(path)
    out = {"deleted": filename, "unregistered": removed}
    if removed_routes:
        out["routes_removed"] = removed_routes
    return out


# ---------- schemas ----------

class OpReq(BaseModel):
    name: str
    inputs: dict = Field(default_factory=dict)

class GraphReq(BaseModel):
    nodes: dict

class JobReq(BaseModel):
    """异步任务提交：nodes 非空 = graph 任务；否则 name = op 任务。"""
    nodes: dict | None = None
    name: str | None = None
    inputs: dict = Field(default_factory=dict)

class InterruptReq(BaseModel):
    job_id: str | None = None


class EngineRegisterReq(BaseModel):
    name: str
    kind: str = "sidecar"
    pid: int | None = None
    port: int | None = None
    vram_mb: int = 0
    health_url: str = ""
    release_url: str = ""
    auto_release: bool = True
    meta: dict = Field(default_factory=dict)


class EngineNameReq(BaseModel):
    name: str = ""


class EngineReserveReq(BaseModel):
    """sidecar 启动闸门（2027-01）：预留显存，不足时 LRU 释放其它引擎 / 淘汰 torch 模型。"""
    name: str = ""
    need_vram_mb: int = 0
    exclude: list = []
    evict_torch: bool = True       # 允许淘汰无租约 torch 模型
    busy_check: bool = True        # 跳过有任务在跑的 sidecar
    margin_mb: int | None = None


# ---------- 系统端点 ----------

@app.get("/health")
def health(modules: int = 0):
    """健康检查 + 显存治理诊断（dev-plan §21.3 任务 1/3/4 的数据源）。

    vram_free_mb / resident_models 供 inference-ensure 的显存闸门（min_vram_mb）判断；
    resident_details 给每个常驻条目的体积估算与在用状态；degraded 记录 OOM 自愈史。

    B1 新增（exec 795 事故）：`vram_oversubscribed` / `vram_oversub_ratio` /
    `vram_headroom_mb`（物理口径真余量）/ `vram_budget_mb`（按 offload 分账后的
    显存预算）。为什么必须加：WSL2/WDDM 下 CUDA 超订**不报 OOM**，旧的
    `vram_low`（乐观口径 driver_free + reclaimable）在兜底态下被缓存掩盖成
    false、status 恒 ok —— 跑了 100 分钟的 PCIe 抖动没有任何接口能看出来。
    `?modules=1` 额外返回 `module_map`（每个常驻条目的顶层组件在哪个设备上，
    用于实锤 offload 到底有没有把 text_encoder/vae 搬下车）。
    """
    info = {"status": "ok", "cuda_available": torch.cuda.is_available(),
            "resident_models": models.resident(),
            "resident_details": models.details(),
            "offload_mode": OFFLOAD_MODE, "quantization": QUANTIZATION,
            "max_resident_models": _mm.MAX_RESIDENT,
            "vram_budget_eviction": _mm.VRAM_BUDGET,
            "vram_reserve_mb": _mm.VRAM_RESERVE_MB,
            "vram_strict": _mm.KNOBS.get("vram_strict", 0),
            "offload_floor_mb": _mm.KNOBS.get("offload_floor_mb"),
            "degraded": engine.oom_state()}
    try:  # 版本可观测性（验收/排障时要确认跑的是哪套 diffusers/torch）
        import diffusers as _diffusers
        info["diffusers_version"] = _diffusers.__version__
    except Exception:  # pragma: no cover
        pass
    info["torch_version"] = torch.__version__
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        reserved = allocated = 0
        try:
            reserved = torch.cuda.memory_reserved(0)
            allocated = torch.cuda.memory_allocated(0)
        except Exception:  # pragma: no cover - 老驱动/异常时忽略
            pass
        reclaimable = max(0, reserved - allocated)
        info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            # vram_free_mb = 驱动余量 + 本进程可回收缓存（"下一个模型能用多少"）。
            # 采样后驱动余量常为 0（缓存分配器留着复用），只看它会把正常态误报成退化。
            "vram_free_mb": round((free + reclaimable) / 1024**2),
            "vram_total_mb": round(total / 1024**2),
            "vram_driver_free_mb": round(free / 1024**2),
            "vram_reclaimable_mb": round(reclaimable / 1024**2),
            "vram_process_reserved_mb": round(reserved / 1024**2),
            "vram_process_allocated_mb": round(allocated / 1024**2),
            "resident_weights_mb": round(models.resident_weights() / 1024**2),
        })
        # 可用量低于 reserve 视为退化态（采样会走 host memory 兜底 → 分钟级/步）
        info["vram_low"] = (free + reclaimable) < _mm.VRAM_RESERVE_MB * 1024**2
        if info["vram_low"]:
            info["status"] = "degraded"
        # B1：物理口径（兜底态检测）——与上面的乐观口径互补，不替代
        occ = models.occupancy()
        info.update({
            "vram_oversubscribed": occ["oversubscribed"],
            "vram_saturated": occ["saturated"],
            "vram_oversub_ratio": occ["oversub_ratio"],
            "vram_headroom_mb": round(occ["headroom_bytes"] / 1024**2),
            "vram_budget_mb": round(models.vram_budget_bytes() / 1024**2),
        })
        if occ["oversubscribed"]:
            # 超订态：采样正在经 PCIe 从主机内存取权重，必须显式报出行来
            # （否则前端与闸门都把这种“静默退化”当健康，exec 795 教训）
            info["status"] = "degraded"
        if modules:
            info["module_map"] = {k: models.module_map(k)
                                  for k in models.resident()}
    # 外部引擎（tela / magi2 等 sidecar）资源账本：不入 torch 口径，单列透出。
    try:
        info["external_engines"] = ext_engines.snapshot(probe=True, max_age=2.0)
        info["external_vram_mb"] = ext_engines.total_vram_mb()
        info["external_reservations"] = ext_engines.reservations()
    except Exception as e:  # noqa: BLE001 - 观测失败不拖垮 /health
        info["external_engines"] = []
        info["external_vram_mb"] = 0
        info["external_reservations"] = []
        info["external_engines_error"] = str(e)[:200]
    return info


@app.get("/engines", dependencies=[Depends(auth)])
def list_engines():
    """外部引擎登记簿 + 实时探活（tela / magi2 等 sidecar 的统一观测视图）。"""
    return {"engines": ext_engines.snapshot(probe=True, max_age=2.0),
            "total_vram_mb": ext_engines.total_vram_mb()}


@app.post("/engines/register", dependencies=[Depends(auth)])
def register_engine(req: EngineRegisterReq):
    """插件/运维登记外部引擎（按 name 幂等 upsert）。"""
    try:
        entry = ext_engines.register(
            req.name, kind=req.kind, pid=req.pid, port=req.port,
            vram_mb=req.vram_mb, health_url=req.health_url,
            release_url=req.release_url, auto_release=req.auto_release,
            meta=req.meta)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return entry


@app.post("/engines/unregister", dependencies=[Depends(auth)])
def unregister_engine(req: EngineNameReq):
    removed = ext_engines.unregister(req.name or None)
    return {"removed": removed}


@app.post("/engines/reserve", dependencies=[Depends(auth)])
def reserve_engine(req: EngineReserveReq):
    """为即将启动的 sidecar 预留显存（不足时 LRU 释放空闲引擎 / 淘汰无租约 torch 模型）。

    插件算子（tela.load / magi2.load）在服务端进程内可直接调 `ext_engines.reserve()`，
    本端点主要给运维/调试与远程编排用。**会真的释放 sidecar 或淘汰模型**，慎用。
    """
    try:
        res = ext_engines.reserve(
            req.name, req.need_vram_mb,
            probe_free=lambda: models._free_bytes(),
            evict_torch=(lambda need: models.evict_for_external(need)) if req.evict_torch else None,
            exclude=tuple(req.exclude or ()),
            busy_check=req.busy_check,
            margin_mb=req.margin_mb)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return res


@app.post("/engines/reservation/cancel", dependencies=[Depends(auth)])
def cancel_reservation(req: EngineNameReq):
    """spawn 失败时回滚预占（register 成功会自动清除同名预占）。"""
    return {"cancelled": ext_engines.cancel_reservation(req.name)}


@app.post("/engines/release", dependencies=[Depends(auth)])
def release_engine(req: EngineNameReq):
    """显式释放外部引擎占用的显存（name 空 = 释放全部可自动释放引擎）。"""
    if req.name:
        return {"results": [ext_engines.release(req.name)]}
    return {"results": ext_engines.release_all()}


@app.on_event("shutdown")
def _release_external_on_shutdown():
    """服务关闭时尽力释放外部引擎显存（不杀进程：sidecar 跨重启复用）。"""
    try:
        res = ext_engines.release_all()
        if res:
            print(f"[shutdown] release external engines: {res}", flush=True)
    except Exception as e:  # noqa: BLE001 - 关闭钩子绝不阻塞退出
        print(f"[shutdown] release external engines failed: {e}", flush=True)


@app.get("/gpu", dependencies=[Depends(auth)])
def gpu_stats():
    """GPU 硬件指标（监控页数据源）：利用率/温度/功耗/风扇 + NVML 口径显存。

    pynvml 为可选依赖：不可用时 available=False，监控页降级只画 /health 的显存区。
    """
    return gpu_probe.snapshot()


@app.get("/monitor")
def monitor_page():
    """监控页面（单文件 HTML，轮询 /health /gpu /leases /jobs 自绘图表）。

    页面本身不带数据所以不设鉴权；数据端点各有 Bearer 闸门，token 在页面内
    输入后存浏览器 localStorage，不经服务端。
    """
    return FileResponse(os.path.join(STATIC_DIR, "monitor.html"),
                        media_type="text/html")


@app.get("/models", dependencies=[Depends(auth)])
def list_models():
    return {"resident_models": models.resident()}


@app.get("/models/files", dependencies=[Depends(auth)])
def list_model_files_endpoint():
    """磁盘模型文件清单（节点 widget 模型名下拉数据源）。
    按 checkpoint/vae/controlnet/upscale/embedding/lora/motion 分类。"""
    return {"files": sniff.list_model_files(_mm.MODELS_DIR,
                                            _mm.LORAS_DIR)}


@app.post("/images", dependencies=[Depends(auth)])
async def upload_image(request: Request):
    """上传图像（原始字节，Content-Type: image/png|jpeg），登记为 IMAGE 对象返回 id。
    供 FlowX 的 load-image 节点把客户端本地图片送入对象仓库。"""
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="empty body")
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"image too large: {len(body)} > {MAX_UPLOAD_BYTES} bytes")
    try:
        pil = Image.open(io.BytesIO(body)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"cannot decode image: {e}")
    oid = store.put("IMAGE", pil, meta={"source": "upload"})
    return {"id": oid, "width": pil.width, "height": pil.height}


@app.post("/videos", dependencies=[Depends(auth)])
async def upload_video(request: Request, filename: str = ""):
    """上传视频（原始字节，Content-Type: video/mp4|octet-stream），落盘到
    VIDEO_INPUT_DIR 并返回**服务端路径**——供 load-video 节点把 FlowX 侧本地视频
    送入服务端（对称于 POST /images）。

    本端点只做字节入站：解码成 VIDEO 对象由 `video.load` 算子完成（算子全面
    插件化后 main.py 不再耦合算子实现）。filename 只用来保留扩展名与可读性，
    落盘名带时间戳前缀，不覆盖既有文件。
    """
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="empty body")
    if len(body) > MAX_VIDEO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"video too large: {len(body)} > {MAX_VIDEO_UPLOAD_BYTES} bytes "
                   f"(raise MAX_VIDEO_UPLOAD_MB to allow bigger uploads)")
    base = os.path.basename(filename or "upload.mp4") or "upload.mp4"
    stem, ext = os.path.splitext(base)
    ext = (ext or ".mp4").lower()
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:80] or "upload"
    name = f"{int(time.time() * 1000)}_{safe}{ext}"
    path = os.path.join(VIDEO_INPUT_DIR, name)
    with open(path, "wb") as f:
        f.write(body)
    print(f"[upload] video {name} ({len(body)} bytes) -> {path}", flush=True)
    return {"path": path, "filename": name, "bytes": len(body)}


# 音频上传落盘目录（POST /audios 的临时中转；ffmpeg 解码后即删）
AUDIO_INPUT_DIR = os.environ.get(
    "AUDIO_INPUT_DIR", os.path.join(VIDEO_INPUT_DIR, "audio"))
# H3 audio VAE 的采样率——上传即重采样到它，AUDIO 对象拿来就能当参考
AUDIO_SAMPLE_RATE = int(os.environ.get("AUDIO_SAMPLE_RATE", "32000"))
MAX_AUDIO_UPLOAD_BYTES = int(os.environ.get("MAX_AUDIO_UPLOAD_MB", "64")) * 1024 * 1024


@app.post("/audios", dependencies=[Depends(auth)])
async def upload_audio(request: Request, filename: str = ""):
    """上传音频（wav/mp3/ogg/m4a 原始字节）→ ffmpeg 解码重采样为
    f32 双声道 @ AUDIO_SAMPLE_RATE → 登记为 AUDIO 对象 {audio, sample_rate}。
    供 FlowX 的 load-audio 节点把客户端本地音频送入对象仓库（H3 Ref2VA 的
    AudioReference 素材；对称于 POST /images）。"""
    import subprocess
    import tempfile

    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="empty body")
    if len(body) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"audio too large: {len(body)} > {MAX_AUDIO_UPLOAD_BYTES} bytes")
    os.makedirs(AUDIO_INPUT_DIR, exist_ok=True)
    base = os.path.basename(filename or "upload.wav") or "upload.wav"
    ext = (os.path.splitext(base)[1] or ".wav").lower()
    src = os.path.join(AUDIO_INPUT_DIR,
                       f"{int(time.time() * 1000)}_up{ext}")
    try:
        with open(src, "wb") as f:
            f.write(body)
        # ffmpeg 解码为 f32le 双声道 PCM（与 video.py 的 _to_pcm16 同一系风格）
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", src,
             "-f", "f32le", "-acodec", "pcm_f32le",
             "-ac", "2", "-ar", str(AUDIO_SAMPLE_RATE), "-"],
            capture_output=True, timeout=300)
        if r.returncode != 0:
            raise HTTPException(
                status_code=400,
                detail=f"cannot decode audio: {r.stderr.decode(errors='replace')[-200:]}")
        import numpy as np
        pcm = np.frombuffer(r.stdout, dtype=np.float32)
        if pcm.size < 2:
            raise HTTPException(status_code=400, detail="decoded audio is empty")
        t = torch.from_numpy(pcm.reshape(-1, 2).T.copy())  # (2, N) f32
    finally:
        try:
            os.unlink(src)
        except OSError:
            pass
    secs = round(t.shape[1] / AUDIO_SAMPLE_RATE, 2)
    oid = store.put("AUDIO", {"audio": t, "sample_rate": AUDIO_SAMPLE_RATE},
                    meta={"source": "upload", "seconds": secs})
    print(f"[upload] audio ({len(body)} bytes) -> AUDIO {oid} "
          f"{secs}s@{AUDIO_SAMPLE_RATE}Hz", flush=True)
    return {"id": oid, "seconds": secs, "sample_rate": AUDIO_SAMPLE_RATE}


@app.get("/audios/{audio_id}", dependencies=[Depends(auth)])
def get_audio(audio_id: str):
    """下载 AUDIO 对象为 wav（f32→s16le PCM 封装）。调试用/节点侧预览用。"""
    import numpy as np
    try:
        item = store.get(audio_id, "AUDIO")["data"]
    except (KeyError, TypeError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    t = item["audio"].clamp(-1.0, 1.0)
    sr = int(item.get("sample_rate") or AUDIO_SAMPLE_RATE)
    pcm16 = (t * 32767.0).to(torch.int16).numpy().T.tobytes()  # (N,2) 交错
    n_ch = t.shape[0]
    # 手工 wav 头（RIFF）
    byte_rate = sr * n_ch * 2
    block = n_ch * 2
    hdr = (b"RIFF" + (36 + len(pcm16)).to_bytes(4, "little") + b"WAVE"
           + b"fmt " + (16).to_bytes(4, "little")
           + (1).to_bytes(2, "little") + n_ch.to_bytes(2, "little")
           + sr.to_bytes(4, "little") + byte_rate.to_bytes(4, "little")
           + block.to_bytes(2, "little") + (16).to_bytes(2, "little")
           + b"data" + len(pcm16).to_bytes(4, "little"))
    return Response(content=hdr + pcm16, media_type="audio/wav")


@app.get("/images/{image_id}", dependencies=[Depends(auth)])
def get_image(image_id: str, index: int = 0, thumb: int = 0):
    """下载图像 PNG；thumb>0 时返回最长边为该像素的 JPEG 缩略图（供节点画布预览）。"""
    try:
        data = store.get(image_id, "IMAGE")["data"]
    except (KeyError, TypeError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    pil = data if not isinstance(data, list) else data[index]
    if thumb > 0:
        pil = pil.copy()
        pil.thumbnail((thumb, thumb))
        buf = io.BytesIO()
        pil.convert("RGB").save(buf, format="JPEG", quality=80)
        return Response(content=buf.getvalue(), media_type="image/jpeg")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/preview/{key}", dependencies=[Depends(auth)])
def get_preview(key: str):
    """采样实时预览帧：key 为异步 job_id（uuid 不可猜）。返回最新一帧 JPEG
    （每 job 只留一帧），X-Preview-Progress 头带进度；无帧 404。
    Studio 从节点 stdout 的 FLOWX_PREVIEW 标记拿到本地址后中转拉取给画布。"""
    frame = preview.BUFFER.get(key)
    if frame is None:
        raise HTTPException(status_code=404, detail="preview frame not found")
    jpeg, progress = frame
    return Response(content=jpeg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-cache",
                             "X-Preview-Progress": f"{progress:.4f}"})


@app.get("/videos/{video_id}", dependencies=[Depends(auth)])
def get_video(video_id: str):
    """下载视频 mp4（对标 /images/{id}）：VIDEO 对象在 put 时已编码落盘。"""
    try:
        data = store.get(video_id, "VIDEO")["data"]
    except (KeyError, TypeError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    path = data.get("path") if isinstance(data, dict) else None
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404,
                            detail="video file missing (expired or not persisted)")
    return FileResponse(path, media_type="video/mp4",
                        filename=os.path.basename(path))


class UnloadReq(BaseModel):
    """target 空 = 全部（便于 curl -X POST .../model/unload -d '{}'）。
    keep：保留清单（仅 target=全部时生效）——卸载除 keep 命中外的所有常驻，
    inference-ensure 清场用（新流水线淘汰它不需要的模型）；匹配语义同
    find_keys（可省略扩展名，支持 vae:/cn: 前缀）；pinned/其它租约持有的
    条目即使不在 keep 里也会跳过。"""
    target: str = ""
    keep: list[str] | None = None


@app.get("/model/policy", dependencies=[Depends(auth)])
def model_policy_get():
    """读显存/淘汰策略旋钮（可写项 + 只读观测项）。

    定位：单流水线串行时的策略实验工具（dev-plan §P1）。并发执行下动旋钮会互相干扰。
    """
    _attach_policy()
    snap = policy.snapshot()
    snap["lease_ttl_seconds"] = lease.LEASE_TTL
    snap["lease_wait_timeout_seconds"] = lease.LEASE_WAIT_TIMEOUT
    snap["offload_mode"] = OFFLOAD_MODE
    snap["quantization"] = QUANTIZATION
    return snap


class PolicyReq(BaseModel):
    """可写旋钮（只传要改的字段）；其它字段视为非法。

    B1/B2/B4 新增（exec 795）：vram_strict / offload_floor_mb /
    object_ttl_orphan_seconds —— 容器是手工 docker run 的，env 改不了，
    这三个旋钮必须能热改（沿用现有的 /model/policy 通道）。
    lease_idle_release_seconds（FIFO 闸门）：租约空闲自动释放秒数。
    """
    max_resident_models: int | None = None
    vram_reserve_mb: int | None = None
    vram_strict: int | None = None
    offload_floor_mb: int | None = None
    object_ttl_orphan_seconds: int | None = None
    lease_idle_release_seconds: int | None = None


@app.post("/model/policy", dependencies=[Depends(auth)])
def model_policy_set(req: PolicyReq):
    """写策略旋钮（写后立即生效：淘汰逻辑每次调用都读模块级常量）。

    body 例：{"vram_reserve_mb": 768} / {"vram_strict": 1}
    （vram_strict=1：物理装不下时拒绝加载而非掉进 host memory 兜底）。
    越界或不可写键 ⇒ 400。参考 GET /model/policy 的当前值。
    """
    _attach_policy()
    patch = {k: v for k, v in (req.model_dump().items() if hasattr(req, "model_dump")
                               else req.dict().items()) if v is not None}
    if not patch:
        writable = sorted(policy.WRITERS) or ["max_resident_models",
                                              "vram_reserve_mb"]
        raise HTTPException(status_code=400, detail="policy: 需至少给一个可写字段"
                            f"（{' / '.join(writable)}）")
    try:
        return policy.update(patch)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _attach_policy():
    """把 model_manager 的模块级旋钮注入 policy（每次调用幂等重挂，防测试替换后失效）。"""
    policy.attach(
        readers={"max_resident_models": lambda: _mm.MAX_RESIDENT,
                 "vram_reserve_mb": lambda: _mm.VRAM_RESERVE_MB,
                 # B1/B2/B4 运行时旋钮（env 给初值；这里可热改，不必重建容器）
                 "vram_strict": lambda: int(_mm.KNOBS.get("vram_strict", 0)),
                 "offload_floor_mb": lambda: int(_mm.KNOBS.get("offload_floor_mb", 0)),
                 "object_ttl_orphan_seconds": lambda: int(
                     store.orphan_ttl_seconds or 0),
                 "lease_idle_release_seconds": lambda: int(
                     lease.IDLE_RELEASE_SECONDS)},
        writers={"max_resident_models": lambda v: setattr(_mm, "MAX_RESIDENT", v),
                 "vram_reserve_mb": lambda v: setattr(_mm, "VRAM_RESERVE_MB", v),
                 "vram_strict": lambda v: _mm.KNOBS.__setitem__(
                     "vram_strict", 1 if int(v) else 0),
                 "offload_floor_mb": lambda v: _mm.KNOBS.__setitem__(
                     "offload_floor_mb", int(v)),
                 "object_ttl_orphan_seconds": lambda v: setattr(
                     store, "orphan_ttl_seconds", int(v)),
                 "lease_idle_release_seconds": lambda v: setattr(
                     lease, "IDLE_RELEASE_SECONDS", float(v))},
    )


@app.post("/model/unload", dependencies=[Depends(auth)])
def model_unload(req: UnloadReq | None = None,
                 x_flowx_lease: str = Header(default="")):
    """显式卸载常驻模型（等价 model.unload 算子；运维/自愈用）。
    body {"target": "majicmixRealistic_v7"} 或 {}（全部）。
    其它活跃租约持有的条目跳过（X-FlowX-Lease 头标识本租约，§43.2）——
    有跳过时响应带 skipped / skipped_reasons / skipped_detail 三键说明原因。"""
    _bind_lease(x_flowx_lease)
    try:
        target = (req.target if req is not None else "") or ""
        keep = (req.keep if req is not None else None) or None
        return ops.model_unload(models, target, keep=keep)
    finally:
        lease.unbind()


# ---------- P0 磁盘缓存开关（默认关） ----------

class DiskCacheReq(BaseModel):
    enabled: bool | None = None
    max_gb: int | None = None


@app.get("/objects/disk-cache", dependencies=[Depends(auth)])
def disk_cache_status():
    return store.disk_cache.stats()


@app.post("/objects/disk-cache", dependencies=[Depends(auth)])
def disk_cache_set(req: DiskCacheReq):
    """磁盘缓存热开关（默认关）：开=put 写穿 + get 磁盘回载；关=纯内存旧语义。
    开启不回填存量内存对象（只影响之后的新 put）。max_gb 调配额。"""
    if req.enabled is not None:
        store.disk_cache.enabled = req.enabled
    if req.max_gb is not None and req.max_gb > 0:
        store.disk_cache.max_bytes = req.max_gb << 30
    print(f"[disk-cache] enabled={store.disk_cache.enabled} "
          f"max={store.disk_cache.max_bytes >> 30}GB", flush=True)
    return store.disk_cache.stats()


# ---------- P1 显式存档 ----------

class CheckpointSaveReq(BaseModel):
    name: str
    object_id: str
    note: str = ""
    overwrite: bool = False


@app.post("/checkpoints", dependencies=[Depends(auth)])
def checkpoint_save(req: CheckpointSaveReq):
    try:
        return checkpoints.save(req.name, req.object_id, req.note, req.overwrite)
    except CheckpointError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/checkpoints", dependencies=[Depends(auth)])
def checkpoint_list():
    return {"checkpoints": checkpoints.list()}


@app.get("/checkpoints/{name}", dependencies=[Depends(auth)])
def checkpoint_get(name: str):
    try:
        return checkpoints.get(name)
    except CheckpointError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/checkpoints/{name}/materialize", dependencies=[Depends(auth)])
def checkpoint_materialize(name: str):
    """从存档创建新的活对象（下游节点零感知，免疫对象仓库重启清空）。"""
    try:
        return checkpoints.materialize(name)
    except CheckpointError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/checkpoints/{name}", dependencies=[Depends(auth)])
def checkpoint_delete(name: str):
    if not checkpoints.delete(name):
        raise HTTPException(status_code=404, detail=f"checkpoint '{name}' not found")
    return {"deleted": name}


@app.post("/gc", dependencies=[Depends(auth)])
def gc():
    # 注意：/gc 只清对象仓库与图缓存，**不卸常驻模型**（历史坑：清了缓存模型照样占显存）；
    # 要腾显存用 /model/unload（或 model.unload 算子）。
    engine.clear_cache()
    n = store.clear()
    # 清了引用还不够：管道组件/offload 钩子互相引用形成循环，
    # 必须 gc.collect 才真正回收（名字里叫 gc 就要做全套）。
    _gc.collect()
    torch.cuda.empty_cache()
    return {"cleared": n}


# ---------- 能力运行时端点（同步） ----------

@app.get("/ops", dependencies=[Depends(auth)])
def list_ops():
    specs = registry.list()
    for s in specs:
        info = plugin_ops.get(s["name"])
        if info:
            s["plugin_hash"] = info["sha256"]
            s["plugin_file"] = info["file"]
    return {"ops": specs}


@app.post("/op", dependencies=[Depends(auth)])
def run_op(req: OpReq, x_flowx_lease: str = Header(default="")):
    """单算子调用；对象端口用 {"$id": uuid} 引用，字面量直接传值。"""
    _bind_lease(x_flowx_lease)
    try:
        try:
            return engine.run_op(store, registry, req.name, req.inputs)
        except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as e:
            # RuntimeError 含显存自愈失败的可执行指引（dev-plan §21.3 任务 3）：
            # 必须作为 detail 回到调用方节点，否则只剩一句 "HTTP 500"
            raise HTTPException(status_code=400, detail=str(e))
    finally:
        lease.unbind()


@app.post("/graph", dependencies=[Depends(auth)])
def run_graph(req: GraphReq, x_flowx_lease: str = Header(default="")):
    """整图执行：拓扑调度 + 跨调用缓存；对象端口用 ["node_id", "port"] 引用。"""
    _bind_lease(x_flowx_lease)
    try:
        try:
            return engine.run_graph(store, registry, {"nodes": req.nodes})
        except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as e:
            raise HTTPException(status_code=400, detail=str(e))
    finally:
        lease.unbind()


# ---------- 能力运行时端点（异步任务） ----------

def _execute_job(kind, payload):
    """job worker 的执行入口：分派到引擎（与同步端点共用缓存与执行锁）。"""
    if kind == "graph":
        return engine.run_graph(store, registry, {"nodes": payload["nodes"]})
    return engine.run_op(store, registry, payload["name"], payload.get("inputs") or {})


# 续租回调（B2）：长任务（如 90 分钟的采样）每次进度心跳刷新租约活跃时间 ——
# 否则租约 TTL 一到就“看似执行结束”，导致本执行的模型失去并发保护、
# 对象仓库把它的对象当孤儿回收（exec 795 采样跑了 5425s，TTL 只有 1800s）。
jobman = JobManager(_execute_job,
                    lease_touch=lambda lid: models.leases.touch_existing(lid))

# 空闲租约自动释放（R3）的“是否有活任务”回调：下沉到 LeaseBook._sweep_locked，
# 让 /model/unload、加载淘汰、闸门判定**所有**路径都能释放僵尸租约。
# 只在闸门判定里做（旧实现）会让执行结束后残留的租约卡住 unload 到 TTL 1800s
# （exec 1188 实测：执行结束 1003s 后手动 unload 仍逐条 skipped）。
models.leases.job_active = jobman.is_lease_active

def _auto_reclaim():
    """空闲自动回收（后台线程，60s 一次）：无活跃任务/租约时回收孤儿对象并归还显存。

    为什么需要（exec 1194~1216 实测）：孤儿对象（带租约、租约已结束）只会在
    `ObjectStore.put()` 顺带清扫时回收 —— 流水线跑完若没有新对象写入，它们就一直
    钉着管道组件与中间张量：unload 后 allocated 仍有 3100MB、reserved 3108MB，
    `del pipe + empty_cache` 收不回（对象仓库还持有引用）。连续几轮后 free 到
    628MB ⇒ 下一轮 VAEEncode 直接 `CUDA driver error: out of memory`，只能重启容器。
    手动 POST /gc 能立刻归零（reserved 99MB），说明**不是真碎片，是没回收的对象**。

    安全边界：有 running/pending 任务或任何活跃租约时**完全不动**（正在跑的执行
    还需要它的对象）；孤儿判定本身也依赖 lease_alive，双保险。
    """
    while True:
        time.sleep(60)
        try:
            if jobman.active_leases() or models.leases.view():
                continue
            n = store.sweep()
            if not n:
                continue
            engine.clear_cache()
            _gc.collect()
            torch.cuda.empty_cache()
            occ = models.occupancy()
            print(f"[auto-reclaim] 回收 {n} 个孤儿对象 → reserved "
                  f"{(occ.get('reserved_bytes') or 0) / 1024**2:.0f}MB / "
                  f"driver_free {(occ.get('driver_free_bytes') or 0) / 1024**2:.0f}MB",
                  flush=True)
        except Exception as e:  # noqa: BLE001 - 后台线程绝不能因单次异常退出
            print(f"[auto-reclaim] 跳过一轮: {e}", flush=True)


threading.Thread(target=_auto_reclaim, daemon=True, name="auto-reclaim").start()


# 指标历史采样：服务端后台线程（2s/帧，环形缓冲 6h），监控页图表数据源；
# 依赖在此装配（对象仓库统计 + 任务队列 + 模型盘占用）
metrics_history.start(store=store, jobman=jobman,
                      disk_paths=[("models", _mm.MODELS_DIR)])


@app.get("/metrics/history", dependencies=[Depends(auth)])
def metrics_history_feed(minutes: int = 60):
    """指标历史回放（监控页图表数据源）：最近 minutes 分钟的采样帧（升序）。

    服务端后台线程常驻采样，页面刷新/未打开期间历史不丢；进程重启清零。
    """
    return metrics_history.history(minutes)


@app.post("/jobs", dependencies=[Depends(auth)])
def submit_job(req: JobReq, x_flowx_lease: str = Header(default="")):
    """提交异步任务（视频等分钟级任务走此通道）：返回 job_id，轮询 GET /jobs/{id}。
    body 二选一：{"nodes": {...}}（graph，同 /graph）或 {"name", "inputs"}（op，同 /op）。
    X-FlowX-Lease 头携带的执行租约随 job 记录，worker 执行期间生效（§43.2）。"""
    lid = _bind_lease(x_flowx_lease)
    try:
        if req.nodes:
            return {"job_id": jobman.submit("graph", {"nodes": req.nodes},
                                            lease=lid),
                    "status": "pending"}
        if req.name:
            return {"job_id": jobman.submit(
                "op", {"name": req.name, "inputs": req.inputs},
                lease=lid),
                    "status": "pending"}
        raise HTTPException(status_code=400,
                            detail="job requires 'nodes' (graph) or 'name' (op)")
    finally:
        lease.unbind()


@app.get("/jobs", dependencies=[Depends(auth)])
def list_jobs():
    """任务队列总览（监控页）：jobs 列表 + queue 汇总（worker 忙闲 / 队头等待）。

    每条 job 带 title（op 名或 graph·N 节点）/ ops / stage（当前节点）/ queue_pos
    （pending 排队位次）/ wait_seconds（排队时长）——旧版只有 kind="graph|op"，
    监控页无法分辨是哪个算子、卡在哪个节点。
    """
    return {"jobs": jobman.list(), "queue": jobman.queue_state()}


@app.get("/jobs/{job_id}", dependencies=[Depends(auth)])
def get_job(job_id: str, x_flowx_lease: str = Header(default="")):
    """任务状态/进度轮询：done 时带 result（同 /graph 返回），failed/cancelled 时带 error。
    轮询也算租约活动（节点每 2s 轮询 = 长任务期间租约 TTL 持续滑动刷新）。"""
    lid = lease.sanitize(x_flowx_lease)
    if lid:
        models.leases.touch(lid)
    try:
        return jobman.get(job_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.websocket("/ws")
async def ws_jobs(websocket: WebSocket, token: str = "", job_id: str = ""):
    """任务事件推送（P1-16）：订阅 job 状态/进度/阶段事件，替代轮询。

    协议：
    - 连接：`/ws?token=<INFERENCE_TOKEN>[&job_id=<id>]`；token 错误关 4401。
      job_id 过滤单个任务；省略则订阅全部任务事件。
    - 连接后立刻发 {"type":"snapshot","job":<当前视图>}（仅带 job_id 时，
      让晚到的订阅者不错过订阅前的状态）。
    - 事件：submitted / running / progress / stage / done / failed / cancelled，
      字段见 jobs.py 发布点；done 带 result（同 GET /jobs/{id}）。
    - 30s 无事件发 {"type":"ping"} 保活（隧道/NAT 空闲断连兜底）。
    - 续租：订阅单个 job_id 时，用 job 自身记录的 lease 随泵循环周期续租
      （WS 等待期间客户端不再轮询 GET /jobs/{id}，加载等无进度阶段租约
      会静止过期——TTL 默认 30min < 冷加载实测 31min+）；全局订阅
      （监控页，无 job_id）不续租。

    客户端纪律（flowx_client.wait_job）：WS 失败/断开/超时一律回退轮询，
    旧服务端（无 /ws）+ 新节点、新服务端 + 旧节点两个方向都必须可用。
    """
    if TOKEN and token != TOKEN:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    q = events.subscribe()
    # 单消费者泵线程（2026-10-19 事故修复）：原实现 asyncio.wait_for(to_thread(q.get),
    # 30s)——wait_for 超时取消不了线程，被遗弃的线程仍阻塞在 q.get 上，会**抢走**
    # 随后到达的事件（done 在 ping 边界 0.1s 级窗口被吞，客户端收到 ping 却永远
    # 等不到 done，真机事故 exec 824）。改为：连接生命周期内只有一个线程读队列，
    # 经 call_soon_threadsafe 转交 asyncio 队列；不存在并发读者，事件不可能被吞。
    loop = asyncio.get_running_loop()
    aq = asyncio.Queue()
    stop = threading.Event()

    # WS 续租：用 job 记录的 lease（非客户端传入，防伪造）；惰性解析——
    # 订阅瞬间 job 可能尚未入库（submit 返回后客户端才连 WS，竞态窗口极小
    # 但存在），解析不到就下一轮泵循环再试。
    ws_lease = [None]

    def _renew_lease():
        if not job_id:
            return
        job = jobman.find(job_id)
        if job is None:
            return
        # 只在任务存活期续租：续租的本义是保护执行中的长任务（TTL 30min <
        # 冷加载/长采样实测，exec 795）。任务到终态后必须停——客户端断开的
        # 检测有一个 ping 周期（30s，隧道下更久）的延迟，这段时间里保活循环
        # 会把已被 lease-release 显式释放的租约重新 touch 复活，排队的执行
        # 被迫白等一轮 idle-release（300s）才能进场（exec 860→861 事故）。
        if job.status not in ("pending", "running"):
            return
        if ws_lease[0] is None:
            ws_lease[0] = job.lease or ""
        if ws_lease[0]:
            models.leases.touch(ws_lease[0])

    def _pump():
        while not stop.is_set():
            try:
                ev = q.get(timeout=30.0)
            except queue.Empty:
                ev = {"type": "ping"}
            _renew_lease()
            loop.call_soon_threadsafe(aq.put_nowait, ev)

    pump = threading.Thread(target=_pump, daemon=True)
    pump.start()
    try:
        if job_id:
            try:
                await websocket.send_json({"type": "snapshot",
                                           "job": jobman.get(job_id)})
            except KeyError:
                await websocket.send_json({"type": "error",
                                           "error": f"job '{job_id}' not found"})
        while True:
            ev = await aq.get()
            if job_id and ev.get("job_id") not in (None, job_id):
                continue
            await websocket.send_json(ev)
    except WebSocketDisconnect:
        pass
    except RuntimeError:
        pass  # 连接已被对端关闭（send 抛 RuntimeError）
    finally:
        stop.set()
        events.unsubscribe(q)


# FIFO 串行化闸门：inference-ensure 排队用（见 lease.GateQueue 注释）
gate = lease.GateQueue()


def _gate_busy(my_lid):
    """闸门占用判定（acquire 的 busy_fn，只在调用者排到队首时执行）。

    1) 先做租约空闲自动释放（R3）：无 running/pending 任务且超过
       IDLE_RELEASE_SECONDS 无活动的租约摘除——流水线结束后 300s 即交还
       闸门，不必等租约 TTL（1800s）；job 的进度心跳会续租，长采样任务
       不会被误判空闲。
    2) 仍有其它活跃租约 → busy；
    3) 其它租约（含无租约脚本）的 running/pending 任务 → busy。
    返回 (busy, detail)。
    """
    active_jobs = [j for j in jobman.list()
                   if j.get("status") in ("pending", "running")]
    busy_job_leases = {j.get("lease") for j in active_jobs} - {None, my_lid}
    # 排在闸门队列本执行之后的等待者：还没拿到闸门，不可能跑任务/加载模型，
    # 不算占用。不排除它们就会死锁——队首等后面的人释放租约，而后面的人
    # 正等队首过闸门（exec 1130/1131 实测：两条流水线互相当 holders，卡 30min）。
    parked = gate.behind(my_lid) - busy_job_leases
    idle_limit = float(lease.IDLE_RELEASE_SECONDS)
    for e in models.leases.view():  # view() 先清扫 TTL 过期租约
        lid = e["lease"]
        if lid == my_lid or lid in busy_job_leases or lid in parked:
            continue  # 自己的 / 有活任务的 / 在队列后面排队的
        if idle_limit > 0 and e["idle_seconds"] > idle_limit:
            if models.leases.release(lid):
                print(f"[lease] idle-released '{lid}'（空闲 "
                      f"{e['idle_seconds']:.0f}s 无任务，闸门判定）", flush=True)
    others = [e for e in models.leases.view()
              if e["lease"] != my_lid and e["lease"] not in parked]
    other_jobs = [j for j in active_jobs if j.get("lease") != my_lid]
    if not others and not other_jobs:
        return False, {}
    return True, {
        "holders": [{"lease": e["lease"], "idle_seconds": e["idle_seconds"],
                     "keys": e["keys"]} for e in others],
        "active_jobs": [{"id": j["id"], "lease": j.get("lease") or "",
                         "status": j["status"], "title": j.get("title", "")}
                        for j in other_jobs],
    }


@app.post("/leases/acquire", dependencies=[Depends(auth)])
def acquire_gate(x_flowx_lease: str = Header(default="")):
    """流水线串行化闸门（FIFO 排队）：inference-ensure 进入流水线前轮询本端点，
    直到 acquired=true 才放行后续节点。

    - 只有队首能获得闸门（后来者即使看到空闲也先入队，FIFO 严格保持）；
    - 获得条件：无其它活跃租约 且 无其它租约的 running/pending 任务
      （判定时顺带做空闲自动释放，见 _gate_busy）；
    - 等待方停止轮询超过 GATE_ENTRY_TTL（默认 120s）其排队条目自动作废；
    - 获得闸门后本执行租约登记入册，后续加载/淘汰受其保护。
    响应：acquired=true；或 acquired=false + position（0=队首等服务空闲，
    >0=前面还有 position 条流水线）+ ahead/holders/active_jobs 明细。"""
    lid = _bind_lease(x_flowx_lease)
    try:
        if lid is None:
            raise HTTPException(
                status_code=400,
                detail="缺少合法 X-FlowX-Lease 头：排队需要执行标识"
                       "（Studio 注入 FLOWX_EXECUTION_ID；命令行直跑请自行保证串行）")
        granted, info = gate.acquire(lid, lambda: _gate_busy(lid))
        return {"acquired": granted, "lease": lid, **info}
    finally:
        lease.unbind()


@app.get("/leases", dependencies=[Depends(auth)])
def list_leases():
    """执行租约观测（dev-plan §43.2）：活跃租约及其持有的常驻条目/空闲时长。
    gate_queue：FIFO 闸门等待队列（队首在前）。"""
    return {"leases": models.leases.view(),
            # 诊断：空闲自动释放是否装上了「是否有活任务」回调（None 时退化为纯 TTL 语义）
            "job_active_hook": models.leases.job_active is not None,
            "active_job_leases": sorted(jobman.active_leases()),
            "gate_queue": gate.view(),
            "lease_ttl_seconds": lease.LEASE_TTL,
            "lease_wait_timeout_seconds": lease.LEASE_WAIT_TIMEOUT,
            "lease_idle_release_seconds": lease.IDLE_RELEASE_SECONDS}


@app.delete("/leases/{lease_id}", dependencies=[Depends(auth)])
def release_lease(lease_id: str):
    """显式释放执行租约（监控页清理僵尸租约）：执行已结束但 TTL 未到期的
    残留租约会挡住 /model/unload（全部条目被视为「其它租约持有」而跳过，
    实机 exec772 事故）。只摘除租约登记、不卸模型——正在执行的算子仍受
    pin 保护；释放后其名下常驻条目失去并发保护，调用前确认对应执行已结束。"""
    if not models.leases.release(lease_id):
        raise HTTPException(status_code=404,
                            detail=f"lease '{lease_id}' 不存在或已过期")
    print(f"[lease] released '{lease_id}'（显式释放，监控页）", flush=True)
    return {"released": lease_id}


@app.post("/interrupt", dependencies=[Depends(auth)])
def interrupt(req: InterruptReq | None = None):
    """取消任务：带 job_id 取消指定任务；空 body 取消当前 running + 全部 pending。
    running 任务在下一个检查点（节点间 / 采样每步）生效。"""
    try:
        return jobman.interrupt(None if req is None else req.job_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
