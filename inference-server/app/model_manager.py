"""模型管理：checkpoint 常驻显存，**显存预算式** LRU 淘汰；按内容嗅探分派管道类。

淘汰策略（dev-plan §21.3 任务 1）：加载前先按 `torch.cuda.mem_get_info()` 的实时余量
与**待加载模型体积估算**（app.vram，读 safetensors header 精确算，不是文件大小）决定
淘汰谁，`MAX_RESIDENT_MODELS` 降为"条目数兜底上限"；执行中的条目 pin 后跳过淘汰
（引擎在算子执行期间 pin 在用模型，见 app.engine）。

加载路径（ROADMAP §1 纪律）：diffusers 目录 from_pretrained / 单文件 from_single_file，
管道类由 app.sniff 按内容嗅探（SD1.x / SDXL / 视频管道），不再写死 StableDiffusionPipeline。
"""
import os
import gc
import threading
import time

import torch
import diffusers

from . import ext_engines, lease, offload, ops, sniff, vram

MODELS_DIR = os.environ.get("MODELS_DIR", "/models")
LORAS_DIR = os.environ.get("LORAS_DIR", "/loras")
# 条目数兜底上限（<=0 表示不限条目数，只看显存预算）
MAX_RESIDENT = int(os.environ.get("MAX_RESIDENT_MODELS", "2"))
# 显存预算式淘汰（VRAM_BUDGET=0 关闭，退回纯条目数 LRU）
VRAM_BUDGET = os.environ.get("VRAM_BUDGET", "1").lower() not in ("0", "false", "no")
# 预留余量：留给采样激活/中间张量/碎片（8GB 卡上 1024MB 约等于一个 SD1.5 半边）
VRAM_RESERVE_MB = int(os.environ.get("VRAM_RESERVE_MB", "1024"))
# 体积估算放大系数：显存占用 = 权重 + CUDA 上下文/缓冲/碎片
VRAM_LOAD_FACTOR = float(os.environ.get("VRAM_LOAD_FACTOR", "1.25"))
# 物理超订硬闸门（exec 795，2026-10-16）：WSL2/WDDM 下 CUDA 超订**不报 OOM**，
# 而是借用主机内存按页取用 —— OOM 自愈护栏（engine._call_op）因此全程失效，
# 采样静默退化到 170~210s/步。1 = 判定"物理上装不下"时**拒绝加载**（抛带指引的
# RuntimeError），不让它掉进兜底；0 = 只打醒目 WARNING（默认，行为兼容）。
# 可用 POST /model/policy {"vram_strict":1} 在运行时打开，无需重建容器。
VRAM_STRICT = os.environ.get("VRAM_STRICT", "0").lower() in ("1", "true", "yes")
# offload=model/sequential 条目**不按权重全量占显存预算**（权重在 CPU，按需搬进卡），
# 只给一个保守 floor 代表"运行时峰值子模块 + 激活"。
# 为什么必须分账（同一次事故）：SDXL 的 offload 条目按全量记是 6616MB×1.25 >
# 整卡 8GB ⇒ 预算条件 `free+freed ≥ need+reserve` **永远不可能满足**，于是每次
# 加载都把其它可淘汰条目全部清空（实测 flux 四条 6470/477/381/123MB 被逐个顶掉），
# 清完它自己也装不下 ⇒ 照样掉进兜底。
OFFLOAD_VRAM_FLOOR_MB = int(os.environ.get("OFFLOAD_VRAM_FLOOR_MB", "1024"))
# 运行时可变旋钮（app.policy 可读可写；env 给初值，POST /model/policy 改）
KNOBS = {"vram_strict": int(VRAM_STRICT), "offload_floor_mb": OFFLOAD_VRAM_FLOOR_MB}
OFFLOAD_MODE = offload.resolve_offload_mode()   # none / model / sequential
QUANTIZATION = offload.resolve_quantization()   # fp8 接口预留，未实现时告警
# M3：图像管道的 VAE 单独转 fp32 防黑图（fp16 解码溢出），代价 ~0.2GB 显存；
# 只作用于 sniff.IMAGE_ARCHS（SD1.x/SDXL），视频管道不动。VAE_FP32=0 关闭。
VAE_FP32 = os.environ.get("VAE_FP32", "1").lower() not in ("0", "false", "no")

# SD3.5（MMDiT 新架构，dev-plan 9.6）：T5-XXL fp16 ~9.5GB，超小内存环境预算，
# 默认弃用（CLIP-L/G 双编码器保底，prompt 理解力打折但管线完整）。
# SD3_USE_T5=1 且内存足够（≥12GB WSL + 错峰/fp8 手段）时再开；
# 节点/算子级可用 use_t5 参数逐次覆盖本默认值（旋钮节点化纪律 #3）。
SD3_CLASS = "StableDiffusion3Pipeline"
SD3_USE_T5 = os.environ.get("SD3_USE_T5", "0").lower() in ("1", "true", "yes")

# 性能旋钮可选值（旋钮节点化：环境变量给默认，算子参数可逐次覆盖）
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
_OFFLOAD_MODES = ("none", "model", "sequential")


def _resolve_dtype(dtype):
    """dtype 旋钮：auto/空 → fp16（Pascal 无 bf16 硬件，fp16 是唯一实用默认）。"""
    if dtype in (None, "", "auto"):
        return "fp16"
    if dtype not in _DTYPES:
        raise ValueError(f"unknown dtype '{dtype}' (expect auto/fp16/bf16/fp32)")
    return dtype


def _resolve_offload(mode):
    """offload 旋钮：auto/空 → 进程级 OFFLOAD_MODE 环境变量。"""
    if mode in (None, "", "auto"):
        return OFFLOAD_MODE
    if mode not in _OFFLOAD_MODES:
        raise ValueError(
            f"unknown offload mode '{mode}' (expect auto/none/model/sequential)")
    return mode


def _resolve_use_t5(use_t5):
    """use_t5 旋钮：auto/空 → 进程级 SD3_USE_T5 环境变量（默认弃用）。"""
    if use_t5 in (None, "", "auto"):
        return SD3_USE_T5
    if isinstance(use_t5, bool):
        return use_t5
    s = str(use_t5).lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"unknown use_t5 '{use_t5}' (expect auto/on/off)")

_EXTENSIONS = (".safetensors", ".ckpt")
_LORA_EXTENSIONS = (".safetensors", ".pt", ".bin")


class ModelManager:
    def __init__(self):
        self._pipes = {}
        self._last_used = {}
        self._archs = {}  # pipe_key -> 管道类名（嗅探结果，供诊断/分派）
        self._adapters = {}  # pipe_key -> set(已加载的 adapter 名)
        self._sizes = {}     # pipe_key -> 估算显存占用（字节，用于预算式淘汰与诊断）
        # pipe_key -> **按 offload 分账后的显存预算占用**（offload 条目只算 floor）；
        # 与 _sizes（权重体积，诊断用）分开：预算判断用 _vram，报告用 _sizes。
        self._vram_sizes = {}
        self._offloads = {}  # pipe_key -> "none"|"model"|"sequential"（诊断/分账依据）
        self._last_oversub_warn = 0.0
        self._estimate_cache = {}  # (path, dtype) -> 估算字节数
        self._pins = set()   # 执行中在用的 key（淘汰跳过；引擎算子执行期间 pin）
        self.leases = lease.LeaseBook()  # 执行租约 → 持有 keys（dev-plan §43.2）
        self._lock = threading.Lock()
        # 淘汰回调 fn(pipe)：装配层注入，用于断开外部引用
        # （如 ObjectStore 中 model/clip/vae 视图持有的管道本体）。
        # 顺序关键：必须先断外部引用，再 gc.collect 才能回收循环引用。
        self.on_evict = None
        # 额外 pinned 集合回调 fn() -> set[key]：装配层注入，把"对象仓库
        # 仍引用的常驻条目"视同执行中 pin——对象未消费就淘汰其管道＝把流水线
        # 下一步要用的模型抽走（exec442：并发加载时 SDXL 入驻检查把先完成的
        # InstantID CN 当 LRU 牺牲品，Apply 取用 control_net 对象报 not found）。
        self.extra_pinned = None

    def keys_of(self, objs) -> set:
        """objs 里哪些是本管理器驻留条目的管道本体 → 返回其常驻 key。
        供 extra_pinned 回调实现：对象仓库 model/clip/vae/control_net 视图的
        data 与驻留管道是同一对象（discard_where 的镜像查询）。
        ⚠️ 不加锁：调用链是 load_*（已持锁）→ _evict_if_needed → extra_pinned
        → 本方法，threading.Lock 不可重入，再加锁即死锁（真机 LoadCN 卡死
        事故）。无锁快照在并发写入时最坏丢一轮保护（降级为旧 LRU 语义），
        不会读到脏引用（对象身份比较 is 总是安全）。"""
        out = set()
        try:
            pipes = list(self._pipes.items())
        except RuntimeError:  # 迭代期并发增删（理论窗口），降级不保护
            return out
        for d in objs:
            for k, p in pipes:
                if d is p:
                    out.add(k)
        return out

    def _attribute(self, key):
        """把常驻条目归入当前租约（dev-plan §43.2；无租约调用为零成本 no-op）。"""
        lid = lease.current()
        if lid:
            self.leases.touch(lid, [key])

    def resolve(self, name: str):
        """按名称在 MODELS_DIR 中定位模型：diffusers 目录 或 safetensors/ckpt 文件
        （可省略扩展名）。返回 (路径, key)。"""
        d = os.path.join(MODELS_DIR, name)
        if os.path.isdir(d):  # diffusers 目录格式（from_pretrained）
            return d, name
        candidates = [name] if name.endswith(_EXTENSIONS) else [name + e for e in _EXTENSIONS]
        candidates.append(name)
        for c in candidates:
            p = os.path.join(MODELS_DIR, c)
            if os.path.isfile(p):
                return p, os.path.splitext(os.path.basename(p))[0]
        available = []
        if os.path.isdir(MODELS_DIR):
            available = sorted(
                [f for f in os.listdir(MODELS_DIR) if f.endswith(_EXTENSIONS)]
                + [f + "/" for f in os.listdir(MODELS_DIR)
                   if os.path.isdir(os.path.join(MODELS_DIR, f))])
        raise FileNotFoundError(
            f"model '{name}' not found in {MODELS_DIR}; available: {available or '(empty)'}"
        )

    def _instantiate(self, path, loader, cls_name, dtype=torch.float16,
                     use_t5=False):
        """按嗅探结果实例化管道（CPU 常驻；不做 offload/上卡，由调用方决定）。
        dtype 为加载精度旋钮；use_t5 仅作用于 SD3（False 时弃用 T5-XXL）。"""
        cls = getattr(diffusers, cls_name, None)
        if cls is None:
            raise ValueError(
                f"diffusers has no pipeline class '{cls_name}' "
                f"(sniffed from '{path}'); 请升级 diffusers 或更换模型")
        if loader == "pretrained":
            # fp16 变体探测：组件带 *.fp16.safetensors 时按 variant 加载，
            # 避免 fp32 权重先全量读内存再转半精度（大模型内存直接翻倍）。
            # 仅 fp16 有社区 variant 惯例，其他精度不按 variant 加载。
            variant = None
            if dtype == torch.float16:
                for _root, _dirs, files in os.walk(path):
                    if any(f.endswith(".fp16.safetensors") for f in files):
                        variant = "fp16"
                        break
            kwargs = {"torch_dtype": dtype}
            if variant:
                kwargs["variant"] = variant
            if cls_name == SD3_CLASS and not use_t5:
                # 弃用 T5-XXL（~9.5GB）：从_pretrained 显式置 None 跳过加载，
                # 管道编码时 T5 支路自动输出空 embed（diffusers 官方支持的用法）
                kwargs["text_encoder_3"] = None
                kwargs["tokenizer_3"] = None
                print("[model-manager] SD3: T5-XXL dropped (use_t5=off, "
                      "CLIP-L/G only)", flush=True)
            return cls.from_pretrained(path, **kwargs)
        return cls.from_single_file(path, torch_dtype=dtype,
                                    safety_checker=None, **self._single_file_kwargs(cls_name))

    @staticmethod
    def _config_candidates():
        """from_single_file 的离线 config 候选目录：MODELS_DIR 顶层 与
        MODELS_DIR/_configs/*（推荐位置：只放 model_index.json + 各组件
        config/tokenizer 文件，不含权重，不进模型下拉清单）。"""
        cands = []
        try:
            entries = sorted(os.listdir(MODELS_DIR))
        except OSError:
            return cands
        for entry in entries:
            cands.append(os.path.join(MODELS_DIR, entry))
        cfg_root = os.path.join(MODELS_DIR, "_configs")
        try:
            for entry in sorted(os.listdir(cfg_root)):
                cands.append(os.path.join(cfg_root, entry))
        except OSError:
            pass
        return cands

    @classmethod
    def _single_file_kwargs(cls, cls_name):
        """from_single_file 的额外参数：传 config=本地 diffusers 目录可完全避开
        hub 配置下载（宿主机 huggingface.co 不可达时的离线兜底——不传时 diffusers
        会去 hub 拉 Lykon/dreamshaper-8 / stabilityai/stable-diffusion-xl-base-1.0
        之类的默认配置，网络被断即 500）。
        在 MODELS_DIR（含 _configs/）下找 _class_name 匹配的 diffusers 目录；
        找不到则返回空 dict，保持原 hub 行为。"""
        import json
        for d in cls._config_candidates():
            idx = os.path.join(d, "model_index.json")
            if not os.path.isfile(idx):
                continue
            try:
                with open(idx, encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                continue
            if meta.get("_class_name") == cls_name:
                print(f"[model-manager] single-file config <- {d}"
                      f"（离线兜底，免 hub 配置下载）", flush=True)
                return {"config": d}
        return {}

    def _apply_offload(self, pipe, mode=None):
        """按 offload 模式应用显存治理；mode=None 时用进程级 OFFLOAD_MODE；
        none 时直接上卡。"""
        mode = mode or OFFLOAD_MODE
        if mode == "sequential":
            # 逐层搬移（最省显存，吞吐最低）；调用后不得再 pipe.to("cuda")
            pipe.enable_sequential_cpu_offload()
        elif mode == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")
        return pipe

    def load(self, name: str, dtype="auto", offload="auto", use_t5="auto"):
        """加载模型到显存（幂等：已常驻则直接返回）。返回 (model_id, newly_loaded)。
        dtype/offload/use_t5 为性能旋钮（auto 继承进程级环境变量）；全默认时缓存键
        即模型名（历史行为），任一显式指定则缓存键扩展为 '名字|dtype=..|offload=..|t5=..'，
        同模型不同旋钮 = 独立常驻条目（同一 LRU 管理）。"""
        path, key = self.resolve(name)
        dt = _resolve_dtype(dtype)
        om = _resolve_offload(offload)
        t5 = _resolve_use_t5(use_t5)
        explicit = (dtype not in (None, "", "auto")
                    or offload not in (None, "", "auto")
                    or use_t5 not in (None, "", "auto"))
        if om == "none" and self._strict():
            est_hint = self.estimate(path, dt)
            downgrade, why = self._needs_downgrade(est_hint)
            if downgrade:
                # 硬闸门（B1）：物理上装不下时不再硬塞（被 WSL2 兜底接管＝PCIe 抖动），
                # 强制降档为 model：权重留 CPU，按子模块搬移。
                print(f"[model-manager] vram_strict=1 → offload 降档 none→model"
                      f"（{why}）", flush=True)
                om = "model"
                explicit = True
        if explicit:
            key = f"{key}|dtype={dt}|offload={om}|t5={int(t5)}"
        with self._lock:
            if key in self._pipes:
                self._last_used[key] = time.time()
                self._attribute(key)
                return key, False
            est = self.estimate(path, dt)
            self._warn_oversub_once()
            self._evict_if_needed(self.vram_budget_of(est, om))
            t0 = time.time()
            loader, cls_name = sniff.sniff_arch(path)
            pipe = self._instantiate(path, loader, cls_name,
                                     dtype=_DTYPES[dt], use_t5=t5)
            if VAE_FP32 and cls_name in sniff.IMAGE_ARCHS:
                # 须在 offload 启用前转 dtype（offload 钩子只搬移不转精度）
                pipe.vae.to(torch.float32)
                print("[model-manager] vae -> fp32 (VAE_FP32=1, 防黑图)", flush=True)
            pipe = self._apply_offload(pipe, mode=om)
            if QUANTIZATION != "none":
                print(f"[model-manager] WARNING: QUANTIZATION={QUANTIZATION} "
                      f"接口已预留，当前版本未实现，按原 dtype 加载", flush=True)
            pipe.set_progress_bar_config(disable=True)
            self._pipes[key] = pipe
            self._archs[key] = cls_name
            self._sizes[key] = est
            self._vram_sizes[key] = self.vram_budget_of(est, om)
            self._offloads[key] = om
            self._last_used[key] = time.time()
            print(f"[model-manager] loaded '{key}' ({cls_name}) in {time.time()-t0:.1f}s"
                  f" [offload={om} 权重~{est / 1024**2:.0f}MB 预算"
                  f"~{self._vram_size(key) / 1024**2:.0f}MB]",
                  flush=True)
            self._attribute(key)
            return key, True

    def load_vae(self, name: str, dtype="auto"):
        """单独加载 VAE 组件（Load VAE，对标 ComfyUI VAELoader）。
        外挂 VAE（vae-ft-mse 等）的意义是解码质量，故 auto 默认 fp32（非 fp16）；
        dtype 旋钮可显式覆盖（缓存键随 dtype 区分）。
        返回 (key, newly_loaded)；VAE 对象本体经 get(key) 取（VAEShim 管道视图，
        可直接喂 ops.vae_decode / vae_encode）。与管道进同一 LRU 常驻管理。"""
        path, key = self.resolve(name)
        dt = "fp32" if dtype in (None, "", "auto") else _resolve_dtype(dtype)
        key = f"vae:{key}|dtype={dt}"
        with self._lock:
            if key in self._pipes:
                self._last_used[key] = time.time()
                self._attribute(key)
                return key, False
            kind, loader = sniff.sniff_component(path)
            if kind != "vae":
                raise ValueError(f"'{name}' 嗅探为 {kind} 组件，vae.load 只支持 vae")
            est = self.estimate(path, dt)
            self._evict_if_needed(est)
            t0 = time.time()
            from diffusers import AutoencoderKL
            if loader == "pretrained":
                vae = AutoencoderKL.from_pretrained(path, torch_dtype=_DTYPES[dt])
            else:
                vae = AutoencoderKL.from_single_file(path, torch_dtype=_DTYPES[dt])
            if torch.cuda.is_available():
                vae = vae.to("cuda")  # 组件不做 offload（fp32 也只 ~670MB）
            shim = ops.VAEShim(vae)
            self._pipes[key] = shim
            self._archs[key] = f"AutoencoderKL({loader})"
            self._sizes[key] = est
            self._vram_sizes[key] = self.vram_budget_of(est, "none")
            self._offloads[key] = "none"  # 组件常驻上卡（不参与 offload 钩子）
            self._last_used[key] = time.time()
            print(f"[model-manager] loaded vae '{key}' in {time.time()-t0:.1f}s",
                  flush=True)
            self._attribute(key)
            return key, True

    def load_controlnet(self, name: str, dtype="auto"):
        """单独加载 ControlNet 组件（ControlNet Loader，对标 ComfyUI ControlNetLoader）。
        auto 默认 fp16（与底模计算精度对齐，残差注人 unet 前向）；
        组件不做 offload（fp16 ~0.72GB），常驻进同一 LRU（key 前缀 cn:）。
        返回 (key, newly_loaded)；ControlNetModel 本体经 get(key) 取，
        交 ops.controlnet_apply 捆绑 hint 图后在 sample 循环内逐步前向。"""
        path, key = self.resolve(name)
        dt = "fp16" if dtype in (None, "", "auto") else _resolve_dtype(dtype)
        key = f"cn:{key}|dtype={dt}"
        with self._lock:
            if key in self._pipes:
                self._last_used[key] = time.time()
                self._attribute(key)
                return key, False
            kind, loader = sniff.sniff_component(path)
            if kind != "controlnet":
                raise ValueError(
                    f"'{name}' 嗅探为 {kind} 组件，controlnet.load 只支持 controlnet")
            est = self.estimate(path, dt)
            self._evict_if_needed(est)
            t0 = time.time()
            from diffusers import ControlNetModel
            if loader == "pretrained":
                cn = ControlNetModel.from_pretrained(path, torch_dtype=_DTYPES[dt])
            else:
                # from_single_file 内置 lllyasviel 原版（control_v11*）转换
                cn = ControlNetModel.from_single_file(path, torch_dtype=_DTYPES[dt])
            if torch.cuda.is_available():
                cn = cn.to("cuda")
            self._pipes[key] = cn
            self._archs[key] = f"ControlNetModel({loader})"
            self._sizes[key] = est
            self._vram_sizes[key] = self.vram_budget_of(est, "none")
            self._offloads[key] = "none"  # 组件常驻上卡（采样侧按余量决定是否按次搬移）
            self._last_used[key] = time.time()
            print(f"[model-manager] loaded controlnet '{key}' "
                  f"in {time.time()-t0:.1f}s", flush=True)
            self._attribute(key)
            return key, True

    def get(self, name: str):
        if name in self._pipes:  # 组合键（base+motion:x）不是文件路径，命中缓存直接返回
            self._last_used[name] = time.time()
            self._attribute(name)
            return self._pipes[name]
        key, _ = self.load(name)
        self._last_used[key] = time.time()
        return self._pipes[key]

    def key_of(self, pipe) -> str:
        """按对象身份反查模型 key。"""
        for k, p in self._pipes.items():
            if p is pipe:
                return k
        raise KeyError("pipe is not managed by ModelManager")

    def resolve_motion(self, name: str):
        """在 MODELS_DIR/motion/ 下定位 MotionAdapter（diffusers 目录或 safetensors 单文件）。"""
        mdir = os.path.join(MODELS_DIR, "motion")
        d = os.path.join(mdir, name)
        if os.path.isdir(d):
            return d
        for ext in (".safetensors", ".ckpt"):
            candidates = [name] if name.endswith(ext) else [name + ext]
            for c in candidates:
                p = os.path.join(mdir, c)
                if os.path.isfile(p):
                    return p
        available = sorted(os.listdir(mdir)) if os.path.isdir(mdir) else []
        raise FileNotFoundError(
            f"motion adapter '{name}' not found in {mdir}; available: {available or '(empty)'}")

    def load_motion(self, base_key: str, motion: str,
                    dtype="auto", offload="auto"):
        """SD1.x checkpoint + MotionAdapter 组合 → AnimateDiffPipeline。
        组合管以独立缓存键 '{base}+motion:{motion}' 常驻，参与同一 LRU。
        dtype/offload 为性能旋钮（auto 继承进程级环境变量/历史默认 fp16，
        语义与 load() 一致）；任一显式指定则缓存键扩展 '|dtype=..|offload=..'，
        同模型不同旋钮 = 独立常驻条目（同一 LRU）。返回 (key, newly_loaded)。

        注意：不复用常驻基础管的组件——sequential offload 下基础管权重在 meta
        设备上，UNetMotionModel.from_unet2d 复制会报 'Cannot copy out of meta
        tensor'；且两个管道的 offload 钩子不能挂同一组件。故从磁盘全新实例化
        CPU 管道再组合（代价 ~1-2 分钟加载）。"""
        dt = _resolve_dtype(dtype)
        om = _resolve_offload(offload)
        key = f"{base_key}+motion:{motion}"
        if dtype not in (None, "", "auto") or offload not in (None, "", "auto"):
            key = f"{key}|dtype={dt}|offload={om}"
        with self._lock:
            if key in self._pipes:
                self._last_used[key] = time.time()
                self._attribute(key)
                return key, False
            path, _ = self.resolve(base_key)
            loader, cls_name = sniff.sniff_arch(path)
            if cls_name not in sniff.IMAGE_ARCHS:
                raise ValueError(
                    f"motion.load 只支持 SD1.x 图像底模（嗅探为 {cls_name}）；"
                    f"AnimateDiff v1.5 系运动模块不兼容其他架构")
            mpath = self.resolve_motion(motion)
            # 组合管体积 ≈ 底模 + 运动模块（连同旧底模一起算，避免"底模+组合管"双份）
            est = self.estimate(path, dt) + self.estimate(mpath, dt)
            self._evict_if_needed(est)  # 组合前腾地方（显存预算 + 条目上限）
            gc.collect()
            torch.cuda.empty_cache()
            t0 = time.time()
            from diffusers import AnimateDiffPipeline, MotionAdapter
            base = self._instantiate(path, loader, cls_name,
                                     dtype=_DTYPES[dt])  # CPU 实例
            if os.path.isdir(mpath):
                try:
                    adapter = MotionAdapter.from_pretrained(
                        mpath, variant="fp16", torch_dtype=_DTYPES[dt])
                except Exception as e:
                    print(f"[model-manager] motion fp16 variant 不可用（{e}），回退默认权重", flush=True)
                    adapter = MotionAdapter.from_pretrained(
                        mpath, torch_dtype=_DTYPES[dt])
            else:
                adapter = MotionAdapter.from_single_file(
                    mpath, torch_dtype=_DTYPES[dt])
            # AnimateDiffPipeline 无 from_single_file（0.30.3），但构造函数接受普通
            # UNet2DConditionModel 并自动 UNetMotionModel.from_unet2d 转换（复制 UNet 权重 ~0.9GB）
            pipe = AnimateDiffPipeline(
                vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer,
                unet=base.unet, motion_adapter=adapter, scheduler=base.scheduler,
                feature_extractor=getattr(base, "feature_extractor", None),
                image_encoder=None)
            del base  # 组件已移交组合管，底模外壳不再需要
            gc.collect()
            # AnimateDiff 社区标准调度器：DDIM + clip_sample=False + linspace 排布；
            # 沿用底模自带的 PNDM 默认配置会出"模糊闪动无内容"的废片（实测复现）
            from diffusers import DDIMScheduler
            sched_cfg = dict(pipe.scheduler.config)
            sched_cfg.update(clip_sample=False, timestep_spacing="linspace",
                             beta_schedule="linear")
            pipe.scheduler = DDIMScheduler.from_config(sched_cfg)
            if VAE_FP32:
                # 组合管不走 load()，漏掉了图像管道的 VAE fp32 防黑图处理——
                # Pascal 上 fp16 VAE 解码出泥浆噪声废片（exec 191/195 实测）。
                # 须在 offload 启用前转 dtype（钩子只搬移不转精度）。
                # 注意 decode_latents 直接把 fp16 latent 传给 vae.decode，dtype
                # 不匹配会 RuntimeError，故包一层统一转 fp32（ops.vae_decode 已
                # 按 vae.dtype 自适应，无需改动；preview 走 latent 投影不经过 VAE）。
                pipe.vae.to(torch.float32)
                _orig_decode = pipe.vae.decode

                def _decode_fp32(z, *args, **kwargs):
                    return _orig_decode(z.to(torch.float32), *args, **kwargs)

                pipe.vae.decode = _decode_fp32
                print("[model-manager] composed vae -> fp32 (VAE_FP32=1, 防黑图)",
                      flush=True)
            pipe = self._apply_offload(pipe, mode=om)
            if VAE_FP32 and pipe.vae.dtype != torch.float32:
                # 二次断言（真机事故 2026-10-13）：实测出现"解码包装器在、VAE 权重却是
                # fp16"的组合管（_decode_fp32 把 latent 转 fp32 后喂给 fp16 权重 ⇒
                # conv2d 报 "Input type (float) and bias type (c10::Half)"，t2v/v2v
                # 都在 decode 阶段崩）。dtype 与包装器语义必须成对，这里以包装器为准
                # 重新对齐（幂等：已是 fp32 时不进入本分支）。
                print(f"[model-manager] WARN: composed vae dtype={pipe.vae.dtype} 与 "
                      f"fp32 解码包装器不一致，重新对齐到 fp32", flush=True)
                pipe.vae.to(torch.float32)
            pipe.set_progress_bar_config(disable=True)
            self._pipes[key] = pipe
            self._archs[key] = "AnimateDiffPipeline"
            self._sizes[key] = est
            self._last_used[key] = time.time()
            print(f"[model-manager] composed '{key}' (AnimateDiffPipeline) "
                  f"in {time.time()-t0:.1f}s", flush=True)
            self._attribute(key)
            return key, True

    def arch_of(self, key: str) -> str:
        """模型的管道类名（嗅探分派结果），如 StableDiffusionPipeline / WanPipeline。"""
        return self._archs[key]

    def resolve_lora(self, name: str):
        """按名称在 LORAS_DIR 中定位 LoRA 文件，可省略扩展名。"""
        candidates = [name] if name.endswith(_LORA_EXTENSIONS) else [name + e for e in _LORA_EXTENSIONS]
        candidates.append(name)
        for c in candidates:
            p = os.path.join(LORAS_DIR, c)
            if os.path.isfile(p):
                return p, os.path.splitext(os.path.basename(p))[0]
        available = [f for f in os.listdir(LORAS_DIR) if f.endswith(_LORA_EXTENSIONS)] if os.path.isdir(LORAS_DIR) else []
        raise FileNotFoundError(
            f"lora '{name}' not found in {LORAS_DIR}; available: {available or '(empty)'}"
        )

    def load_lora(self, pipe_key: str, name: str) -> str:
        """把 LoRA 权重加载进指定管道（幂等，按 adapter 名缓存），返回 adapter 名。"""
        path, lora_name = self.resolve_lora(name)
        adapter = lora_name.replace(" ", "_")
        with self._lock:
            loaded = self._adapters.setdefault(pipe_key, set())
            if adapter in loaded:
                return adapter
            pipe = self._pipes[pipe_key]
            t0 = time.time()
            pipe.load_lora_weights(os.path.dirname(path) or ".",
                                   weight_name=os.path.basename(path),
                                   adapter_name=adapter)
            loaded.add(adapter)
            print(f"[model-manager] lora '{adapter}' loaded into '{pipe_key}' "
                  f"in {time.time()-t0:.1f}s", flush=True)
            return adapter

    def estimate(self, key_or_path, dtype="fp16"):
        """估算路径的显存占用（字节，带缓存）；估不出来返回 0（只靠条目上限兜底）。"""
        cache_key = (key_or_path, dtype)
        if cache_key not in self._estimate_cache:
            got = vram.estimate_bytes(key_or_path, dtype)
            if got is None:
                print(f"[model-manager] WARNING: 无法估算 '{key_or_path}' 体积"
                      f"（按 0 计，只靠 MAX_RESIDENT 兜底）", flush=True)
            self._estimate_cache[cache_key] = int(got or 0)
        return self._estimate_cache[cache_key]

    @staticmethod
    def _free_bytes():
        """可用显存（字节）：驱动余量 + 本进程缓存分配器中**可回收**的部分。

        为什么不能直接用 `mem_get_info`（实测教训）：PyTorch 缓存分配器采样后会把
        几 GB 留在池里复用，`mem_get_info` 只报驱动余量 ⇒ 采样一轮后 free=0，于是
        "下一个模型"被判定没空间，白白踢掉刚加载的模型（重载一次 ~2 分钟）。
        可回收量 = reserved - allocated（缓存池里没被张量占用的部分），淘汰路径里的
        `empty_cache()` 会把它还给驱动。无 CUDA 返回 None。
        """
        if not torch.cuda.is_available():
            return None
        try:
            free, _total = torch.cuda.mem_get_info()
        except Exception:  # pragma: no cover - 驱动异常时退化为纯条目淘汰
            return None
        cached = 0
        try:
            cached = max(0, torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0))
        except Exception:
            pass
        return int(free + cached)

    # ---------- 物理口径占用快照与超订闸门（B1，exec 795） ----------

    @staticmethod
    def occupancy():
        """当前显存占用的**物理口径**快照（/health 诊断 + 超订判定）。

        - `driver_free_bytes`：驱动视角余量（兜底态下恒 0）
        - `reserved/allocated/reclaimable_bytes`：分配器账本
        - `oversubscribed`：vram.oversubscribed 判定（见该函数注释）
        - `headroom_bytes`：物理真余量 = total − reserved（与乐观口径
          `driver_free + reclaimable` 的区别见 vram.headroom_bytes）
        """
        out = {"available": False, "total_bytes": 0, "driver_free_bytes": None,
               "reserved_bytes": 0, "allocated_bytes": 0,
               "reclaimable_bytes": 0, "oversubscribed": False,
               "saturated": False, "oversub_ratio": 0.0, "headroom_bytes": 0}
        if not torch.cuda.is_available():
            return out
        try:
            free, total = torch.cuda.mem_get_info()
        except Exception:  # pragma: no cover - 驱动异常时退化为无信息
            return out
        reserved = allocated = 0
        try:
            reserved = int(torch.cuda.memory_reserved(0))
            allocated = int(torch.cuda.memory_allocated(0))
        except Exception:  # pragma: no cover
            pass
        out.update({
            "available": True,
            "total_bytes": int(total),
            "driver_free_bytes": int(free),
            "reserved_bytes": reserved,
            "allocated_bytes": allocated,
            "reclaimable_bytes": max(0, reserved - allocated),
            "oversubscribed": vram.oversubscribed(reserved, total),
            "saturated": vram.saturated(reserved, total, free),
            "oversub_ratio": round(vram.oversub_ratio(reserved, total), 3),
            "headroom_bytes": vram.headroom_bytes(reserved, total),
        })
        return out

    def vram_budget_bytes(self):
        """已申报的显存预算合计（按 offload 分账，见 _vram_size）。"""
        return sum(self._vram_size(k) for k in self._pipes)

    def _vram_size(self, key):
        """条目的**显存预算**占用：offload=model/sequential 只算 floor（权重在 CPU）。

        为什么不直接用 _sizes（权重体积）：预算式淘汰拿它做
        `free+freed ≥ need+reserve` 的加法，把"不在显存里的权重"也加进去，
        会让条件永远无法满足 ⇒ 无意义地把别的条目全淘汰（见 OFFLOAD_VRAM_FLOOR_MB）。
        兼容：老代码/单测直接往 _pipes 摆条目（只填 _sizes）时回退到 _sizes。
        """
        if key in self._vram_sizes:
            return self._vram_sizes[key]
        return self._sizes.get(key, 0)

    def _other_leases_vram(self):
        """其它活跃租约名下常驻条目的显存预算合计（B4 总量仲裁依据）。"""
        ks = self.leases.keys_of_others(lease.current())
        return sum(self._vram_size(k) for k in ks if k in self._pipes)

    def _strict(self):
        """当前是否开启超订硬闸门（env 默认，可被 /model/policy 运行时覆盖）。"""
        return bool(KNOBS.get("vram_strict"))

    @staticmethod
    def _offload_floor():
        """offload 条目的显存预算 floor（字节，运行时可变）。"""
        return max(0, int(KNOBS.get("offload_floor_mb", OFFLOAD_VRAM_FLOOR_MB))) * 1024**2

    def _warn_oversub_once(self, min_interval=60.0):
        """超订告警（节流）：把"静默掉进 host memory 兜底"变成日志里看得见的事实。

        exec 795：全程 100 分钟无任何告警（OOM 自愈不触发、/health 报 ok），
        只有事后看 reserved(9276MB) > total(8192MB) 才能反推出来。
        """
        occ = self.occupancy()
        if not occ.get("oversubscribed"):
            return False
        now = time.time()
        if now - self._last_oversub_warn < min_interval:
            return True
        self._last_oversub_warn = now
        print(f"[model-manager] WARNING: 物理显存超订 —— reserved "
              f"{occ['reserved_bytes'] / 1024**2:.0f}MB > total "
              f"{occ['total_bytes'] / 1024**2:.0f}MB（driver_free="
              f"{occ['driver_free_bytes']}，物理真余量 "
              f"{occ['headroom_bytes'] / 1024**2:.0f}MB）：CUDA 转 host memory "
              f"兜底（WSL2 不报 OOM，OOM 自愈护栏失效），采样会退化到分钟级/步。"
              f"处置：POST /model/unload {{}} 清空常驻 / 重启容器 / 减少并发流水线",
              flush=True)
        return True

    def _check_total_budget(self, need):
        """B4 总量仲裁：其它活跃租约的申报显存 + 本次需求 > 物理 − reserve 时，
        明确拒绝（vram_strict=1）或给出可执行提示（默认），而不是放任掉进兜底。

        exec 795 的真实场景：租约 794（FLUX，~7.4GB）+ 795（SDXL+CN，~9.0GB）
        = 16.4GB 硬塞 8GB。租约机制只保证"不互踩淘汰"，**不做总量预算** ⇒
        两条流水线一起掉进 PCIe 抖动（170~210s/步，干净态 40s/步）。
        """
        occ = self.occupancy()
        total = occ.get("total_bytes") or 0
        if not total or not need:
            return False
        others_keys = self.leases.keys_of_others(lease.current())
        others = sum(self._vram_size(k) for k in others_keys if k in self._pipes)
        # 外部引擎（tela 等 sidecar）占用的显存不在 torch 账本里，但物理上同卡：
        # 总量仲裁必须把它扣掉（声明值；/free 后会归零，插件下次渲染再抬升）。
        # live_only：跳过本地 pid 已死亡的陈旧登记（sidecar 崩溃未注销时
        # 声明值不应继续扣减预算，否则 strict 模式会永久误拒加载）
        ext_bytes = ext_engines.total_vram_mb(live_only=True) * 1024**2
        budget = total - VRAM_RESERVE_MB * 1024**2 - ext_bytes
        if others + int(need) <= budget:
            return False
        holders = self.leases.leases_holding(sorted(others_keys),
                                            exclude=lease.current())
        detail = (f"本次加载需 {need / 1024**2:.0f}MB + 其它执行租约占用 "
                  f"{others / 1024**2:.0f}MB + 外部引擎占用 "
                  f"{ext_bytes / 1024**2:.0f}MB > 物理可用预算 "
                  f"{budget / 1024**2:.0f}MB"
                  f"（占用租约：{sorted(holders) or '(未知)'}）")
        if self._strict():
            raise RuntimeError(oversub_help(detail))
        print(f"[model-manager] WARNING: 总量超订 —— {detail}", flush=True)
        return True

    def _needs_downgrade(self, est_bytes):
        """是否必须把 offload=none 降档（返回 (bool, 原因文案)）。

        两个触发条件（都是"硬塞肯定翻车"的物理事实，不是保守估算）：
        1) 已经在 host memory 兜底态（oversubscribed）——再往卡上塞只会加重抖动；
        2) 权重全量上卡本身就超过"物理显存 − reserve"——肯定塞不下。
        外部记忆：exec 795，SDXL 6616MB×1.25 > 8192MB − 1024MB 就属于第 2 种。
        """
        occ = self.occupancy()
        if not occ.get("available"):
            return False, ""
        if occ["oversubscribed"]:
            return True, (f"已在 host memory 兜底态"
                          f"（reserved {occ['reserved_bytes'] / 1024**2:.0f}MB > "
                          f"total {occ['total_bytes'] / 1024**2:.0f}MB）")
        total = occ.get("total_bytes") or 0
        need = int(int(est_bytes or 0) * VRAM_LOAD_FACTOR)
        if total and need > total - VRAM_RESERVE_MB * 1024**2:
            return True, (f"权重全量上卡不可行（{need / 1024**2:.0f}MB > "
                          f"物理 {total / 1024**2:.0f}MB − reserve {VRAM_RESERVE_MB}MB）")
        return False, ""

    @classmethod
    def vram_budget_of(cls, est_bytes, offload_mode):
        """按 offload 档位把"权重体积"折算成"显存预算"（纯函数，便于无 GPU 单测）。

        offload=none（权重全量上卡）→ 权重体积；
        offload=model/sequential（权重在 CPU，按需搬移）→ floor。
        """
        try:
            est = int(est_bytes or 0)
        except (TypeError, ValueError):
            est = 0
        if offload_mode in ("model", "sequential"):
            # 只按 floor 计：权重在 CPU，显存峰值 ≈ 最大子模块 + 激活，与总权重无关。
            # （不能用 max(est, floor)——那就等于叉回“按全量算”，本修复白做）
            return cls._offload_floor()
        return est

    def register_external(self, key, obj, weights_bytes=0, arch="",
                          offload_mode="none", vram_bytes=None):
        """插件算子注册常驻对象的**统一入口**（与 load() 同口径折算显存预算）。

        为什么需要它（真机教训）：
        节点仓的算子（minimax_h3 / wan）原先各自 `models._pipes[key] = obj`
        并把**文件大小**直接传给 `_evict_if_needed()` —— 对 14B/int8 模型
        等于按 28~32GB 申请显存，而 offload=sequential 时真实峰值只是
        「最大单层 + 激活」（实测 H3 21GB / 24GB 卡，Wan 14B 同级）。
        结果 24GB 卡被判"装不下"，只能 `POST /model/policy {"vram_strict":0}`
        绕过闸门（长期遗留问题）。

        参数（对齐 ComfyUI model_management 的口径）：
        - weights_bytes：权重体积（文件大小或 state_dict nbytes）
        - offload_mode：none → 全量上卡按 weights_bytes 计；
          model/sequential → 权重在 CPU，按 floor 计（vram_budget_of）
        - vram_bytes：**显式显存峰值**，插件能精确估算时优先用它
          （对应 ComfyUI 的 model_offloaded_memory + minimum_inference_memory）

        返回 obj（便于算子 `return {"x": _register(...)}` 链式写法）。
        """
        est = int(vram_bytes) if vram_bytes else self.vram_budget_of(
            weights_bytes, offload_mode)
        with self._lock:
            self._evict_if_needed(est)
            self._pipes[key] = obj
            self._archs[key] = arch
            self._sizes[key] = int(weights_bytes or est)
            self._vram_sizes[key] = est
            self._offloads[key] = offload_mode
            self._last_used[key] = time.time()
        print(f"[model-manager] registered '{key[:48]}' ({arch}) "
              f"权重~{int(weights_bytes) / 1024**2:.0f}MB "
              f"显存预算~{est / 1024**2:.0f}MB [offload={offload_mode}]",
              flush=True)
        self._attribute(key)
        return obj

    def resident_weights(self) -> int:
        """当前常驻模型的权重总量估算（字节）。"""
        return sum(int(self._sizes.get(k, 0)) for k in self._pipes)

    def pin(self, *keys):
        """标记 key 为"执行中在用"：淘汰跳过（引擎在算子执行期间调用）。
        同时归入当前租约名下（租约保护的是"执行用到的模型"，dev-plan §43.2）。"""
        ks = [k for k in keys if k]
        for k in ks:
            self._pins.add(k)
        lid = lease.current()
        if lid and ks:
            self.leases.touch(lid, ks)

    def unpin(self, *keys):
        for k in keys:
            self._pins.discard(k)

    def _do_evict(self, victim):
        """淘汰单个条目（含断外部引用 → gc → empty_cache 的既有顺序纪律）。"""
        pipe = self._pipes.pop(victim, None)
        if pipe is None:
            return False
        size = self._sizes.pop(victim, 0)
        self._last_used.pop(victim, None)
        self._archs.pop(victim, None)
        self._adapters.pop(victim, None)
        self._pins.discard(victim)
        self.leases.forget_keys([victim])
        print(f"[model-manager] evicting '{victim}' (LRU, ~{size / 1024**2:.0f}MB)", flush=True)
        # 先断开外部引用（ObjectStore 中的 model/clip/vae 视图等）：
        # 不断引用直接 GC 收不掉；引用计数为 0 但组件/钩子互相引用形成
        # 循环时也必须 gc.collect（sequential offload 下 CPU 权重可达数 GB）。
        if self.on_evict is not None:
            try:
                self.on_evict(pipe)
            except Exception as e:
                print(f"[model-manager] on_evict failed (ignored): {e}", flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return True

    def _evict_pass(self, need, free):
        """单轮淘汰：pin（执行期 + 对象仓库引用 + 其它活跃租约持有）跳过，
        其余交 app.vram.plan_eviction 决策并执行。可重复调用（幂等）。"""
        pinned = set(self._pins)
        if self.extra_pinned is not None:
            try:
                pinned |= set(self.extra_pinned() or ())
            except Exception:
                pass  # 回调故障不阻断加载（退回纯执行期 pin 语义）
        # 其它活跃租约持有的条目视同 pin（并发执行排队而非互踩，§43.2）；
        # 本租约自己的条目对自己可淘汰（同流水线内换模型不受影响）
        pinned |= self.leases.keys_of_others(lease.current())
        plan = vram.plan_eviction(
            [(k, self._vram_size(k), self._last_used.get(k, 0)) for k in self._pipes],
            free_bytes=free or 0,
            need_bytes=need if free is not None else 0,
            reserve_bytes=VRAM_RESERVE_MB * 1024**2 if free is not None else 0,
            max_resident=MAX_RESIDENT,
            pinned=pinned)
        for victim in plan:
            self._do_evict(victim)

    def _wait_for_leases(self, need, need_total):
        """租约排队（§43.2 决策 2）：余量不足且可淘汰条目被其它活跃租约占着
        时，阻塞等待（LEASE_WAIT_TIMEOUT）——周期清扫过期租约并重做淘汰
        （对端流水线 model-unload 或租约 TTL 到期都会在本循环内被接住）；
        超时抛带可执行指引的 RuntimeError。
        无租约可等（纯体积不足）时直接返回，走既有 WARNING 路径。
        调用纪律：必须在 self._lock 持锁状态下调用（所有 load 路径均如此）——
        睡眠前会临时释放该锁（真机复现的事故）：对端"释放显存"走的是
        model/unload → models.unload → 同一把 self._lock——持锁睡眠会把
        解锁唯一的生路堵死（A 的 unload 被 B 的等待锁挡到 B 超时才放行，
        两边全输）。锁外睡眠期间 _pipes 可能被改动，醒后所有判断重新做。"""
        lid = lease.current()
        deadline = time.time() + lease.LEASE_WAIT_TIMEOUT
        announced = False
        while True:
            others = self.leases.keys_of_others(lid) & set(self._pipes)
            if not others:
                return
            remaining = deadline - time.time()
            if remaining <= 0:
                holders = self.leases.leases_holding(others, exclude=lid)
                raise RuntimeError(
                    lease.wait_help(holders, lease.LEASE_WAIT_TIMEOUT))
            if not announced:
                print(f"[model-manager] 等待其它执行租约释放显存 "
                      f"（占用：{sorted(others)}，"
                      f"timeout={lease.LEASE_WAIT_TIMEOUT:.0f}s）", flush=True)
                announced = True
            self._lock.release()
            try:
                time.sleep(min(2.0, max(remaining, 0.1)))
            finally:
                self._lock.acquire()
            expired = self.leases.sweep()
            if expired:
                print(f"[model-manager] 租约 TTL 过期释放：{expired}", flush=True)
            free = self._free_bytes()
            if free is not None and free >= need_total:
                return
            self._evict_pass(need, free)  # 过期/卸载后新可汰条目补汰

    def _release_external_engines(self, names=None):
        """腾显存前自动释放登记了 auto_release 的外部引擎（tela /free 等）。

        为什么需要（2026-12-31 tela 治理）：tela sidecar 常驻 6~8GB 显存但
        不在 torch 账本里，切 H3/Wan 前全靠流水线里人肉插 tela-free 节点；
        忘了就 OOM / 掉 host 兜底。这里在 free 不足时自动 POST release_url，
        释放失败只告警不中断（后续仍有淘汰/预算检查兜底）。

        ⚠️ 只释放「有实际声明占用 + 探活正常 + 空闲」的引擎（与 reserve 同口径）：
        忙碌的 sidecar 正在渲染时被 /free 会干扰任务，已降为 0 的不重复 POST。
        调用方必须已释放 ModelManager._lock（网络调用最长 RELEASE_TIMEOUT）。
        """
        if names is None:
            names = ext_engines.auto_release_candidates(skip_busy=True)
        if not names:
            return False
        print(f"[model-manager] 外部引擎占用显存且余量不足 → 自动释放: "
              f"{names}", flush=True)
        try:
            res = ext_engines.release_all(names)
        except Exception as e:  # noqa: BLE001 - 释放失败不阻断加载
            print(f"[model-manager] 自动释放外部引擎异常（忽略）: {e}",
                  flush=True)
            return False
        for r in res:
            print(f"[model-manager] 外部引擎释放 {r.get('name')}: "
                  f"ok={r.get('ok')} elapsed={r.get('elapsed_s')}s "
                  f"resp={str(r.get('response'))[:120]}", flush=True)
        return True

    def _evict_if_needed(self, need_bytes=0):
        """加载前腾地方：条目数上限 + 显存预算（app.vram.plan_eviction 决策）。

        need_bytes=0 时只看条目数（如 idle 场景）；>0 时按"余量 + 淘汰体积 ≥ 需求
        + reserve"判定，并把估算按 VRAM_LOAD_FACTOR 放大。

        余量不足时先尝试自动释放外部引擎（tela 等 sidecar）再走 torch LRU；
        即使当前没有任何 torch 常驻条目也要走这一步（首次加载时 tela 可能
        已经占着显存）。
        """
        need = int(need_bytes * VRAM_LOAD_FACTOR) if need_bytes else 0
        free = self._free_bytes() if (VRAM_BUDGET and need) else None
        if need and free is not None:
            need_total = need + VRAM_RESERVE_MB * 1024**2
            if free < need_total and ext_engines.auto_release_names():
                # 调用纪律：生产路径在所有 load_* 的 with self._lock 内调用本函数；
                # 候选探活（逐引擎 HTTP）+ 释放（最长 RELEASE_TIMEOUT/引擎）都是
                # 网络调用，不能持锁等待（会堵死 /model/unload 与并发加载）——
                # 沿用 _wait_for_leases 的锁外等待纪律，醒后重读余量。
                self._lock.release()
                try:
                    released = self._release_external_engines()
                finally:
                    self._lock.acquire()
                if released:
                    free = self._free_bytes()
        if not self._pipes:
            return
        self._evict_pass(need, free)
        if free is None:
            return
        need_total = need + VRAM_RESERVE_MB * 1024**2
        after = self._free_bytes()
        if after is not None and after < need_total:
            # 余量仍不足：若被其它活跃租约占用则排队等待（可能抛超时）
            self._wait_for_leases(need, need_total)
            after = self._free_bytes()
        if after is not None and after < need_total:
            print(f"[model-manager] WARNING: 余量仍不足（free={after / 1024**2:.0f}MB "
                  f"< need+reserve={need_total / 1024**2:.0f}MB）："
                  f"可淘汰条目已用尽或体积未知（pin={sorted(self._pins)}）", flush=True)
            # B4 总量仲裁：余量不足且别的租约占着大盘时，把事实说清（strict 直接拒）
            self._check_total_budget(need)

    def evict_for_external(self, need_bytes):
        """为外部引擎（sidecar）腾显存：淘汰无 pin / 无其它租约的 torch 模型（LRU）。

        为什么单独开一个口（2027-01 sidecar 闸门）：`tela.load` / `magi2.load` 这类
        插件算子自己 spawn sidecar，**不经过 `_evict_if_needed`**（它只挂在 torch 加载
        路径上）⇒ 两个 sidecar 同卡互相挤占、必 OOM。`ext_engines.reserve()` 在释放
        空闲 sidecar 仍不足时回调本方法，走与 torch 加载完全一致的淘汰语义
        （pin / 其它活跃租约一律跳过，LRU 决策），并返回淘汰明细供日志与响应使用。

        返回 [{"key": 被淘汰的缓存键, "bytes": 释放的显存估算}]。
        """
        with self._lock:
            if not self._pipes:
                return []
            free = self._free_bytes()
            pinned = set(self._pins)
            if self.extra_pinned is not None:
                try:
                    pinned |= set(self.extra_pinned() or ())
                except Exception:  # noqa: BLE001 - 回调故障不阻断（退回纯执行期 pin）
                    pass
            pinned |= self.leases.keys_of_others(lease.current())
            plan = vram.plan_eviction(
                [(k, self._vram_size(k), self._last_used.get(k, 0)) for k in self._pipes],
                free_bytes=free or 0,
                need_bytes=int(need_bytes or 0),
                reserve_bytes=VRAM_RESERVE_MB * 1024**2 if free is not None else 0,
                max_resident=MAX_RESIDENT,
                pinned=pinned)
            out = []
            for victim in plan:
                size = int(self._vram_size(victim) or 0)
                self._do_evict(victim)
                out.append({"key": victim, "bytes": size})
            if out:
                print(f"[model-manager] 为外部引擎腾显存 → 淘汰 torch 模型 "
                      f"{[(o['key'], round(o['bytes'] / 1024**2)) for o in out]}",
                      flush=True)
            return out

    # ---------- 显式卸载（dev-plan §21.3 任务 2） ----------

    def find_keys(self, target):
        """按名字/缓存键定位常驻条目。精确键 > 解析到同一文件 > 名字后缀（vae:/cn:）
        > 模糊包含（大小写不敏感）。返回匹配的 key 列表（可能为空）。"""
        target = str(target or "").strip()
        if not target:
            return []
        if target in self._pipes:
            return [target]
        want_path = None
        try:
            want_path, _ = self.resolve(target)
        except Exception:
            want_path = None
        hits = []
        for key in self._pipes:
            stem = key.split("|", 1)[0]
            if stem == target:
                hits.append(key)
                continue
            if stem in (f"vae:{target}", f"cn:{target}"):
                hits.append(key)
                continue
            if want_path is not None:
                bare = stem.split(":", 1)[1] if stem.startswith(("vae:", "cn:")) else stem
                bare = bare.split("+motion:", 1)[0]
                try:
                    if self.resolve(bare)[0] == want_path:
                        hits.append(key)
                        continue
                except Exception:
                    pass
            if target.lower() in key.lower():
                hits.append(key)
        return hits

    def unload(self, target, keep=None) -> list:
        """显式卸载：返回实际卸载的 key 列表（保持既有调用契约）。
        需要跳过原因时用 unload_detail()。keep 语义见 unload_detail。"""
        done, _skipped = self.unload_detail(target, keep=keep)
        return done

    def unload_detail(self, target, keep=None):
        """显式卸载（带跳过明细）：target 为空/all/* = 全部；否则按 find_keys 匹配。
        keep：保留清单（模型名/缓存键列表，匹配语义同 find_keys），仅在 target
        为全部时生效——候选 = 全部 − keep 命中（inference-ensure 清场用：
        新流水线进来时淘汰它不需要的常驻模型）。
        走与其他加载完全一致的淘汰路径（断对象仓库视图 → gc → empty_cache）。
        跳过：执行中 pin 的条目 + 其它活跃租约持有的条目（本租约可卸自己的）——
        pinned/leased 保护**优先于 keep 语义**（keep 没列的租约条目照样跳过）。
        返回 (done, skipped)：done 为实际卸载的 key 列表；skipped 为
        [{"key", "reason"(pinned|leased), "reason_text", "holders"(租约 id 列表)}]
        ——监控页「点了没反应」的排查依据（此前只打服务端日志，响应里看不到）。"""
        with self._lock:
            if str(target or "").strip().lower() in ("", "all", "*"):
                keys = list(self._pipes.keys())
                if keep:
                    kept = set()
                    for t in keep:
                        kept.update(self.find_keys(t))
                    keys = [k for k in keys if k not in kept]
            else:
                keys = self.find_keys(target)
            # 执行中在用（pin）或其它租约持有的条目不动：
            # 卸载正在被别的 job/流水线使用的模型＝抽走它脚下的地板
            others = self.leases.keys_of_others(lease.current())
            skipped = []
            for k in keys:
                if k in self._pins:
                    skipped.append({"key": k, "reason": "pinned",
                                    "reason_text": "算子执行中 pin",
                                    "holders": []})
                elif k in others:
                    holders = self.leases.leases_holding(
                        [k], exclude=lease.current())
                    skipped.append({"key": k, "reason": "leased",
                                    "reason_text": "被其它活跃租约持有"
                                    + ("：" + ",".join(holders) if holders else ""),
                                    "holders": holders})
            if skipped:
                print(f"[model-manager] skip in-use: "
                      f"{[(s['key'], s['reason'], s['holders']) for s in skipped]}",
                      flush=True)
            skip_keys = {s["key"] for s in skipped}
            done = [k for k in keys if k not in skip_keys and self._do_evict(k)]
            if done:
                print(f"[model-manager] unloaded {done}；resident={self.resident()}",
                      flush=True)
            return done, skipped

    def evict_idle(self, limit=1) -> int:
        """淘汰至多 limit 个**非在用**（未 pin、未被其它租约持有）的最久未用条目；
        返回实际个数。OOM 自愈用（dev-plan §21.3 任务 3）：绝不动 pin 住的模型，
        也不动其它执行租约的模型（§43.2）；本租约自己的闲置条目可汰。"""
        with self._lock:
            protected = set(self._pins) | self.leases.keys_of_others(lease.current())
            idle = sorted((k for k in self._pipes if k not in protected),
                          key=lambda k: self._last_used.get(k, 0))
            done = 0
            for key in idle[:max(0, int(limit))]:
                if self._do_evict(key):
                    done += 1
            return done

    def resident(self):
        return sorted(self._pipes.keys())

    def details(self):
        """常驻条目明细（/health 诊断：体积估算/最近使用/是否在用）。

        两个体积字段的区别（B1 分账）：`est_vram_mb` = 权重体积（诊断用）；
        `vram_est_mb` = 计入显存预算的量（offload 条目只算 floor）。
        """
        now = time.time()
        out = []
        for key in sorted(self._pipes):
            out.append({
                "key": key,
                "arch": self._archs.get(key),
                "est_vram_mb": round(self._sizes.get(key, 0) / 1024**2),
                "vram_est_mb": round(self._vram_size(key) / 1024**2),
                "offload": self._offloads.get(key, "none"),
                "idle_seconds": round(now - self._last_used.get(key, now), 1),
                "pinned": key in self._pins,
            })
        return out

    def module_map(self, key):
        """条目的**顶层组件 → (device, dtype, MB)**（诊断：验证 offload 是否真下车）。

        为什么要这个（exec 795）：`offload=model` 的钩子是**惰性**的（accelerate
        cpu_offload_with_hook：下一个模块前向时才把上一个搬回 CPU），而本服务是
        手动采样循环（只调 unet）—— 光看参数名无法判断 text_encoder/vae 到底
        在不在卡上。实测 `allocated` 8000MB ≈ UNet 2.56 + CN 2.5 + CLIP-L/G 1.64
        + VAE fp32 0.34 + 激活 1，高度嗂示 CLIP 没下车，但需要这个明细实锤。
        不可用/无 CUDA 时返回空列表（/health 不因诊断失败而 500）。
        """
        pipe = self._pipes.get(key)
        if pipe is None:
            return []
        try:
            import torch.nn as nn
        except Exception:  # pragma: no cover
            return []
        items = []
        try:
            if isinstance(pipe, nn.Module):
                children = list(pipe.named_children())
                items = children if children else [(key, pipe)]
            else:
                # 视图对象（VAEShim / CLIP/VAE 视图等）：探测常见组件属性
                seen = set()
                for name in ("vae", "text_encoder", "text_encoder_2",
                             "text_encoder_3", "unet", "transformer",
                             "controlnet", "image_encoder"):
                    mod = getattr(pipe, name, None)
                    if isinstance(mod, nn.Module) and id(mod) not in seen:
                        seen.add(id(mod))
                        items.append((name, mod))
        except Exception:  # noqa: BLE001 - 诊断不抛
            return []
        out = []
        for name, mod in items:
            dev, dt, mb = "?", "?", 0.0
            try:
                p = next(mod.parameters())
                dev, dt = str(p.device), str(p.dtype).replace("torch.", "")
                mb = sum(x.numel() * x.element_size()
                         for x in mod.parameters()) / 1024**2
            except StopIteration:
                pass
            except Exception:  # noqa: BLE001 - 诊断不抛
                pass
            out.append({"module": name, "device": dev, "dtype": dt,
                        "mb": round(mb)})
        return out


class VramGuard:
    """运行期显存护栏（引擎注入）：算子执行期间 pin 在用模型，OOM 时淘汰非在用条目。

    引擎不直接依赖 ModelManager：只要对象有 pin_objects/unpin/evict_idle 三个方法
    （鸭子类型），便于单测注入假护栏。
    """

    def __init__(self, manager):
        self.manager = manager

    def pin_objects(self, objects) -> list:
        """把输入对象里能认出是常驻模型的都 pin 上，返回 keys（供 unpin）。"""
        keys = []
        for obj in objects or ():
            pipe = getattr(obj, "pipe", obj)  # ModelRef → 底层管道
            try:
                key = self.manager.key_of(pipe)
            except KeyError:
                continue
            if key not in keys:
                keys.append(key)
        self.manager.pin(*keys)
        return keys

    def unpin(self, keys):
        self.manager.unpin(*(keys or ()))

    def evict_for_oom(self, limit=1) -> int:
        return self.manager.evict_idle(limit)


class OomError(RuntimeError):
    """显存不足且已无可淘汰条目：信息里带可执行的自救指引。"""


def oom_help(op_name, detail=""):
    return (f"CUDA out of memory in op '{op_name}'：已淘汰全部可淘汰的非在用模型仍不足。"
            f"建议：① 降低分辨率/步数或 batch；② 加载时用 offload=model|sequential；"
            f"③ 调小 VRAM_RESERVE_MB 或提高 VRAM_BUDGET；"
            f"④ 卸载其它常驻模型（POST /model/unload 或 model-unload 节点）后重试。{detail}")


def oversub_help(detail=""):
    """物理超订/总量超订的可执行指引（vram_strict=1 时拒载的错误文案）。

    与 oom_help 的区别：这不是"CUDA 报 OOM"（WSL2 根本不会报），而是**提前**
    发现"再塞下去只能走主机内存兜底"。
    """
    return (f"显存超订，拒绝加载：{detail}。建议："
            f"① 错开两条重流水线（8GB 卡同时只跑一条）；"
            f"② 先 POST /model/unload {{}} 释放常驻，或让对端流水线收尾加 model-unload 节点；"
            f"③ 加载时用 offload=model|sequential（权重留 CPU）；"
            f"④ 降低分辨率/步数/batch；"
            f"⑤ 重启推理服务容器（清掉 host memory 兜底态后速度才恢复）；"
            f"⑥ 确认要硬跑：POST /model/policy {{\"vram_strict\":0}} 关掉硬闸门")
