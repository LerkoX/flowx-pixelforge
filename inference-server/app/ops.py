"""算子实现：纯 Python 对象（管道/张量/PIL 图像）进出的函数，不感知对象 ID 与网络。
每个函数对应注册表中的一个算子，是"能力"的最小单元——新增能力就是在这里加一个函数
并在 main.py 注册一行。"""
import os
import random
import time
import contextlib

import torch
from PIL import Image

from .cfg import apply_cfg as _apply_cfg, cfg_variants  # noqa: F401
from .samplers import (DEFAULT_SAMPLER, DEFAULT_SCHEDULER,
                       make_scheduler, resolve_sampler)


class VAEShim:
    """独立加载的 VAE 组件的管道视图（Load VAE，对标 ComfyUI VAELoader）。
    duck-type 对齐 ops.vae_decode / vae_encode 的使用面（.vae /
    .image_processor / .device），算子零改动即可把外挂 VAE（vae-ft-mse 等）
    接入解码/编码链路；与常驻管道解耦（不动管道内置 VAE）。"""

    def __init__(self, vae):
        from diffusers.image_processor import VaeImageProcessor
        self.vae = vae
        scale = 2 ** (len(vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=scale)

    @property
    def device(self):
        return next(self.vae.parameters()).device


class ModelRef:
    """打过 LoRA 补丁的 MODEL 视图，对应 ComfyUI ModelPatcher.clone + add_patches：
    不改原管道，只记录补丁列表，采样时才按需启用。可串联叠加多个 LoRA。"""

    def __init__(self, pipe, patches=()):
        self.pipe = pipe
        self.patches = tuple(patches)  # ((adapter_name, strength), ...)


def resolve_pipe(model):
    """MODEL 对象统一解析：裸 pipe → (pipe, [])；ModelRef → (pipe, 补丁列表)。"""
    if isinstance(model, ModelRef):
        return model.pipe, list(model.patches)
    return model, []


class LatentBundle:
    """latent.set_noise_mask 的产物（LATENT 对象）：samples + noise_mask。
    noise_mask 为 (1,1,h/8,w/8) 0..1 张量；sample 循环内每步后把 mask 外区域
    混回原始 latent 的当步加噪版（局部重绘核心，对标 ComfyUI SetLatentNoiseMask）。
    其余算子经 resolve_latent 取 samples（mask 仅作用于采样）。"""

    def __init__(self, samples, noise_mask):
        self.samples = samples
        self.noise_mask = noise_mask


def resolve_latent(latent):
    """LATENT 对象统一解包：裸张量 → (tensor, None)；
    LatentBundle → (samples, noise_mask)。"""
    if isinstance(latent, LatentBundle):
        return latent.samples, latent.noise_mask
    return latent, None


class SDXLCond:
    """SDXL COND（M5）：embeds (b,77,2048) + pooled (b,1280) + 可选原始尺寸。

    SDXL 的 UNet 除了 encoder_hidden_states 还需要 added_cond_kwargs：
    text_embeds（= CLIP-G 的 pooled 投影，全局语义偏置）与 time_ids
    （尺寸/裁剪六元组）。SD1.x 无此概念，故只用本类承载，采样循环里按
    存在与否分派——不改变 SD1.x 的既有前向路径。
    width/height 为"原始尺寸"（0 = auto，由采样时 latent 尺寸推导）。"""

    def __init__(self, embeds, pooled, width=0, height=0):
        self.embeds = embeds
        self.pooled = pooled
        self.width = int(width or 0)
        self.height = int(height or 0)


class SDXLSegments(list):
    """SDXL 分段 COND：list[(tensor, area|None, strength)] + 每段 pooled（并行列表）。

    继承 list 以复用 as_cond_segments 的段校验路径（3 元组语义不变），
    pooled 走旁路属性：区域条件下每段各自带自己的 text_embeds，
    与 ComfyUI 每条 conditioning 带 pooled 的行为对齐。"""

    def __init__(self, segs=(), pooleds=(), width=0, height=0):
        super().__init__(segs)
        self.pooleds = list(pooleds)
        self.width = int(width or 0)
        self.height = int(height or 0)


def cond_pooleds(cond):
    """SDXL COND 的每段 pooled；非 SDXL cond（SD1.x / SD3 dict）→ None。
    返回列表与 as_cond_segments(cond) 的段一一对应。"""
    if isinstance(cond, SDXLCond):
        return [cond.pooled]
    if isinstance(cond, SDXLSegments):
        pooleds = list(cond.pooleds)
        # 段数与 pooled 数不一致时视为无 pooled（调用方按缺失处理）
        return pooleds if len(pooleds) == len(cond) else None
    return None


def cond_size(cond):
    """SDXL COND 声明的原始尺寸 (width, height)；(0, 0) = auto（由 latent 推导）。"""
    if isinstance(cond, (SDXLCond, SDXLSegments)):
        return cond.width, cond.height
    return (0, 0)


class ControlBundle:
    """controlnet.apply 的产物（CONTROL 对象）：ControlNetModel + hint 图 +
    强度 + 步窗口（start/end_percent，按执行步数区间计）。
    hint 存 PIL（apply 时不知采样分辨率），sample 内按 latent 尺寸×8 转张量。"""

    def __init__(self, controlnet, image, strength=1.0,
                 start_percent=0.0, end_percent=1.0):
        self.controlnet = controlnet
        self.image = image
        self.strength = strength
        self.start_percent = start_percent
        self.end_percent = end_percent
        # InstantID（节点仓 _common/server_ops/instantid.py）：CN cross-attention 的
        # encoder_hidden_states 覆写对（负向/正向各一份投影后人脸 token，
        # [1, n_tokens, 2048]）；None = 常规 ControlNet（吃文本 hidden）。
        # sample 预准备阶段搬到执行设备/精度。
        self.hidden_neg = None
        self.hidden_pos = None


def controlnet_apply(control_net, image, strength=1.0,
                     start_percent=0.0, end_percent=1.0, control=None):
    """ControlNet Apply：把 ControlNetModel 与 hint 图（边缘/姿态等线稿）捆绑，
    输出 CONTROL 对象喂 sample 的 control 端口（对标 ComfyUI ControlNetApply）。
    strength=残差强度（0 ≡ 关闭）；start/end_percent 为生效步窗口
    （按 sample 实际执行步数计，[start,end)），ComfyUI 同名参数语义。
    control（可选）：上一个 controlnet.apply 的 CONTROL 产物——给出时把新捆绑
    追加成 CONTROL 链（list[ControlBundle]），sample 内逐个前向、残差求和，
    对标 ComfyUI 多 ControlNet 串联（每个 CN 各自的 strength/步窗口独立生效）。"""
    if not hasattr(control_net, "forward") or not hasattr(control_net, "dtype"):
        raise ValueError(
            f"controlnet.apply: control_net 需为 ControlNetModel，"
            f"got {type(control_net).__name__}")
    if isinstance(image, list):
        if len(image) != 1:
            raise ValueError(
                f"controlnet.apply: hint 图需单张（batch hint 暂不支持），"
                f"got {len(image)} 张")
        image = image[0]
    if not isinstance(image, Image.Image):
        raise ValueError(
            f"controlnet.apply: image 需为 PIL 图像，got {type(image).__name__}")
    if not 0.0 <= start_percent < 1.0:
        raise ValueError(f"start_percent 需在 [0,1)，got {start_percent}")
    if not 0.0 < end_percent <= 1.0:
        raise ValueError(f"end_percent 需在 (0,1]，got {end_percent}")
    if end_percent <= start_percent:
        raise ValueError(
            f"步窗口为空：[{start_percent},{end_percent})")
    bundle = ControlBundle(control_net, image, float(strength),
                           float(start_percent), float(end_percent))
    if control is None:
        print(f"[controlnet.apply] strength={strength} "
              f"window=[{start_percent},{end_percent}) hint={image.size}",
              flush=True)
        return {"control": bundle}
    chain = list(control) if isinstance(control, list) else [control]
    chain.append(bundle)
    print(f"[controlnet.apply] strength={strength} "
          f"window=[{start_percent},{end_percent}) hint={image.size} "
          f"（串接为 {len(chain)} 路 ControlNet）", flush=True)
    return {"control": chain}


# ---------------------------------------------------------------------------
# COND 归一化（对标 ComfyUI conds.py 的 COND 类层次）
#
# 设计：**一个工厂 + 一张形态表**。所有能被接受的 COND 形态都在这里收口成
# 统一段契约 `[(tensor, area|None, strength, start, end), ...]`，下游
# （sample / blend_side / cond_pooleds）只认这一种形态，不再各自判断类型。
#
# 支持的形态（按判定优先级）：
#   ① 结构化协议：带 to_segments() 的对象（节点仓 Conditioning / CondTensor /
#      ConditioningList）——鸭子类型识别，服务端不 import 节点仓的类
#   ② cond.pack 产物：{"__cond_pack__": [...]}（含 weight/窗口/层区间）
#   ③ SDXLSegments：list 子类，段 + 并行 pooled 列表
#   ④ SDXLCond：embeds + pooled（clip.encode 的 SDXL 产物）
#   ⑤ 段列表：3 元组（经典）或 5 元组（带进度窗口）
#   ⑥ 裸张量：单条整图条件（SD1.x clip.encode 产物）
#   其他（如 SD3 dict）显式报错——不是「不支持」，而是这条管线不适用。
# ---------------------------------------------------------------------------

_SEG_LEN = (3, 5)   # 合法段元组长度：3 元组经典 / 5 元组带进度窗口


def _seg_from_tuple(item, name, idx=None):
    """把 3/5 元组段规范化为 5 元组（唯一的段契约）。"""
    where = f"{name} 段[{idx}]" if idx is not None else f"{name} 段"
    if not (isinstance(item, (list, tuple)) and len(item) in _SEG_LEN):
        got = (f"{type(item).__name__}"
               f"(len={len(item) if hasattr(item, '__len__') else '?'})")
        raise ValueError(
            f"{where}需为 (tensor, area, strength[, start, end]) "
            f"3 或 5 元组，got {got}")
    if len(item) == 5:
        t, area, strength, t0, t1 = item
    else:
        t, area, strength = item
        t0, t1 = 0.0, 1.0
    if not torch.is_tensor(t):
        raise ValueError(f"{where}张量缺失，got {type(t).__name__}")
    return (t, area, float(strength), float(t0), float(t1))


def as_cond_segments(cond, name="cond"):
    """COND → 统一段契约 ``[(tensor, area|None, strength, start, end), ...]``。

    area = (ly, lx, lh, lw) latent 像素坐标；start/end 为采样进度窗口。
    接受的全部形态见上方形态表注释；不可识别的形态抛 ValueError（带
    具体类型与长度，便于定位是哪个节点产出的怪东西）。
    """
    # ① 结构化协议（节点仓的 Conditioning 层次）
    if hasattr(cond, "to_segments"):
        return [_seg_from_tuple(it, name, i)
                for i, it in enumerate(cond.to_segments())]

    # ② cond.pack 产物
    if isinstance(cond, dict) and "__cond_pack__" in cond:
        return [_seg_from_tuple(
                    (it["tensor"], it.get("area"), it.get("strength", 1.0),
                     it.get("start", 0.0), it.get("end", 1.0)), name, i)
                for i, it in enumerate(cond["__cond_pack__"])]

    # ③④ SDXL 两种：SDXLSegments 先于 SDXLCond 判（前者是 list 子类）
    if isinstance(cond, SDXLSegments):
        return [_seg_from_tuple(it, name, i) for i, it in enumerate(cond)]
    if isinstance(cond, SDXLCond):
        return [(cond.embeds, None, 1.0, 0.0, 1.0)]

    # ⑤ 段列表
    if isinstance(cond, list):
        segs = [_seg_from_tuple(it, name, i) for i, it in enumerate(cond)]
        if not segs:
            raise ValueError(f"{name}: COND 段列表为空")
        return segs

    # 其他 dict（典型是 SD3 的 embeds+pooled）——这条管线不适用，显式报错
    if isinstance(cond, dict):
        raise ValueError(
            f"{name}: 不支持 dict 形态 COND（{sorted(cond)[:4]}…）——"
            f"SD3 的 embeds+pooled 走 sd3-* 配套算子，不要混用")

    # ⑥ 裸张量
    if not torch.is_tensor(cond):
        raise ValueError(
            f"{name}: COND 需为张量或已知 COND 形态，got {type(cond).__name__}")
    return [(cond, None, 1.0, 0.0, 1.0)]


def _merge_added(base, extra):
    """合并 added_cond_kwargs（None 安全）：extra 覆盖 base 的同名键。
    用于 SDXL（text_embeds/time_ids）与 IPAdapter（image_embeds）叠加。"""
    if extra is None:
        return base
    if base is None:
        return extra
    out = dict(base)
    out.update(extra)
    return out


def sdxl_time_ids(width, height, dtype, device, crops=(0, 0)):
    """SDXL time_ids：单行 6 元组 (orig_h, orig_w, crop_top, crop_left,
    target_h, target_w)，与 diffusers `_get_add_time_ids` 同构；
    批内复制由调用方按需 repeat。"""
    ids = [int(height), int(width), int(crops[0]), int(crops[1]),
           int(height), int(width)]
    return torch.tensor([ids], dtype=dtype, device=device)


def build_sdxl_added(seg_mode, batch, tids, pos_pooleds, neg_pooleds,
                     n_pos_segs=1, n_neg_segs=1):
    """构造 SDXL 的 added_cond_kwargs（纯函数，无 GPU 可单测）。

    返回 (adds, side_extras)：
    - seg_mode='cat'：adds = 单个 dict，text_embeds 按 CFG 惯序 [neg, pos] 拼批，
      time_ids 复制 2b 行（与 hidden=cat([neg,pos]) 批序严格一致）
    - seg_mode='split'：adds = (neg_dict, pos_dict)，各 b 行
    - seg_mode='area'：side_extras = (neg 每段 dict, pos 每段 dict)，adds=None
    每段自带 pooled（SDXLSegments）——与 ComfyUI 每条 conditioning 带 pooled 同语义。
    pooled 缺失（混入 SD1.x 张量 cond）→ 报错而非静默零填充。"""
    def pooled_at(pooleds, k, side):
        p = pooleds[k] if pooleds and k < len(pooleds) else None
        if p is None:
            raise ValueError(
                f"SDXL conditioning 第 {k} 段缺 pooled（{side} 侧）："
                f"请勿把 SD1.x 张量 cond 与 SDXL cond 混用")
        return p.expand(batch, -1)

    tid_b = tids.repeat(batch, 1)

    def seg_add(pooleds, k, side):
        return {"text_embeds": pooled_at(pooleds, k, side), "time_ids": tid_b}

    if seg_mode == "cat":
        return {
            "text_embeds": torch.cat([pooled_at(neg_pooleds, 0, "neg"),
                                      pooled_at(pos_pooleds, 0, "pos")]),
            "time_ids": tids.repeat(2 * batch, 1),
        }, None
    if seg_mode == "split":
        return (seg_add(neg_pooleds, 0, "neg"),
                seg_add(pos_pooleds, 0, "pos")), None
    return None, (
        [seg_add(neg_pooleds, k, "neg") for k in range(n_neg_segs)],
        [seg_add(pos_pooleds, k, "pos") for k in range(n_pos_segs)],
    )


def check_sdxl_pooled_dim(pipe, pooled):
    """校验 pooled（text_embeds）维度与 UNet added embedding 的期望一致：
    expected = unet.add_embedding.linear_1.in_features - addition_time_embed_dim*6。
    早失败 + 报错可读（否则要在 UNet 内部报 shape mismatch）。"""
    unet = getattr(pipe, "unet", None)
    cfg = getattr(unet, "config", None)
    dim = getattr(cfg, "addition_time_embed_dim", None)
    if dim is None or pooled is None:
        return
    try:
        expected = int(unet.add_embedding.linear_1.in_features) - int(dim) * 6
    except Exception:  # 结构不标准（子类/自定义 UNet）：放弃校验
        return
    got = int(pooled.shape[-1])
    if got != expected:
        raise ValueError(
            f"SDXL pooled（text_embeds）维度 {got} 与 UNet 期望不符："
            f"应为 {expected}（= add_embedding 输入 {expected + int(dim) * 6} "
            f"- addition_time_embed_dim {dim} × 6）；"
            f"请确认 checkpoint 与文本编码器同属一个 SDXL 模型")


def exec_device_of(pipe):
    """取执行设备：offload（model/sequential）模式下子模块驻留 meta/cpu，
    pipe.device 属性会返回 meta（取第一个模块的设备），必须用 diffusers 记录的
    _execution_device（offload 钩子的实际计算设备）。无 offload 时回退 pipe.device。"""
    dev = getattr(pipe, "_execution_device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    dev = pipe.device
    if str(dev) == "meta":  # 双保险：meta 无意义，落到可用设备
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dev


# ---------- offload 大件驻留管理（B3，exec 795/796 事故） ----------
#
# 背景：`offload=model` 的钩子是**惰性**的（accelerate `cpu_offload_with_hook`：
# 下一个模块前向时才把上一个搬回 CPU），而本服务是手动采样循环——只调 unet。
# 于是编码阶段上卡的 text_encoder / VAE 没人“顶”它下车，采样全程赖在显存里。
# 
# **实测尺寸（2026-10-16 真机 module_map）**——8GB 卡上这四件加起来就是装不下：
#   SDXL UNet fp16        4897MB   ← 注意：不是 2.5GB（2.567B 参数 × 2B ≈ 5GB）
#   SDXL ControlNet fp16  2386MB
#   CLIP-G (text_encoder_2) 1325MB + CLIP-L 235MB
#   VAE fp32               319MB
# 合计 ~9.2GB > 物理 8192MB ⇒ WSL2/WDDM 不报 OOM、借主机内存 ⇒ 每步经 PCIe
# 取权重（exec 795：170~210s/步；干净对照 40s/步）。
# 所以 B3 只做两件能做的事：① 把不参与循环的 CLIP/VAE 搬下车（省 1.6GB）；
# ② 按余量决定 CN 常驻/按次搬移。[sample] 会打印“想不出办法就直说”的告警——
# SDXL+CN 在 8GB 上本来就超容，真解是 offload=sequential / SD1.5 / 降分辨率。


def _hook_managed(module):
    """该模块是否处于 accelerate offload 钩子管理下（可安全手工搬走）。"""
    return getattr(module, "_hf_hook", None) is not None


def is_offloaded_pipe(pipe):
    """管道是否启用 offload（model/sequential 档）——用 unet 上的钩子判定。"""
    return _hook_managed(getattr(pipe, "unet", None))


def park_idle_components(pipe, names=("text_encoder", "text_encoder_2",
                                     "text_encoder_3", "vae")):
    """把不参与采样循环的大件送回 CPU，返回 [(名字, MB)] 供日志。

    安全前提：**只动受 offload 钩子管理的模块**（钩子会在需要时自己搬回来）；
    未启用 offload 的常驻管道绝不动（搬下去没人搬回来 ⇒ 下次编码/解码设备不匹配）。
    """
    moved = []
    for name in names:
        mod = getattr(pipe, name, None)
        if mod is None or not _hook_managed(mod):
            continue
        try:
            p = next(mod.parameters())
        except StopIteration:
            continue
        dev = str(p.device)
        # 只处理“确实在卡上”的模块：已在 CPU 的不用管；sequential offload 下参数在
        # meta（真权重在 cpu_state_dict），碰它会打乱钩子状态 ⇒ 一律跳过。
        if "cuda" not in dev:
            continue
        mb = _module_mb(mod)
        try:
            mod.to("cpu")
        except Exception:  # noqa: BLE001 - 搬不动就算了，不影响采样
            continue
        moved.append((name, mb))
    if moved:
        torch.cuda.empty_cache()
        print("[sample] offload 大件下车（不参与采样循环）："
              + ", ".join(f"{n} {mb:.0f}MB" for n, mb in moved), flush=True)
    return moved


def _module_mb(mod):
    try:
        return sum(x.numel() * x.element_size() for x in mod.parameters()) / 1024**2
    except Exception:  # noqa: BLE001 - 诊断不抛
        return 0.0


def available_vram_bytes():
    """当前可用显存（驱动余量 + 可回收缓存）——与 ModelManager._free_bytes 同口径。"""
    if not torch.cuda.is_available():
        return 0
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:  # pragma: no cover
        return 0
    cached = 0
    try:
        cached = max(0, torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0))
    except Exception:  # pragma: no cover
        pass
    return int(free + cached)


def total_vram_bytes():
    """物理显存总量（字节）；无 CUDA 返回 0。"""
    if not torch.cuda.is_available():
        return 0
    try:
        _free, total = torch.cuda.mem_get_info()
        return int(total)
    except Exception:  # pragma: no cover
        return 0


class ControlNetPlacement:
    """ControlNet 驻留策略（B3）：装得下就常驻（每步零搬运），装不下就按次搬移。

    为什么不能一律常驻（exec 795 现形）：SDXL ControlNet fp16 是 **2.5GB**
    （`load_controlnet` 里无条件 `cn.to("cuda")`，注释里“~0.72GB”是按 SD1.5 写的），
    它 + UNet 2.56 + CLIP 1.64 + VAE 0.34 就已经超过 8GB 卡。
    为什么不能一律按次搬：每步 2×CN 体积的 PCIe（PCIe 3.0 x16 约 1~2s/步）
    虽然比抖动快得多，但常驻时是零；所以按实测余量二选一，且**采样前定死**
    （逐步改策略反而引入抖动）。
    """

    RESERVE_MB = 512   # 给 CN 前向的中间张量留的余量
    FACTOR = 1.15

    def __init__(self, cn, device, peers=()):
        self.cn = cn
        self.device = device
        # 采样循环期间会**常驻上卡**的其它大件（通常就是 unet）：
        # 判断“放不放得下 CN”时必须算上它们。
        # 实测教训（exec 796，2026-10-16）：不算 peers 时 CN 看到“可用 4672MB ≥ 需要
        # 3256MB”就决定常驻，随后 UNet 4897MB 也上卡 ⇒ 7383MB + 激活 > 物理 8192MB
        # ⇒ 照样溢出（reserved 8988MB > 8192MB，80s/步）。
        self.peers = [p for p in (peers or ()) if p is not None]
        self.per_step = False
        self.mb = _module_mb(cn) if cn is not None else 0.0

    def _on_card(self, mod):
        """是否已上卡（只有 cuda 算；meta=sequential offload 的占位设备，不算）。"""
        try:
            return "cuda" in str(next(mod.parameters()).device)
        except StopIteration:
            return False

    def _peers_pending_mb(self):
        """还未上卡、但采样循环期间会常驻的 peers 体积（估算放大同 FACTOR）。"""
        return sum(_module_mb(p) * self.FACTOR for p in self.peers
                   if not self._on_card(p))

    def plan(self):
        if self.cn is None:
            return self
        try:
            cur = str(next(self.cn.parameters()).device)
        except StopIteration:
            return self
        on_gpu = not cur.startswith("cpu")
        need = (self.mb * self.FACTOR + self.RESERVE_MB
                + self._peers_pending_mb())
        avail = available_vram_bytes() / 1024**2
        if on_gpu and avail + self.mb >= need:
            print(f"[sample] controlnet 保持常驻（{self.mb:.0f}MB，可用 "
                  f"{avail:.0f}MB，需为常驻 peers 预留 "
                  f"{self._peers_pending_mb():.0f}MB）", flush=True)
            self._warn_if_still_over()
            return self
        if on_gpu:
            self.cn.to("cpu")
            torch.cuda.empty_cache()
            print(f"[sample] controlnet 卸载到 CPU（余量不足：可用 {avail:.0f}MB，"
                  f"需要 {need:.0f}MB 含常驻 peers）", flush=True)
        if avail >= need:
            self.cn.to(self.device)
            print(f"[sample] controlnet 常驻上卡（{self.mb:.0f}MB，可用 "
                  f"{avail:.0f}MB）", flush=True)
        else:
            self.per_step = True
            print(f"[sample] controlnet 按次搬移（每步 {self.mb:.0f}MB，可用 "
                  f"{avail:.0f}MB 装不下常驻）", flush=True)
        self._warn_if_still_over()
        return self

    def _warn_if_still_over(self):
        """就算把 CN 停到 CPU，UNet+CN+激活也超物理显存时，把话说清楚。

        为什么要这一条：8GB 卡跑 SDXL+CN 就是**容量不够**（实测 UNet fp16
        4897MB + SDXL ControlNet fp16 2386MB + 激活 ≈ 7800~8300MB），任何驻留
        策略都只能减少抖动、不能消灭它。真解：加载时 offload=sequential（逐层
        搬移，峰值 < 1GB），或换 SD1.5/降分辨率。
        """
        total = total_vram_bytes()
        if not total or not self.mb or not self.peers:
            return
        peak = (self.mb + self.RESERVE_MB
                + sum(_module_mb(p) for p in self.peers))
        if peak * 1024**2 > total:
            print(f"[sample] WARNING: UNet+ControlNet+激活 ≈ {peak:.0f}MB 已达/超物理显存 "
                  f"{total / 1024**2:.0f}MB（WSL2 溢出＝PCIe 颠簸，分钟级/步）。"
                  f"建议：加载节点 offload 改 sequential（逐层搬移，峰值<1GB）、"
                  f"或换 SD1.5/降分辨率", flush=True)

    def run(self, *args, **kwargs):
        """CN 前向（按次搬移模式下前后各自搬运一次）。"""
        if self.cn is None:
            raise ValueError("ControlNetPlacement.run: 无 ControlNet（调用方应先判空）")
        if self.per_step:
            self.cn.to(self.device)
        try:
            return self.cn(*args, **kwargs)
        finally:
            if self.per_step:
                self.cn.to("cpu")
                torch.cuda.empty_cache()


def _enable_adapters(pipe, patches):
    """采样前启用补丁；无补丁时确保 LoRA 全部关闭（管道是常驻共享的）。"""
    if patches:
        pipe.set_adapters([n for n, _ in patches], [w for _, w in patches])
    else:
        try:
            pipe.disable_lora()
        except Exception:
            pass  # 未加载过任何 LoRA


def checkpoint_load(models, ckpt, dtype="auto", offload="auto", use_t5="auto"):
    """Checkpoint Loader：加载 checkpoint，返回同一 workflow 的 model/clip/vae 三个视图。
    dtype/offload/use_t5 为性能旋钮（auto 继承服务端环境变量）——旋钮节点化
    （dev-plan 9.6 纪律 #3）：算子参数可逐次覆盖，不同旋钮组合是独立常驻条目。"""
    key, _newly = models.load(ckpt, dtype=dtype, offload=offload, use_t5=use_t5)
    pipe = models.get(key)
    return {"model": pipe, "clip": pipe, "vae": pipe}
    return {"model": pipe, "clip": pipe, "vae": pipe}


def model_unload(models, target="", keep=None):
    """显式卸载常驻模型（Unload Model，对标 ComfyUI 的 free/unload 操作）。

    target：空 / all / * = 卸载全部；否则按名字或缓存键匹配（可省略扩展名，
    支持 vae:/cn:/motion 组合键的前缀形式）。返回 unloaded/resident 两个逗号分隔
    字符串（node 输出端口只能传字符串，便于在画布/日志里看结果）。
    keep：保留清单（仅 target=全部时生效）——淘汰除 keep 命中外的所有常驻
    （inference-ensure 清场：新流水线进来时淘汰它不需要的模型）；
    pinned/其它租约持有的条目即使不在 keep 里也会跳过。响应带 kept（keep
    实际命中的常驻键）。
    走与加载一致的淘汰路径：断对象仓库视图 → gc.collect → empty_cache。
    """
    keep = [str(t).strip() for t in (keep or []) if str(t).strip()]
    kept_keys = set()
    for t in keep:
        kept_keys.update(models.find_keys(t))
    # **mmgp pinned RAM 释放（2026-11-21）**：flux.kontext_edit 用 mmgp
    # profile 接管 transformer/vae 后，权重被复制进 ~12GB 锁页内存，
    # 由 mmgp 全局 manager 持有——model_manager unload 删对象引用也
    # 释放不掉（exec 1922：UnloadFlux 后 Wan 装配期内存爆，OOM killer
    # 静默杀 uvicorn，job 404）。卸载时同步 release mmgp。
    try:
        import mmgp.offload as _mmo
        _mgr = getattr(_mmo, "last_offload_obj", None)
        if _mgr is not None:
            _mgr.release()
            print("[model-unload] mmgp manager released（pinned RAM 归还）",
                  flush=True)
    except ImportError:
        pass
    except Exception as _e:  # noqa: BLE001
        print(f"[model-unload] WARN: mmgp release 失败（忽略）：{_e}",
              flush=True)
    done, skipped = models.unload_detail(target, keep=keep)
    resident = models.resident()
    out = {"unloaded": ",".join(done) if done else "(none)",
           "resident": ",".join(resident) if resident else "(empty)"}
    if keep:
        out["kept"] = ",".join(sorted(kept_keys)) if kept_keys else "(none)"
    # 跳过明细：节点输出只传字符串（skipped），端点/监控页另给结构化 skipped_detail
    if skipped:
        out["skipped"] = ",".join(s["key"] for s in skipped)
        out["skipped_reasons"] = "；".join(
            f"{s['key']}（{s.get('reason_text') or s['reason']}）" for s in skipped)
        out["skipped_detail"] = skipped
    return out


def clip_encode(pipe, text, width=0, height=0, clip_skip=None):
    """CLIP Text Encode：文本 → conditioning。

    按架构分派（M5 架构适配点，不动采样循环骨架）：
    - SD1.x：单 text_encoder，返回张量 COND（逐字节沿用历史行为）
    - SDXL：双 text encoder（CLIP-L/G），返回 SDXLCond（embeds + pooled）；
      直接调管道 encode_prompt，不手写编码数学（与 SD3 插件同法，
      offload 钩子/投影层/lora scale 都由 diffusers 内部处理）
    width/height 仅对 SDXL 有意义（原始尺寸 → time_ids，0=auto 由 latent 推导）；
    clip_skip 为负值表示跳过末 n 层（SDXL 常用 -2），None/0 用默认输出。"""
    if _is_sdxl(pipe):
        device = exec_device_of(pipe)
        with torch.no_grad():
            out = pipe.encode_prompt(
                prompt=text, prompt_2=None, device=device,
                num_images_per_prompt=1, do_classifier_free_guidance=False,
                clip_skip=_resolve_clip_skip(clip_skip))
        embeds, pooled = _unpack_encode_prompt(out)
        print(f"[clip.encode] sdxl embeds={tuple(embeds.shape)} "
              f"pooled={tuple(pooled.shape)} size={width}x{height}", flush=True)
        return {"cond": SDXLCond(embeds, pooled, width, height)}
    tokens = pipe.tokenizer(
        text, padding="max_length", max_length=pipe.tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    with torch.no_grad():
        cond = pipe.text_encoder(tokens.input_ids.to(exec_device_of(pipe)))[0]
    return {"cond": cond}


def _is_sdxl(pipe):
    """SDXL 判定：以管道类的 text_encoder_2 组件为准（sniff 也用它路由）。"""
    return type(pipe).__name__ == "StableDiffusionXLPipeline" \
        or getattr(pipe, "text_encoder_2", None) is not None


def _resolve_clip_skip(clip_skip):
    """clip_skip 归一化：None/0 → None（diffusers 默认，取 penultimate 层）；
    负值 n → n（diffusers 语义：使用 hidden_states[n]）。"""
    if clip_skip in (None, 0, "", "0"):
        return None
    return int(clip_skip)


def _unpack_encode_prompt(out):
    """encode_prompt 返回值解包：(embeds, pooled)。
    diffusers ≥0.33 返回 4 元组 (embeds, neg_embeds, pooled, neg_pooled)，
    更早版本返回 2 元组；两者都兼容。"""
    if isinstance(out, (tuple, list)) and len(out) == 4:
        return out[0], out[2]
    if isinstance(out, (tuple, list)) and len(out) == 2:
        return out[0], out[1]
    raise ValueError(
        f"encode_prompt 返回值形态未知（len={len(out) if isinstance(out, (tuple, list)) else type(out).__name__}），"
        f"无法解析 prompt_embeds/pooled_embeds（diffusers 版本不兼容？）")


def latent_empty(width=512, height=512, batch_size=1):
    """Empty Latent Image：按尺寸创建零 latent（噪声在采样时注入）。"""
    if width % 8 or height % 8:
        raise ValueError("width/height must be multiples of 8")
    latent = torch.zeros((batch_size, 4, height // 8, width // 8),
                         dtype=torch.float16, device="cuda")
    return {"latent": latent}


def resolve_span(steps, denoise=1.0, start_at_step=0, end_at_step=0):
    """KSampler Advanced 步区间解析（纯函数，便于无 GPU 单测）。
    返回采样要执行的时间步区间 [start, end)：
    - start_at_step>0：显式分段起点（封顶 steps-1），优先于 denoise
    - 否则 denoise>=0.999 从头（start=0）；denoise<1 按既有语义推算起点
    - end_at_step<=0 或越界时跑到尾（end=steps）
    区间为空（end<=start）抛 ValueError。"""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if start_at_step > 0:
        start = min(start_at_step, steps - 1)
    elif denoise >= 0.999:
        start = 0
    else:
        start = min(int(round(steps * (1 - denoise))), steps - 1)
    end = steps if end_at_step <= 0 else min(end_at_step, steps)
    if end <= start:
        raise ValueError(
            f"empty sampling span: start={start} end={end} (steps={steps})")
    return start, end


def sample(model, pos, neg, base, seed=-1, steps=20, cfg=7.0,
           sampler_name=DEFAULT_SAMPLER, scheduler=DEFAULT_SCHEDULER,
           denoise=1.0, start_at_step=0, end_at_step=0, add_noise=True,
           control=None, preview_cb=None, interrupt_check=None,
           cfg_strategy=None, cfg_rescale=None, cfg_pp_x0=0.0):
    """KSampler：手动采样循环，返回 {'latent': ..., 'seed': 实际种子}。
    sampler_name（更新公式）× scheduler（sigma 曲线：normal/karras/exponential/beta）
    自由组合（M2 解耦）；旧一体名 dpmpp_2m_karras 兼容（见 app.samplers）。
    model 可为裸 pipe 或带 LoRA 补丁的 ModelRef（采样前启用、采样后关闭）。

    分段采样（KSampler Advanced，对标 ComfyUI）：
    - start_at_step>0：从该步开始（优先于 denoise），输入 latent 按该步
      噪声水平加噪（add_noise=True）或直接当作该步状态接力（add_noise=False，
      用于接上一段 end_at_step 提前停下的输出——此时 latent 天然带残余噪声）
    - end_at_step>0：跑到该步停下（不含），返回带残余噪声的 latent 供接力
    - add_noise=False 且 start_at_step=0/denoise=1：输入 latent 原样起步
      （ComfyUI disable noise 语义，使用者自负）
    - 默认值（0/0/True + denoise）下与历史行为逐字节一致

    CFG 策略（对标 ComfyUI CFGGuider / sampler_cfg_function 可插拔）：
    - cfg_strategy: standard（默认，与历史逐字节一致）/ rescale（SD3 论文，
      抑制高 cfg 过曝）/ cfg_pp（CFG++，低步数更稳）/ none
    - cfg_rescale : rescale 混合系数（默认 0.7）
    - cfg_pp_x0   : cfg_pp 的 x0 插值系数（0=退化 standard）
    三者都支持**环境变量兜底**（FLOWX_CFG_STRATEGY / FLOWX_CFG_RESCALE）——
    因为核心算子的包装层在 /models/plugins.d/（不在仓库），改包装层要
    等机器在线；用环境变量可以让策略切换立刻生效、无需改插件代码。

    注入四类（M4/M5 采样循环改造；均为可选，全缺省时走既有快速路径，逐字节不变）：
    - control（CONTROL 对象，controlnet.apply 产物）：步窗口内逐步跑 ControlNet
      前向，残差×strength 注入 unet（down/mid_block_additional_residuals）；
      整图 cond 且正/负等长时按 diffusers CFG 惯例拼批（单次 cn+unet 前向）
    - COND 段列表（cond.set_area 产物）：每段单独前向，按区域 mask×strength
      加权混合（ComfyUI 同款求和语义：重叠区域影响叠加，不归一化）；
      与 control 互斥（每段都跑 controlnet 成本×N，明确报错）
    - noise_mask（LatentBundle，latent.set_noise_mask 产物）：每步后把 mask
      外区域混回原始 latent 的当步加噪版（局部重绘）
    - ipa（IPABundle，ipadapter.apply 产物）：临时换装 IPAdapter 注意力
      处理器，每步前向带 added_cond_kwargs 图像 embeds（CFG：负向为零向量/
      零图编码），weight×步窗口经处理器 scale 逐步改写；采样后恢复原处理器。
      与 control/area/noise_mask 正交可叠加
    - SDXL（M5，由 COND 自动携带）：pos/neg 为 SDXLCond（clip.encode 产物）
      时构造 added_cond_kwargs = {text_embeds: pooled, time_ids: 尺寸六元组}
      随每次 unet/controlnet 前向注入；区域条件下每段带自己的 pooled。
      SD1.x 的 COND（张量）无 pooled ⇒ 本条不激活。

    preview_cb 可选：签名 preview_cb(latents, step_index, total)，在每一步
    去噪后回调（由调用方注入预览录制，如 app.preview.PreviewRecorder），
    本层不感知网络。
    interrupt_check 可选：无参回调，每步采样前调用，抛异常即中断
    （由调用方注入取消检查，如 app.execution.check_cancelled）。"""
    sampler_name, scheduler = resolve_sampler(sampler_name, scheduler)

    pipe, patches = resolve_pipe(model)
    ipa = getattr(model, "ipa", None)  # ipadapter.apply 产物（IPABundle）
    if patches:
        print("[sample] lora patches: "
              + ", ".join(f"{n}@{w}" for n, w in patches), flush=True)
    _enable_adapters(pipe, patches)

    seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)
    device = exec_device_of(pipe)
    # B3：采样循环只跑 unet（+ controlnet），先把编码阶段留在卡上的 CLIP/VAE
    # 送回 CPU（仅对受 offload 钩子管理的模块动手，见 park_idle_components）
    if is_offloaded_pipe(pipe):
        park_idle_components(pipe)
    else:
        # 常驻管道（offload=none）：组件本来就在卡上，不能动（搬下去没人搬回来）
        print("[sample] 未检测到 offload 钩子（常驻管道）→ 不做大件下车；"
              "若显存仍紧张，请把加载节点的 offload 设为 model/sequential", flush=True)
    sched = make_scheduler(sampler_name, scheduler, pipe.scheduler.config)
    print(f"[sample] sampler={sampler_name} scheduler={scheduler} "
          f"steps={steps} cfg={cfg}", flush=True)
    # CFG 策略：显式参数优先，否则读环境变量（改不了插件包装层时的兜底）
    if cfg_strategy is None:
        cfg_strategy = os.environ.get("FLOWX_CFG_STRATEGY", "standard")
    if cfg_rescale is None:
        cfg_rescale = float(os.environ.get("FLOWX_CFG_RESCALE", "0.7"))
    if str(cfg_strategy).lower() not in ("standard", "", "default"):
        print(f"[sample] cfg_strategy={cfg_strategy} rescale={cfg_rescale}",
              flush=True)

    sched.set_timesteps(steps, device=device)
    timesteps = sched.timesteps

    base_samples, noise_mask = resolve_latent(base)
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(base_samples.shape, generator=gen, device=device,
                        dtype=base_samples.dtype)

    start, end = resolve_span(steps, denoise, start_at_step, end_at_step)
    if start_at_step > 0 and denoise < 0.999:
        print(f"[sample] start_at_step={start_at_step} 优先，denoise={denoise} "
              f"被忽略", flush=True)
    ts = timesteps[start:end]
    if not add_noise:
        # 接力模式：输入 latent 已是 start 步的状态（含残余噪声），不再加噪
        latents = base_samples.clone()
        print(f"[sample] add_noise=False -> 接力输入 latent，"
              f"span=[{start},{end})", flush=True)
    elif start_at_step <= 0 and denoise >= 0.999:
        latents = (noise * sched.init_noise_sigma).to(base_samples.dtype)
    else:
        latents = sched.add_noise(base_samples, noise,
                                  timesteps[start:start + 1]).to(base_samples.dtype)
        print(f"[sample] denoise={denoise} start_at_step={start_at_step} "
              f"-> skip first {start} steps", flush=True)
    if end < steps:
        print(f"[sample] end_at_step={end} -> 提前停，latent 带残余噪声可接力",
              flush=True)

    b = base_samples.shape[0]

    # noise_mask（局部重绘）：mask 外区域每步混回原始 latent 的当步加噪版
    if noise_mask is not None:
        noise_mask = noise_mask.to(device=latents.device, dtype=latents.dtype)
        if tuple(noise_mask.shape[-2:]) != tuple(latents.shape[-2:]):
            raise ValueError(
                f"noise_mask 尺寸 {tuple(noise_mask.shape[-2:])} 与 latent "
                f"{tuple(latents.shape[-2:])} 不符（需同分辨率 latent）")
        if noise_mask.shape[0] == 1 and b > 1:
            noise_mask = noise_mask.expand(b, -1, -1, -1)
        print("[sample] noise_mask 生效：mask 外区域每步混回原 latent", flush=True)

    # COND 归一化为段列表；裸张量（无区域、strength=1）为 plain
    pos_segs = as_cond_segments(pos, "pos")
    neg_segs = as_cond_segments(neg, "neg")
    def _seg_plain(segs):
        if len(segs) != 1:
            return False
        seg = segs[0]
        # as_cond_segments 已统一成 5 元组契约，无需再判长度
        return (seg[1] is None and seg[2] == 1.0
                and seg[3] <= 0.0 and seg[4] >= 1.0)

    pos_plain = _seg_plain(pos_segs)
    neg_plain = _seg_plain(neg_segs)
    # control 归一化为 ControlBundle 列表：单 CONTROL（旧行为）与多 CONTROL
    # 链（controlnet.apply 串接产物）统一处理，多 CN 时残差求和（ComfyUI 同款）。
    controls = None
    if control is not None:
        controls = [c for c in (control if isinstance(control, list)
                                else [control]) if c is not None] or None

    if controls is not None and not (pos_plain and neg_plain):
        raise ValueError(
            "controlnet 暂不与 cond.set_area 组合（每段都要跑 controlnet，"
            "成本×N）；请仅用整图 cond 或先去掉 control")

    # ControlNet 预准备：每路各自的 hint（按采样分辨率转张量）、步窗口、
    # InstantID 覆写对与驻留策略
    cn_ctrls = []
    if controls is not None:
        import numpy as np  # 懒加载：模块级保持纯 torch 面（无 GPU 单测可导入）
        hp, wp = latents.shape[2] * 8, latents.shape[3] * 8
        for ci, c in enumerate(controls):
            img = c.image
            if img.size != (wp, hp):
                img = img.resize((wp, hp), Image.BILINEAR)
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            hint = torch.from_numpy(arr).permute(2, 0, 1)[None]
            hint = hint.to(device=device, dtype=pipe.unet.dtype)
            hint = hint.expand(b, -1, -1, -1)
            win_lo = round(c.start_percent * len(ts))
            win_hi = round(c.end_percent * len(ts))
            # InstantID 覆写对（hidden_neg/hidden_pos 非 None 时）：搬到执行设备
            neg_tok = pos_tok = None
            if c.hidden_pos is not None:
                neg_tok = c.hidden_neg.to(device=device,
                                          dtype=pipe.unet.dtype).expand(
                                              b, -1, -1)
                pos_tok = c.hidden_pos.to(device=device,
                                          dtype=pipe.unet.dtype).expand(
                                              b, -1, -1)
                print(f"[sample] controlnet[{ci}] hidden 覆写（InstantID）："
                      f"tokens={tuple(pos_tok.shape)}", flush=True)
            # B3：CN 驻留策略（装得下常驻／装不下按次搬移）——采样前定死。
            # peers=unet + 其余 CN：判断余量时必须算上同期限驻的大件
            # （实测 exec 796）。
            place = ControlNetPlacement(
                c.controlnet, device,
                peers=(getattr(pipe, "unet", None),
                       *(x.controlnet for j, x in enumerate(controls)
                         if j != ci))).plan()
            cn_ctrls.append({"bundle": c, "hint": hint, "win_lo": win_lo,
                             "win_hi": win_hi, "neg_tok": neg_tok,
                             "pos_tok": pos_tok, "place": place})
            print(f"[sample] controlnet[{ci}] strength={c.strength} "
                  f"window=[{win_lo},{win_hi}) of {len(ts)} steps", flush=True)

    def cn_residuals(i, inp, t, hidden, added=None, side=None):
        """当前步的 controlnet 残差求和（窗口外/无 control 返回 None）。
        多 CN：窗口内的每路各自前向（残差已乘各自 strength），down 逐块、
        mid 相加——ComfyUI 多 ControlNet 同款求和语义。
        inp/hidden 批数与 unet 输入一致（cat 拼批 2b 时 hint 复制两份）。
        side：split 模式下告知当前是 neg/pos 侧（InstantID 覆写对选边用，
        cat 模式 None——按批数拼 [neg,pos]）。
        added：SDXL ControlNet 必需（text_embeds/time_ids），SD1.x 传 None。"""
        if not cn_ctrls:
            return None
        acc_down = acc_mid = None
        for c in cn_ctrls:
            if not (c["win_lo"] <= i < c["win_hi"]):
                continue
            h = c["hint"] if inp.shape[0] == b else torch.cat(
                [c["hint"], c["hint"]])
            hid = hidden
            if c["pos_tok"] is not None:
                # InstantID：CN cross-attention 吃投影后的人脸 token（官方语义：
                # 文本 hidden 整体被覆写，负向 = resampler(零特征)）
                hid = torch.cat([c["neg_tok"], c["pos_tok"]]) \
                    if inp.shape[0] == 2 * b else \
                    (c["neg_tok"] if side == "neg" else c["pos_tok"])
            kw = {"added_cond_kwargs": added} if added is not None else {}
            down, mid = c["place"].run(
                inp, t, encoder_hidden_states=hid, controlnet_cond=h,
                conditioning_scale=c["bundle"].strength, return_dict=False,
                **kw)
            if acc_down is None:
                acc_down, acc_mid = list(down), mid
            else:
                acc_down = [a + d for a, d in zip(acc_down, down)]
                acc_mid = acc_mid + mid
        if acc_down is None:
            return None
        return acc_down, acc_mid

    # IPAdapter 装配（ipadapter.apply 产物，节点仓 _common/server_ops/ipadapter.py）：
    # 临时换装 IPAdapter 注意力处理器 + image 投影层，采样后 try/finally
    # 恢复原样（常驻管道不被污染）。weight/步窗口经逐步改写处理器 scale
    # 实现（0.35.2 的 IPAdapter 处理器读自身 scale 属性；窗口外置 0 →
    # 处理器跳过 IP 注意力，零额外开销）。embeds 为原始 CLIP 输出
    # （未过投影层），unet 的 encoder_hid_proj（ip_image_proj）负责投影。
    ipa_procs = []
    ipa_added_cat = ipa_added_pos = ipa_added_neg = None
    ipa_lo = ipa_hi = 0
    _ipa_old = None
    if ipa is not None:
        _ipa_old = (pipe.unet.attn_processors.copy(),
                    pipe.unet.encoder_hid_proj,
                    pipe.unet.config.get("encoder_hid_dim_type"))
        pipe.load_ip_adapter(ipa["state_dict"], subfolder="", weight_name="",
                             image_encoder_folder=None)
        from diffusers.models.attention_processor import (
            IPAdapterAttnProcessor, IPAdapterAttnProcessor2_0)
        ipa_procs = [p for p in pipe.unet.attn_processors.values()
                     if isinstance(p, (IPAdapterAttnProcessor,
                                       IPAdapterAttnProcessor2_0))]
        def _ipa_expand(e):
            # diffusers MultiIPAdapterImageProjection 要求每项
            # [batch, num_images, (seq,) embed_dim]——先补 num_images 维再扩
            # batch（真机发现：缺这一维会被 reshape 成扁平向量，投影层
            # 报 mat1/mat2 维度不匹配）
            return e.unsqueeze(1).expand(b, 1, *e.shape[1:])
        pos_ie = _ipa_expand(ipa["pos_embeds"])
        neg_ie = _ipa_expand(ipa["neg_embeds"])
        ipa_added_cat = {"image_embeds": [torch.cat([neg_ie, pos_ie])]}
        ipa_added_pos = {"image_embeds": [pos_ie]}
        ipa_added_neg = {"image_embeds": [neg_ie]}
        ipa_lo = round(ipa["start_percent"] * len(ts))
        ipa_hi = round(ipa["end_percent"] * len(ts))
        print(f"[sample] ipadapter '{ipa.get('name', '?')}' "
              f"weight={ipa['weight']} window=[{ipa_lo},{ipa_hi})/{len(ts)}",
              flush=True)

    def ipa_scale_for(i):
        """按步窗口改写 IPAdapter 处理器强度（窗口外 0 → 处理器跳过）。"""
        if not ipa_procs:
            return
        w = ipa["weight"] if ipa_lo <= i < ipa_hi else 0.0
        for p in ipa_procs:
            p.scale = [w] * len(p.scale)

    def unet_forward(inp, t, hidden, res, added=None):
        """带可选残差/IPAdapter 注入的 unet 前向。"""
        kw = {}
        if res is not None:
            kw["down_block_additional_residuals"] = res[0]
            kw["mid_block_additional_residual"] = res[1]
        if added is not None:
            kw["added_cond_kwargs"] = added
        return pipe.unet(inp, t, encoder_hidden_states=hidden, **kw).sample

    # 前向路径分派：cat（既有拼批，逐字节不变）/ split（既有双前向）/ area（分段混合）
    hidden = None
    seg_mode = "cat"
    if pos_plain and neg_plain:
        pos_e = pos_segs[0][0].expand(b, -1, -1)
        neg_e = neg_segs[0][0].expand(b, -1, -1)
        # 正/负 cond 序列长度不一致（cond.combine 拼接产物）：分两次 UNet 前向，
        # 不做零填充（pad 会作为额外 token 参与注意力污染语义）；长度一致时
        # 保持既有的 neg/pos 拼批单次前向（行为逐字节不变）
        if pos_e.shape[1] != neg_e.shape[1]:
            seg_mode = "split"
            print(f"[sample] cond 长度不一致 pos={pos_e.shape[1]} "
                  f"neg={neg_e.shape[1]}：分两次 UNet 前向", flush=True)
        else:
            hidden = torch.cat([neg_e, pos_e])
    else:
        seg_mode = "area"
        # 区域 mask 预编译（latent 分辨率），裁剪到 latent 范围内
        h_l, w_l = latents.shape[-2:]

        def _seg_mask(area):
            ly, lx, lh, lw = area
            y0, x0 = max(0, ly), max(0, lx)
            y1, x1 = min(h_l, ly + lh), min(w_l, lx + lw)
            if y1 <= y0 or x1 <= x0:
                raise ValueError(
                    f"cond.set_area: 区域 {tuple(area)} 与 latent "
                    f"{h_l}x{w_l} 无交集")
            m = latents.new_zeros(1, 1, h_l, w_l)
            m[0, 0, y0:y1, x0:x1] = 1.0
            return m

        pos_masks = [None if a is None else _seg_mask(a)
                     for a in (x[1] for x in pos_segs)]
        neg_masks = [None if a is None else _seg_mask(a)
                     for a in (x[1] for x in neg_segs)]
        print(f"[sample] cond 分段：pos={len(pos_segs)} 段 "
              f"neg={len(neg_segs)} 段，按区域 mask×strength 混合", flush=True)

        def blend_side(segs, masks, inp, t, added=None, extras=None,
                       progress=0.0):
            """逐段前向 + 区域加权混合（求和语义，不归一化——与 ComfyUI 一致，
            重叠区域影响叠加；无 area 的段视为整图）。

            extras：每段的额外 added_cond_kwargs（SDXL 每段自带 pooled）。
            progress：当前采样进度 0~1。段带 [t0,t1) 窗口时仅窗口内生效
            （对齐 ComfyUI ConditioningSetTimestepRange：区间外整段跳过，
            既避免不该生效的条件污染，也省一次 UNet 前向）。"""
            out = None
            used = 0
            for k, (seg, m) in enumerate(zip(segs, masks)):
                # 5 元组契约：(tensor, area, strength, start, end)
                tensor, _area, s, t0, t1 = seg
                if (t0 > 0.0 or t1 < 1.0) and not (t0 <= progress < t1):
                    continue          # 窗口外：整段跳过
                used += 1
                a = _merge_added(added, extras[k] if extras else None)
                kw = {"added_cond_kwargs": a} if a is not None else {}
                e = tensor.expand(b, -1, -1)
                o = pipe.unet(inp, t, encoder_hidden_states=e, **kw).sample
                if m is not None:
                    o = o * m
                if s != 1.0:
                    o = o * s
                out = o if out is None else out + o
            if used == 0:
                # 全部段都不在当前窗口（例如只在后段生效的条件）→ 用首段
                # 兜底，保证仍有条件可用（ComfyUI 同场景用 cond 列表回退）
                seg, m = segs[0], masks[0]
                a = _merge_added(added, extras[0] if extras else None)
                kw = {"added_cond_kwargs": a} if a is not None else {}
                out = pipe.unet(inp, t, encoder_hidden_states=seg[0].expand(b, -1, -1),
                                **kw).sample
                if m is not None:
                    out = out * m
                if seg[2] != 1.0:
                    out = out * seg[2]
            return out

    # ---- SDXL added_cond_kwargs（M5）：text_embeds + time_ids ----
    # 仅在 COND 带 pooled（SDXLCond / SDXLSegments）时激活；SD1.x 的
    # added 保持 None ⇒ 前向逐字节不变。
    pos_pooleds = cond_pooleds(pos)
    neg_pooleds = cond_pooleds(neg)
    sdxl_adds = None         # cat：单 dict；split：(neg, pos)
    sdxl_side_extras = None  # area：(neg 每段, pos 每段) 的 dict 列表
    if pos_pooleds is not None or neg_pooleds is not None:
        if pos_pooleds is None or neg_pooleds is None:
            raise ValueError(
                "SDXL conditioning 需正/负两侧都带 pooled（SDXLCond）：检测到"
                "一侧是 SDXL cond、另一侧是 SD1.x 张量 cond，同一采样不能混用两种架构")
        check_sdxl_pooled_dim(pipe, pos_pooleds[0])
        w0, h0 = cond_size(pos)
        if not (w0 and h0):
            w0, h0 = cond_size(neg)
        if not (w0 and h0):  # auto：由 latent 尺寸推导（txt2img/i2i 同尺寸语义）
            w0, h0 = latents.shape[3] * 8, latents.shape[2] * 8
        tids = sdxl_time_ids(w0, h0, latents.dtype, latents.device)
        sdxl_adds, sdxl_side_extras = build_sdxl_added(
            seg_mode, b, tids, pos_pooleds, neg_pooleds,
            len(pos_segs), len(neg_segs))
        print(f"[sample] sdxl added_cond: text_embeds={tuple(pos_pooleds[0].shape)} "
              f"time_ids={tuple(tids.shape)} size={w0}x{h0}", flush=True)

    t0 = time.time()
    try:
        with torch.no_grad(), _sdpa_priority_ctx():
            for i, t in enumerate(ts):
                if interrupt_check is not None:
                    interrupt_check()  # 取消检查点：抛异常即中断采样
                ipa_scale_for(i)
                if seg_mode == "cat":
                    inp = sched.scale_model_input(torch.cat([latents] * 2), t)
                    added = _merge_added(ipa_added_cat, sdxl_adds)
                    res = cn_residuals(i, inp, t, hidden, added)
                    noise_pred = unet_forward(inp, t, hidden, res, added)
                    uncond, cond = noise_pred.chunk(2)
                elif seg_mode == "split":
                    inp = sched.scale_model_input(latents, t)
                    neg_add = _merge_added(ipa_added_neg, sdxl_adds[0]) \
                        if sdxl_adds else ipa_added_neg
                    pos_add = _merge_added(ipa_added_pos, sdxl_adds[1]) \
                        if sdxl_adds else ipa_added_pos
                    uncond = unet_forward(
                        inp, t, neg_e,
                        cn_residuals(i, inp, t, neg_e, neg_add, side="neg"),
                        neg_add)
                    cond = unet_forward(
                        inp, t, pos_e,
                        cn_residuals(i, inp, t, pos_e, pos_add, side="pos"),
                        pos_add)
                else:
                    inp = sched.scale_model_input(latents, t)
                    neg_adds = sdxl_side_extras[0] if sdxl_side_extras else None
                    pos_adds = sdxl_side_extras[1] if sdxl_side_extras else None
                    _prog = i / max(1, len(ts))   # 采样进度（条件窗口用）
                    uncond = blend_side(neg_segs, neg_masks, inp, t,
                                        ipa_added_neg, neg_adds,
                                        progress=_prog)
                    cond = blend_side(pos_segs, pos_masks, inp, t,
                                      ipa_added_pos, pos_adds,
                                      progress=_prog)
                # CFG 策略可插拔（standard/rescale/cfg_pp/none）——
                # 原来是硬编码 `uncond + cfg*(cond-uncond)`，等于把
                # CFG++/rescale 这类画质改进挡在门外（ComfyUI 是可插拔的）
                guided = _apply_cfg(cond, uncond, cfg,
                                    strategy=cfg_strategy,
                                    rescale=cfg_rescale,
                                    cfg_pp_x0=cfg_pp_x0)
                latents = sched.step(guided, t, latents).prev_sample
                if noise_mask is not None:
                    orig_noisy = sched.add_noise(
                        base_samples, noise, t.reshape(1)).to(latents.dtype)
                    latents = latents * noise_mask + orig_noisy * (1 - noise_mask)
                print(f"[sample] step {i+1}/{len(ts)}", flush=True)
                if preview_cb is not None:
                    try:
                        preview_cb(latents, i, len(ts))
                    except Exception as e:
                        # 预览推送绝不影响采样主流程
                        print(f"[sample] preview callback failed (ignored): {e}",
                              flush=True)
    finally:
        if _ipa_old is not None:
            try:
                # 先摘 encoder_hid_proj 再恢复处理器：Resampler 类投影
                # （plus/InstantID）内部含 Attention 子模块，挂在 unet 树里
                # 会被 set_attn_processor 的注意力层计数器计入（140 vs 144），
                # 导致恢复失败常驻管道被污染（SD1.5 标准版投影是纯 Linear
                # 无此问题，所以旧路径一直没暴露）
                pipe.unet.encoder_hid_proj = _ipa_old[1]
                pipe.unet.config["encoder_hid_dim_type"] = _ipa_old[2]
                pipe.unet.set_attn_processor(_ipa_old[0])
            except Exception as e:
                print(f"[sample] ipadapter 处理器恢复失败（常驻管道可能被污染）: "
                      f"{e}", flush=True)
        if patches:
            try:
                pipe.disable_lora()
            except Exception:
                pass
    print(f"[sample] done in {time.time()-t0:.1f}s seed={seed}", flush=True)

    return {"latent": latents, "seed": seed}


def lora_apply(models, model, lora, strength=1.0):
    """LoRA 加载：权重按 adapter 名缓存进管道，返回带补丁的新 MODEL 视图。"""
    pipe, patches = resolve_pipe(model)
    adapter = models.load_lora(models.key_of(pipe), lora)
    return {"model": ModelRef(pipe, patches + [(adapter, strength)]),
            "clip": pipe}


def motion_load(models, ckpt, motion, dtype="auto", offload="auto"):
    """Motion 加载：SD1.x checkpoint + MotionAdapter → AnimateDiffPipeline（文生视频）。
    直接收底模名（非 MODEL 引用）：组合过程需要全新实例化底模，先 checkpoint.load
    只会让旧底模被对象仓库钉在内存里（8GB WSL 会 OOM）。
    dtype/offload 为加载旋钮（auto 继承进程级默认，见 model_manager.load_motion）。
    返回与 checkpoint_load 同构的 model/clip/vae 三视图。"""
    key, _ = models.load_motion(ckpt, motion, dtype=dtype, offload=offload)
    ad_pipe = models.get(key)
    return {"model": ad_pipe, "clip": ad_pipe, "vae": ad_pipe}


def _sdpa_priority_ctx():
    """SDPA 注意力后端优先级旋钮（env SDPA_BACKENDS，逗号分隔，如
    'mem_efficient,math'）：默认空 = PyTorch 自动（flash > mem_efficient > math）。
    老卡（Pascal）上若实测 mem_efficient 可用且更快，可设 SDPA_BACKENDS 锁定；
    名字非法/硬件不支持时 sdpa_kernel 会自动回退到列表内可用后端，安全。
    """
    spec = os.environ.get("SDPA_BACKENDS", "").strip()
    if not spec:
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    table = {"flash": SDPBackend.FLASH_ATTENTION,
             "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
             "math": SDPBackend.MATH,
             "cudnn": SDPBackend.CUDNN_ATTENTION}
    bes = [table[s] for s in (x.strip().lower() for x in spec.split(",")) if s in table]
    if not bes:
        return contextlib.nullcontext()
    print(f"[sample] SDPA 后端优先级锁定: {spec}", flush=True)
    return sdpa_kernel(bes)


def _vae_maybe_tile(pipe, image_pixels):
    """大分辨率 VAE 编/解码切 tiling：分块重叠处理，峰值显存降一个数量级
    （画质无损，tile 间有重叠混合）。阈值约 1130x1430：普通出图不引入
    tiling 开销，精修大图（1152x2016 类）必开——8GB 卡上 pipe 常驻时
    整帧解码的瞬时分配（2GB+ 单块）碎片化后必然 OOM（exec 880）。"""
    vae = getattr(pipe, "vae", None)
    if vae is None or not hasattr(vae, "enable_tiling"):
        return
    if image_pixels >= 1_300_000:
        vae.enable_tiling()
    else:
        vae.disable_tiling()


def vae_decode(pipe, latents):
    """VAE Decode：latent → PIL 图像（batch>1 时为列表）。
    latent 按 VAE 实际 dtype 转换（M3：VAE 可能已独立转 fp32 防黑图，
    而采样链路 latent 保持 fp16）。LatentBundle（带 noise_mask）取 samples
    解码——mask 仅作用于采样。"""
    latents, _mask = resolve_latent(latents)
    _vae_maybe_tile(pipe, latents.shape[-2] * latents.shape[-1] * 64)
    with torch.no_grad():
        img = pipe.vae.decode(
            latents.to(dtype=pipe.vae.dtype) / pipe.vae.config.scaling_factor,
            return_dict=False)[0]
    pil = pipe.image_processor.postprocess(img, output_type="pil")
    return {"image": pil[0] if len(pil) == 1 else pil}


def vae_encode(pipe, image):
    """VAE Encode：PIL 图像（或列表）→ latent，供图生图（denoise<1）重采样。
    乘 scaling_factor 与 vae_decode 的除法互逆（ComfyUI VAEEncode 同语义）。
    输出裸张量；局部重绘请再经 latent.set_noise_mask 包 mask。"""
    images = image if isinstance(image, list) else [image]
    tensors = [pipe.image_processor.preprocess(img) for img in images]
    img_t = torch.cat(tensors).to(device=exec_device_of(pipe), dtype=pipe.vae.dtype)
    _vae_maybe_tile(pipe, img_t.shape[-2] * img_t.shape[-1])
    with torch.no_grad():
        latent = pipe.vae.encode(img_t).latent_dist.sample()
    return {"latent": (latent * pipe.vae.config.scaling_factor).to(torch.float16)}


def video_sample(model, prompt="", neg_prompt="", image=None,
                 width=832, height=480, num_frames=121, fps=24,
                 steps=50, cfg=5.0, seed=-1, decode_chunk_size=0,
                 output_type="pil", preview_cb=None, interrupt_check=None):
    """Video Sample：文/图生视频，一个算子兼容多种视频管道。
    output_type="pil"（默认）：返回 {'video': {'frames': [PIL...], 'fps': n}, 'seed': 实际种子}；
    output_type="latent"：不解码，返回 {'latent': 3D latent, 'seed': 实际种子}，
    交给 vae_decode_video 接力（decode 精度/分块成为流水线可调参数）。

    管道差异适配（不堆 if-else，按 __call__ 签名过滤参数）：
    - Wan TI2V 系：prompt 文本条件，image 可选（首帧）
    - SVD 系：image 必填（图生视频），无文本条件；cfg 映射到 min/max_guidance_scale，
      fps 是采样条件参数（SVD 的 __call__ 接受 fps）
    - decode_chunk_size>0 且管道支持时透传（VAE 分块解码省显存）

    分钟级任务——调用方应经异步 job（POST /jobs）执行；preview_cb /
    interrupt_check 语义同 sample()，经 callback_on_step_end 每步回调。"""
    import inspect

    pipe, patches = resolve_pipe(model)
    if patches:
        print("[video.sample] lora patches: "
              + ", ".join(f"{n}@{w}" for n, w in patches), flush=True)
    _enable_adapters(pipe, patches)

    seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)
    gen = torch.Generator(device=exec_device_of(pipe)).manual_seed(seed)

    sig = inspect.signature(pipe.__call__).parameters
    cls_name = type(pipe).__name__

    if "prompt" not in sig and image is None:
        raise ValueError(
            f"{cls_name} 是纯图生视频管道（image 必填），请提供首帧图像")
    if image is not None and "image" not in sig:
        raise ValueError(
            f"{cls_name} 不接受 image 输入（非图生视频管道）；"
            f"纯文生视频请断开 image 端口")

    candidates = {
        "prompt": prompt or None,
        "negative_prompt": neg_prompt or None,
        "image": image,
        "width": width, "height": height,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "guidance_scale": cfg,
        "generator": gen,
        "output_type": output_type,
        "fps": fps,  # SVD 的采样条件参数；Wan 无此参（fps 只进 mp4 元数据）
    }
    if "guidance_scale" not in sig and "min_guidance_scale" in sig:
        # SVD 系：min/max 区间引导，取恒定 cfg
        candidates.pop("guidance_scale")
        candidates["min_guidance_scale"] = cfg
        candidates["max_guidance_scale"] = cfg
    if decode_chunk_size > 0:
        candidates["decode_chunk_size"] = decode_chunk_size

    kwargs = {k: v for k, v in candidates.items() if k in sig and v is not None}
    dropped = sorted(set(candidates) - set(kwargs) - {"prompt", "negative_prompt"})
    if dropped:
        print(f"[video.sample] {cls_name} 不支持的参数已忽略: {dropped}", flush=True)

    def on_step_end(p, i, t, cb_kwargs):
        if interrupt_check is not None:
            interrupt_check()  # 取消检查点：抛 JobCancelled 即中断
        if preview_cb is not None:
            try:
                preview_cb(cb_kwargs.get("latents"), i, steps)
            except Exception as e:
                print(f"[video.sample] preview callback failed (ignored): {e}",
                      flush=True)
        return cb_kwargs

    t0 = time.time()
    try:
        call = dict(**kwargs)
        if "callback_on_step_end" in sig:
            call["callback_on_step_end"] = on_step_end
            if "callback_on_step_end_tensor_inputs" in sig:
                call["callback_on_step_end_tensor_inputs"] = ["latents"]
        out = pipe(**call)
    finally:
        if patches:
            try:
                pipe.disable_lora()
            except Exception:
                pass
    if output_type == "latent":
        # latent 模式：out.frames 即未解码的 3D latent
        # （SVD: (b,f,c,h,w)；AnimateDiff/Wan: (b,c,f,h,w)，布局交由下游自适应）
        latents = out.frames
        print(f"[video.sample] done in {time.time()-t0:.1f}s "
              f"latent={tuple(latents.shape)} seed={seed}", flush=True)
        return {"latent": latents, "seed": seed}
    frames = out.frames[0]
    print(f"[video.sample] done in {time.time()-t0:.1f}s "
          f"frames={len(frames)} seed={seed}", flush=True)
    return {"video": {"frames": frames, "fps": fps}, "seed": seed}


def vae_decode_video(pipe, latents, num_frames=0, decode_chunk_size=14,
                     force_fp32=True, fps=24):
    """VAE Decode(视频)：3D latent → PIL 帧序列。
    与管道内置 decode 等价，但把两个关键点变成显式参数：
    - force_fp32：VAE 转 fp32 解码（Pascal fp16 解码过曝/亮度漂移的修法，
      与图像管道 VAE_FP32 防黑图同源）；幂等，offload 钩子只搬设备不转 dtype
    - decode_chunk_size：分块解码控显存峰值（SVD 内置默认 14）
    复用管道私有 decode_latents（内部处理 scaling_factor 与帧维布局），
    按签名过滤参数兼容 SVD(num_frames+chunk)/AnimateDiff(无参)差异。
    num_frames<=0 时按 latent 通道维(=4)推断帧维位置。"""
    import inspect

    if force_fp32 and pipe.vae.dtype != torch.float32:
        pipe.vae.to(torch.float32)
        print("[vae.decode_video] vae -> fp32（防过曝漂移）", flush=True)
    dtype = pipe.vae.dtype
    latents = latents.to(device=exec_device_of(pipe), dtype=dtype)
    if num_frames <= 0:
        num_frames = (latents.shape[2] if latents.shape[1] == 4
                      else latents.shape[1])
    sig = inspect.signature(pipe.decode_latents).parameters
    cands = {"num_frames": num_frames, "decode_chunk_size": decode_chunk_size}
    kwargs = {k: v for k, v in cands.items() if k in sig}
    with torch.no_grad():
        video = pipe.decode_latents(latents, **kwargs)
    vp = getattr(pipe, "video_processor", None)
    if vp is None:
        raise ValueError(
            f"{type(pipe).__name__} 无 video_processor，无法后处理视频帧")
    frames = vp.postprocess_video(video, output_type="pil")[0]
    print(f"[vae.decode_video] frames={len(frames)} fp32={force_fp32} "
          f"chunk={decode_chunk_size}", flush=True)
    return {"video": {"frames": frames, "fps": fps}}


_RESAMPLE = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def embedding_load(pipe, embeddings_dir, names):
    """Textual Inversion 加载：把 embedding 文件（badhandv4/EasyNegative 等）
    载进 CLIP 文本编码器，之后在正/反提示词里直接写该词即生效（常用于负面）。
    names 逗号分隔；文件按 <EMBEDDINGS_DIR>/<name>.safetensors/.pt/.bin 查找。
    幂等：token 已在词表则跳过（管道常驻共享，加载一次全局生效）。"""
    loaded = []
    for name in [n.strip() for n in names.split(",") if n.strip()]:
        if name in pipe.tokenizer.get_vocab():
            print(f"[embedding.load] '{name}' 已在词表，跳过", flush=True)
            continue
        base = os.path.join(embeddings_dir, name)
        path = next((base + ext for ext in (".safetensors", ".pt", ".bin")
                     if os.path.isfile(base + ext)), None)
        if path is None:
            available = (sorted(os.listdir(embeddings_dir))
                         if os.path.isdir(embeddings_dir) else [])
            raise FileNotFoundError(
                f"embedding '{name}' not found in {embeddings_dir}; "
                f"available: {available or '(empty)'}")
        pipe.load_textual_inversion(path, token=name)
        loaded.append(name)
        print(f"[embedding.load] loaded {path}", flush=True)
    return {"clip": pipe}


def image_upscale(image, scale=2.0, width=0, height=0, method="lanczos"):
    """Image Upscale：图像放大，hires.fix 的前置（放大 → vae.encode →
    sample(denoise 0.3~0.5) 精修细节）。纯重采样本身不新增细节，细节由后续
    img2img 精修在更高分辨率上补出。
    尺寸二选一：width/height 均 >0 时按目标尺寸，否则按 scale 倍率；
    结果一律向下对齐 8 的倍数（VAE 编码要求尺寸可被 8 整除）。
    method 支持 lanczos（默认，质量最好）/bicubic/bilinear/nearest。
    batch 列表输入逐张处理（与 vae_decode 的 batch 输出对齐）。"""
    if method not in _RESAMPLE:
        raise ValueError(
            f"unknown method '{method}', available: {sorted(_RESAMPLE)}")

    def _up(img):
        w, h = img.size
        if width > 0 and height > 0:
            tw, th = width, height
        else:
            if scale <= 0:
                raise ValueError(f"scale must be > 0, got {scale}")
            tw, th = round(w * scale), round(h * scale)
        tw, th = max(8, tw // 8 * 8), max(8, th // 8 * 8)
        return img.resize((tw, th), _RESAMPLE[method])

    if isinstance(image, list):
        return {"image": [_up(i) for i in image]}
    return {"image": _up(image)}


def image_load(input_dir, name):
    """Load Image：读服务端 INPUT_DIR 下的本地图片 → PIL（RGB）。
    仅接受纯文件名（防路径穿越）；客户端上传走 POST /images 端点。"""
    if os.path.basename(name) != name or name in ("", ".", ".."):
        raise ValueError(f"image name must be a plain file name under INPUT_DIR, got {name!r}")
    path = os.path.join(input_dir, name)
    if not os.path.isfile(path):
        available = sorted(os.listdir(input_dir)) if os.path.isdir(input_dir) else []
        raise FileNotFoundError(
            f"image '{name}' not found in {input_dir}; available: {available or '(empty)'}")
    return {"image": Image.open(path).convert("RGB")}

