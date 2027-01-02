"""对象磁盘缓存层（P0）：ObjectStore 的 write-through 落盘 + 重启后按需回载。

为什么需要：对象仓库是纯内存态，服务重启/换机后旧对象 id 全部 404
（exec 2108 救火事故）。开启本层后，媒体/张量对象 put 时同步落盘，
get 未命中内存时从磁盘回载——跨重启 continue 不再踩死对象。

开关（**默认开**，2026-12-03 用户要求改默认；2026-11-26 曾默认关）：
- env ``OBJECT_DISK_CACHE=1`` 启动即开；缺省即开启；显式
  ``OBJECT_DISK_CACHE=0``/``false``/``off`` 关闭回纯内存旧语义
- 运行时 ``POST /objects/disk-cache {"enabled": true}`` 热切换
- 关闭时行为与历史逐字节一致（零风险）

持久化的 kind：IMAGE（PNG）、VIDEO（硬链 mp4）、AUDIO（torch.save）、
COND/LATENT/MASK（torch.save，CPU 化后序列化，失败仅记日志不影响 put）。
MODEL 类组件（TRANSFORMER/TEXT_ENCODER/VAE/MODEL/CLIP_VISION…）不持久化：
本体是盘上权重的物化，重建走 loader 节点（ResetFromNode）或
get 未命中报错里的 producer_op 提示。

配额：FIFO 按写入时间清最旧（OBJECT_CACHE_MAX_GB，默认 20GB）。
显式存档（防配额清理）走 checkpoints.py，与本层隔离。
"""
import io
import json
import os
import shutil
import threading
import time

# 可持久化的 kind → 序列化格式
_PERSIST_KINDS = {"IMAGE", "VIDEO", "AUDIO", "COND", "LATENT", "MASK"}


def _default_cache_dir(video_dir: str | None) -> str:
    base = video_dir or os.environ.get("VIDEO_DIR") or "/var/lib/flowx-inference/videos"
    return os.path.join(os.path.dirname(base.rstrip("/")), "object_cache")


class DiskCache:
    """磁盘缓存目录管理：每对象一对文件 ``<oid>.bin`` + ``<oid>.json``。

    - IMAGE 单图：.bin 是 PNG 字节；多图（list[PIL]）：<oid>.0000.png 系列
    - VIDEO：优先硬链（同分区零拷贝），失败回退复制；meta 记 fps/num_frames
    - AUDIO/COND/LATENT/MASK：torch.save（张量先迁 CPU；含梯度/钩子/模型
      引用等不可序列化结构时放弃该对象，仅记日志——put 主路径绝不受影响）
    """

    def __init__(self, cache_dir: str, max_bytes: int,
                 enabled: bool = False):
        self.dir = cache_dir
        self.max_bytes = max_bytes
        self.enabled = enabled
        self._lock = threading.Lock()

    # ---------- 写 ----------

    def write(self, oid: str, kind: str, data, meta: dict | None = None) -> bool:
        """把对象写入磁盘缓存。失败返回 False（调用方不中断主流程）。"""
        if not self.enabled or kind not in _PERSIST_KINDS:
            return False
        try:
            payload = self._encode(oid, kind, data)
        except Exception as e:  # noqa: BLE001 - 序列化失败只记日志
            print(f"[disk-cache] {kind} {oid[:8]} 序列化放弃: {e}", flush=True)
            return False
        if payload is None:
            return False
        files, fmt = payload
        with self._lock:
            os.makedirs(self.dir, exist_ok=True)
            names = []
            for fname, raw in files:
                names.append(fname)
                if raw is None:
                    continue  # VIDEO 硬链已在 _encode 完成
                tmp = os.path.join(self.dir, fname + ".tmp")
                with open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, os.path.join(self.dir, fname))
            self._write_meta(oid, kind, fmt, names, meta)
            self._sweep_quota()
        return True

    # ---------- 读 ----------

    def read(self, oid: str):
        """从磁盘回载对象；未命中/损坏返回 None（调用方按原 404 语义报错）。"""
        meta = self.info(oid)
        if meta is None:
            return None
        try:
            data = self._decode(oid, meta)
        except Exception as e:  # noqa: BLE001
            print(f"[disk-cache] {oid[:8]} 回载失败: {e}", flush=True)
            return None
        return {"kind": meta["kind"], "data": data, "meta": meta.get("meta") or {}}

    def info(self, oid: str) -> dict | None:
        """只读元数据（不回载本体）；不存在返回 None。"""
        try:
            with open(self._meta_path(oid)) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def has(self, oid: str) -> bool:
        return os.path.isfile(self._meta_path(oid))

    def purge(self, oid: str) -> bool:
        """显式删除某对象的磁盘缓存（GC 联动 / 测试用）。"""
        meta = self.info(oid)
        if meta is None:
            return False
        for fname in meta.get("files", []):
            try:
                os.remove(os.path.join(self.dir, fname))
            except OSError:
                pass
        try:
            os.remove(self._meta_path(oid))
        except OSError:
            pass
        return True

    def stats(self) -> dict:
        """缓存统计：字节数/对象数/是否启用（监控与开关端点用）。"""
        total, count = 0, 0
        try:
            for f in os.listdir(self.dir):
                if f.endswith(".json"):
                    count += 1
                else:
                    try:
                        total += os.path.getsize(os.path.join(self.dir, f))
                    except OSError:
                        pass
        except OSError:
            pass
        return {"enabled": self.enabled, "bytes": total, "objects": count,
                "dir": self.dir, "max_bytes": self.max_bytes}

    # ---------- 内部 ----------

    def _meta_path(self, oid: str) -> str:
        return os.path.join(self.dir, oid + ".json")

    def _write_meta(self, oid: str, kind: str, fmt: str, files: list,
                    meta: dict | None):
        doc = {"kind": kind, "format": fmt, "files": files,
               "created": time.time(), "meta": meta or {}}
        tmp = self._meta_path(oid) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(doc, f)
        os.replace(tmp, self._meta_path(oid))

    def _encode(self, oid: str, kind: str, data):
        """→ ([(fname, bytes|None)], fmt)；None 字节表示文件已就地写好（硬链）。"""
        if kind == "IMAGE":
            from PIL import Image  # noqa: F401
            if isinstance(data, list):
                files = []
                for i, pil in enumerate(data):
                    buf = io.BytesIO()
                    pil.save(buf, format="PNG")
                    files.append((f"{oid}.{i:04d}.png", buf.getvalue()))
                return files, "png-multi"
            buf = io.BytesIO()
            data.save(buf, format="PNG")
            return [(oid + ".png", buf.getvalue())], "png"

        if kind == "VIDEO":
            path = data.get("path") if isinstance(data, dict) else None
            if not path or not os.path.isfile(path):
                return None
            dst = os.path.join(self.dir, oid + ".mp4")
            os.makedirs(self.dir, exist_ok=True)
            if not os.path.isfile(dst):
                _link_or_copy(path, dst)
            return [(oid + ".mp4", None)], "mp4"

        if kind == "AUDIO":
            import torch
            payload = {"audio": _to_cpu(data.get("audio")),
                       "sample_rate": data.get("sample_rate")}
            buf = io.BytesIO()
            torch.save(payload, buf)
            return [(oid + ".pt", buf.getvalue())], "pt"

        # COND / LATENT / MASK：torch 结构整体序列化（张量迁 CPU）
        import torch
        buf = io.BytesIO()
        torch.save(_to_cpu(data), buf)
        return [(oid + ".pt", buf.getvalue())], "pt"

    def _decode(self, oid: str, meta: dict):
        from PIL import Image
        fmt = meta["format"]
        if fmt == "png":
            with open(os.path.join(self.dir, meta["files"][0]), "rb") as f:
                return Image.open(io.BytesIO(f.read())).convert("RGB")
        if fmt == "png-multi":
            out = []
            for fname in meta["files"]:
                with open(os.path.join(self.dir, fname), "rb") as f:
                    out.append(Image.open(io.BytesIO(f.read())).convert("RGB"))
            return out
        if fmt == "mp4":
            path = os.path.join(self.dir, meta["files"][0])
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            m = meta.get("meta") or {}
            return {"path": path, "fps": int(m.get("fps") or 24),
                    "num_frames": int(m.get("num_frames") or 0)}
        # pt（AUDIO/COND/LATENT/MASK）
        import torch
        with open(os.path.join(self.dir, meta["files"][0]), "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=False)

    def _sweep_quota(self):
        """FIFO 配额：超出 max_bytes 时按写入时间清最旧（存档不受本层管辖）。"""
        try:
            entries = []
            total = 0
            for f in os.listdir(self.dir):
                if not f.endswith(".json"):
                    continue
                mp = os.path.join(self.dir, f)
                try:
                    st = os.stat(mp)
                    with open(mp) as fh:
                        doc = json.load(fh)
                    size = sum(os.path.getsize(os.path.join(self.dir, x))
                               for x in doc.get("files", [])
                               if os.path.isfile(os.path.join(self.dir, x)))
                    entries.append((doc.get("created", st.st_mtime),
                                    f[:-5], size))
                    total += size
                except (OSError, ValueError):
                    continue
            entries.sort()  # 最旧在前
            for _, oid, size in entries:
                if total <= self.max_bytes:
                    break
                if self.purge(oid):
                    total -= size
                    print(f"[disk-cache] 配额清理 {oid[:8]}（{size >> 20}MB）",
                          flush=True)
        except OSError:
            pass


def _link_or_copy(src: str, dst: str):
    """硬链优先（同分区零拷贝，源文件被 TTL 删了副本仍在）；
    无硬链能力（Termux）或跨分区时回退复制。"""
    link = getattr(os, "link", None)
    if link is not None:
        try:
            link(src, dst)
            return
        except OSError:
            pass
    shutil.copyfile(src, dst)


def _to_cpu(obj):
    """递归把 torch 张量迁 CPU（detach），其它类型原样返回。"""
    try:
        import torch
    except ImportError:
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def from_env(video_dir: str | None = None) -> "DiskCache":
    """按环境变量构造缓存层（默认开启）。

    OBJECT_DISK_CACHE 显式 ``0``/``false``/``off`` 关闭；缺省或 ``1`` 开启；
    OBJECT_CACHE_DIR 自定义目录；OBJECT_CACHE_MAX_GB 配额（默认 20）。
    """
    raw = os.environ.get("OBJECT_DISK_CACHE", "1").strip().lower()
    enabled = raw not in ("0", "false", "off", "")
    return DiskCache(
        cache_dir=os.environ.get("OBJECT_CACHE_DIR") or _default_cache_dir(video_dir),
        max_bytes=int(os.environ.get("OBJECT_CACHE_MAX_GB", "20")) << 30,
        enabled=enabled,
    )
