"""显式存档（P1）：把对象钉到命名存档，跨重启/跨执行可回滚、可分叉。

与 object_cache（自动兜底，默认开启，OBJECT_DISK_CACHE=0 可关）的区别：
- 存档是**显式动作**（checkpoint-save 节点 / POST /checkpoints），始终可用，
  不依赖磁盘缓存开关；
- 存档**不受缓存配额清理**（独立目录），只有显式 DELETE 才消失；
- 存档按名引用（全局作用域），materialize 产出**新的活对象 id**——
  下游节点零感知，天然免疫「对象仓库重启即空」。

目录布局::

    <checkpoints_dir>/<name>/
        object.<ext>    # 本体（png/mp4/pt；多图为 object.0000.png 系列）
        meta.json       # {name, kind, format, files, size_bytes, note,
                        #  source_oid, producer_op, created}

名称安全：``^[A-Za-z0-9_.-]{1,80}$``（防路径穿越）。
"""
import json
import os
import re
import shutil
import threading
import time

from .object_cache import _link_or_copy, _PERSIST_KINDS

_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,80}$")


def _default_dir(video_dir: str | None) -> str:
    base = video_dir or os.environ.get("VIDEO_DIR") or "/var/lib/flowx-inference/videos"
    return os.path.join(os.path.dirname(base.rstrip("/")), "checkpoints")


class CheckpointError(Exception):
    """存档业务错误（名称非法/不存在/冲突/对象缺失），message 面向用户。"""


class CheckpointStore:
    def __init__(self, store, cache, ckpt_dir: str):
        """
        store: ObjectStore（save 时取活对象——会先经其磁盘缓存回载）
        cache: DiskCache（复用它的 _encode/_decode 序列化口径）
        """
        self._store = store
        self._cache = cache
        self.dir = ckpt_dir
        self._lock = threading.Lock()

    # ---------- 写 ----------

    def save(self, name: str, oid: str, note: str = "",
             overwrite: bool = False) -> dict:
        """把对象 oid 钉为存档 name。返回存档元数据。"""
        self._check_name(name)
        try:
            item = self._store.get(oid)
        except (KeyError, TypeError) as e:
            raise CheckpointError(f"存档源对象不可用: {e}")
        kind, data, meta = item["kind"], item["data"], item.get("meta") or {}
        if kind not in _PERSIST_KINDS:
            raise CheckpointError(
                f"存档不支持的类型 {kind}（仅 {sorted(_PERSIST_KINDS)}）；"
                f"MODEL 类组件请用 ResetFromNode 重置 loader 节点重建")

        dest = os.path.join(self.dir, name)
        with self._lock:
            if os.path.isdir(dest):
                if not overwrite:
                    raise CheckpointError(
                        f"存档 '{name}' 已存在（overwrite=1 才覆盖）")
                shutil.rmtree(dest)
            os.makedirs(dest, exist_ok=True)
            fps = num_frames = 0
            if kind == "VIDEO" and isinstance(data, dict):
                # VIDEO 直接从源路径硬链（不经缓存目录——缓存开关关闭时同样工作）
                src_path = data.get("path")
                if not src_path or not os.path.isfile(src_path):
                    raise CheckpointError(f"存档源视频文件缺失: {src_path}")
                files, fmt = [("object.mp4", None)], "mp4"
                fps = int(data.get("fps") or 24)
                num_frames = int(data.get("num_frames") or 0)
                link_from = {"object.mp4": src_path}
            else:
                try:
                    payload = self._cache._encode(oid, kind, data)
                except Exception as e:  # noqa: BLE001
                    raise CheckpointError(f"存档序列化失败（kind={kind}）: {e}")
                if payload is None:
                    raise CheckpointError(f"存档序列化失败（kind={kind}）: 无文件产出")
                files, fmt = payload
                link_from = {}
            names, total = [], 0
            for fname, raw in files:
                out_name = fname.replace(oid, "object", 1)
                dst = os.path.join(dest, out_name)
                if raw is None:
                    src_f = link_from.get(fname) or os.path.join(self._cache.dir, fname)
                    _link_or_copy(src_f, dst)
                else:
                    with open(dst, "wb") as f:
                        f.write(raw)
                names.append(out_name)
                total += os.path.getsize(dst)
            doc = {"name": name, "kind": kind, "format": fmt, "files": names,
                   "size_bytes": total, "note": note, "source_oid": oid,
                   "fps": fps, "num_frames": num_frames,
                   "producer_op": meta.get("producer_op", ""),
                   "meta": meta, "created": time.time()}
            tmp = os.path.join(dest, "meta.json.tmp")
            with open(tmp, "w") as f:
                json.dump(doc, f, ensure_ascii=False)
            os.replace(tmp, os.path.join(dest, "meta.json"))
        print(f"[checkpoint] 存档 '{name}' <- {kind} {oid[:8]}"
              f"（{total >> 20}MB）", flush=True)
        return doc

    # ---------- 读 ----------

    def materialize(self, name: str) -> dict:
        """从存档创建新的活对象，返回 {"id", "kind", "size_bytes"}。"""
        doc = self._meta(name)
        data = self._decode(name, doc)
        new_oid = self._store.put(doc["kind"], data,
                                  meta={"checkpoint": name,
                                        "producer_op": doc.get("producer_op", "")})
        print(f"[checkpoint] 物化 '{name}' -> {doc['kind']} {new_oid[:8]}",
              flush=True)
        return {"id": new_oid, "kind": doc["kind"],
                "size_bytes": doc["size_bytes"]}

    def get(self, name: str) -> dict:
        return self._meta(name)

    def list(self) -> list:
        out = []
        try:
            names = sorted(os.listdir(self.dir))
        except OSError:
            return out
        for n in names:
            try:
                out.append(self._meta(n))
            except CheckpointError:
                continue
        return out

    def delete(self, name: str) -> bool:
        self._check_name(name)
        dest = os.path.join(self.dir, name)
        with self._lock:
            if not os.path.isdir(dest):
                return False
            shutil.rmtree(dest)
        print(f"[checkpoint] 删除 '{name}'", flush=True)
        return True

    # ---------- 内部 ----------

    @staticmethod
    def _check_name(name: str):
        if not name or not _NAME_RE.match(name):
            raise CheckpointError(
                f"存档名非法: {name!r}（只允许字母/数字/_.-，1~80 字符）")

    def _meta(self, name: str) -> dict:
        self._check_name(name)
        try:
            with open(os.path.join(self.dir, name, "meta.json")) as f:
                return json.load(f)
        except OSError:
            raise CheckpointError(f"存档 '{name}' 不存在")

    def _decode(self, name: str, doc: dict):
        from PIL import Image
        import io
        dest = os.path.join(self.dir, name)
        fmt, files = doc["format"], doc["files"]
        if fmt == "png":
            with open(os.path.join(dest, files[0]), "rb") as f:
                return Image.open(io.BytesIO(f.read())).convert("RGB")
        if fmt == "png-multi":
            out = []
            for fname in files:
                with open(os.path.join(dest, fname), "rb") as f:
                    out.append(Image.open(io.BytesIO(f.read())).convert("RGB"))
            return out
        if fmt == "mp4":
            # ObjectStore.put 的 VIDEO 分支会把文件拷进 video_dir，传路径契约
            path = os.path.join(dest, files[0])
            if not os.path.isfile(path):
                raise CheckpointError(f"存档 '{name}' 本体缺失: {files[0]}")
            m = doc.get("meta") or {}
            return {"path": path, "fps": int(m.get("fps") or doc.get("fps") or 24),
                    "num_frames": int(m.get("num_frames") or 0)}
        # pt（AUDIO/COND/LATENT/MASK）
        import torch
        with open(os.path.join(dest, files[0]), "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=False)


def from_env(store, cache, video_dir: str | None = None) -> "CheckpointStore":
    return CheckpointStore(
        store, cache,
        os.environ.get("CHECKPOINTS_DIR") or _default_dir(video_dir))
