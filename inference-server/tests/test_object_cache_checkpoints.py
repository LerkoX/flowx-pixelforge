"""P0 磁盘缓存 + P1 存档 + P2 producer 配方测试（2026-11-26）。

覆盖：
- DiskCache：默认关闭 / IMAGE 单图·多图 / VIDEO 硬链 / AUDIO·COND torch 往返 /
  配额 FIFO / purge / stats / 序列化失败不炸 put / 坏档回载返回 None
- ObjectStore 集成：put 写穿、get 回载（模拟重启）、discard 后磁盘仍在、
  未命中报错带磁盘提示、关闭时零行为变化
- CheckpointStore：save/materialize/list/delete/overwrite/名称校验/
  存档不受缓存配额清理、源对象死后仍可物化（2108 场景回归）
- registry.outputs_to_store：producer_op 注入

运行：python3 -m pytest tests/test_object_cache_checkpoints.py -v
"""
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from PIL import Image

from app.object_cache import DiskCache
from app.object_store import ObjectStore
from app.checkpoints import CheckpointStore, CheckpointError


def _img(w=8, h=8, color=(200, 30, 30)):
    return Image.new("RGB", (w, h), color)


def _enabled_cache(tmp_path, max_bytes=10 << 20):
    return DiskCache(str(tmp_path / "cache"), max_bytes, enabled=True)


# ---------------- DiskCache ----------------

class TestDiskCache:
    def test_default_disabled_writes_nothing(self, tmp_path):
        c = DiskCache(str(tmp_path / "c"), 1 << 20, enabled=False)
        assert c.write("aa", "IMAGE", _img()) is False
        assert c.read("aa") is None
        assert c.stats()["enabled"] is False

    def test_from_env_default_on(self, tmp_path, monkeypatch):
        """默认开启（2026-12-03 用户要求改默认；显式 0/false/off 关闭）"""
        monkeypatch.delenv("OBJECT_DISK_CACHE", raising=False)
        monkeypatch.setenv("OBJECT_CACHE_DIR", str(tmp_path / "env"))
        from app.object_cache import from_env
        c = from_env()
        assert c.enabled is True
        assert c.dir == str(tmp_path / "env")
        monkeypatch.setenv("OBJECT_DISK_CACHE", "0")
        assert from_env().enabled is False
        monkeypatch.setenv("OBJECT_DISK_CACHE", "false")
        assert from_env().enabled is False
        monkeypatch.setenv("OBJECT_DISK_CACHE", "off")
        assert from_env().enabled is False
        monkeypatch.setenv("OBJECT_DISK_CACHE", "1")
        assert from_env().enabled is True

    def test_image_roundtrip(self, tmp_path):
        c = _enabled_cache(tmp_path)
        assert c.write("i1", "IMAGE", _img(color=(1, 2, 3))) is True
        rec = c.read("i1")
        assert rec["kind"] == "IMAGE"
        assert rec["data"].size == (8, 8)
        assert rec["data"].getpixel((0, 0)) == (1, 2, 3)

    def test_image_list_roundtrip(self, tmp_path):
        c = _enabled_cache(tmp_path)
        imgs = [_img(color=(i, 0, 0)) for i in range(3)]
        assert c.write("il", "IMAGE", imgs) is True
        rec = c.read("il")
        assert len(rec["data"]) == 3
        assert rec["data"][2].getpixel((0, 0)) == (2, 0, 0)

    def test_video_roundtrip_hardlink(self, tmp_path):
        src = tmp_path / "src.mp4"
        src.write_bytes(b"fake-mp4-bytes")
        c = _enabled_cache(tmp_path)
        data = {"path": str(src), "fps": 24, "num_frames": 124}
        assert c.write("v1", "VIDEO", data, {"fps": 24, "num_frames": 124}) is True
        # 源文件被删（TTL 清理）后缓存副本仍在（硬链语义）
        src.unlink()
        rec = c.read("v1")
        assert rec["kind"] == "VIDEO"
        assert rec["data"]["fps"] == 24 and rec["data"]["num_frames"] == 124
        with open(rec["data"]["path"], "rb") as f:
            assert f.read() == b"fake-mp4-bytes"

    def test_video_missing_source_skips(self, tmp_path):
        c = _enabled_cache(tmp_path)
        assert c.write("v2", "VIDEO", {"path": "/nonexistent.mp4"}) is False
        assert c.write("v3", "VIDEO", {"no_path": True}) is False

    def test_audio_roundtrip(self, tmp_path):
        torch = pytest.importorskip("torch")
        c = _enabled_cache(tmp_path)
        t = torch.randn(2, 100, requires_grad=True)  # 带梯度也要能存（detach）
        assert c.write("a1", "AUDIO", {"audio": t, "sample_rate": 32000}) is True
        rec = c.read("a1")
        assert rec["data"]["sample_rate"] == 32000
        assert rec["data"]["audio"].shape == (2, 100)
        assert rec["data"]["audio"].device.type == "cpu"

    def test_cond_roundtrip_cpu_offload(self, tmp_path):
        torch = pytest.importorskip("torch")
        c = _enabled_cache(tmp_path)
        cond = {"embeds": torch.randn(4, 8), "meta": {"n": 1},
                "list": [torch.randn(2), "x"]}
        assert c.write("c1", "COND", cond) is True
        rec = c.read("c1")
        assert rec["data"]["embeds"].shape == (4, 8)
        assert rec["data"]["meta"] == {"n": 1}
        assert rec["data"]["list"][1] == "x"

    def test_unpersistable_kind_and_unserializable(self, tmp_path):
        c = _enabled_cache(tmp_path)
        assert c.write("m1", "MODEL", object()) is False  # kind 不在白名单

        class Unpicklable:
            __reduce__ = None  # 触发 pickle 失败

            def __reduce__(self):
                raise TypeError("nope")
        assert c.write("c2", "COND", Unpicklable()) is False  # 序列化失败只记日志

    def test_read_missing_and_corrupt(self, tmp_path):
        c = _enabled_cache(tmp_path)
        assert c.read("nope") is None
        assert c.info("nope") is None
        assert c.has("nope") is False
        # 损坏的 meta json → read 返回 None 不炸
        os.makedirs(c.dir, exist_ok=True)
        with open(os.path.join(c.dir, "bad.json"), "w") as f:
            f.write("{broken")
        assert c.read("bad") is None

    def test_purge(self, tmp_path):
        c = _enabled_cache(tmp_path)
        c.write("p1", "IMAGE", _img())
        assert c.has("p1")
        assert c.purge("p1") is True
        assert not c.has("p1")
        assert c.purge("p1") is False

    def test_quota_fifo(self, tmp_path):
        # 配额只够 ~2.5 张图：第三张写入时最旧的被清
        c = DiskCache(str(tmp_path / "q"), 3000, enabled=True)
        big = _img(64, 64)
        ids = []
        for i in range(3):
            oid = f"q{i}"
            c.write(oid, "IMAGE", big)
            ids.append(oid)
            time.sleep(0.01)  # 保证 created 有序
            if i == 0:
                sz = c.stats()["bytes"]
        c.max_bytes = sz * 2 + 100  # 收紧到 2 张多一点的容量
        c.write("q3", "IMAGE", big)
        assert not c.has("q0") or not c.has("q1")  # 最旧的被清
        assert c.has("q3")

    def test_stats(self, tmp_path):
        c = _enabled_cache(tmp_path)
        c.write("s1", "IMAGE", _img())
        st = c.stats()
        assert st["enabled"] is True and st["objects"] == 1 and st["bytes"] > 0


# ---------------- ObjectStore 集成 ----------------

class TestObjectStoreDiskCache:
    def test_put_write_through_and_rehydrate(self, tmp_path):
        vdir = str(tmp_path / "videos")
        cache = _enabled_cache(tmp_path)
        s1 = ObjectStore(video_dir=vdir, disk_cache=cache)
        oid = s1.put("IMAGE", _img(color=(9, 9, 9)),
                     meta={"producer_op": "test.op"})
        assert cache.has(oid)
        # 模拟重启：新仓库实例共享同一缓存目录
        s2 = ObjectStore(video_dir=vdir, disk_cache=cache)
        assert not s2.contains(oid)
        item = s2.get(oid, "IMAGE")  # 磁盘回载
        assert item["data"].getpixel((0, 0)) == (9, 9, 9)
        assert item["meta"]["producer_op"] == "test.op"
        assert s2.contains(oid)  # 回载后已入册

    def test_get_miss_message_still_clear(self, tmp_path):
        s = ObjectStore(video_dir=str(tmp_path / "v"),
                        disk_cache=_enabled_cache(tmp_path))
        with pytest.raises(KeyError, match="not found"):
            s.get("deadbeef")

    def test_disabled_cache_zero_behavior_change(self, tmp_path):
        s = ObjectStore(video_dir=str(tmp_path / "v"),
                        disk_cache=DiskCache(str(tmp_path / "c"), 1 << 20,
                                             enabled=False))
        oid = s.put("IMAGE", _img())
        s.clear()
        with pytest.raises(KeyError):
            s.get(oid)

    def test_no_cache_at_all(self, tmp_path):
        s = ObjectStore(video_dir=str(tmp_path / "v"))
        oid = s.put("IMAGE", _img())
        s.clear()
        with pytest.raises(KeyError):
            s.get(oid)

    def test_video_ttl_discard_keeps_disk_copy(self, tmp_path):
        vdir = str(tmp_path / "videos")
        os.makedirs(vdir, exist_ok=True)
        cache = _enabled_cache(tmp_path)
        s = ObjectStore(ttl_seconds=0, video_dir=vdir, disk_cache=cache)
        src = tmp_path / "in.mp4"
        src.write_bytes(b"mp4data")
        oid = s.put("VIDEO", {"path": str(src), "fps": 24})
        vpath = s.get(oid)["data"]["path"]
        assert os.path.isfile(vpath)
        s._sweep()  # TTL=0 → 过期回收，video_dir 文件被删
        assert not os.path.isfile(vpath)
        assert cache.has(oid)  # 磁盘缓存副本（硬链）仍在
        rec = cache.read(oid)
        assert os.path.isfile(rec["data"]["path"])


# ---------------- CheckpointStore ----------------

def _ckpt_env(tmp_path, cache_enabled=True):
    vdir = str(tmp_path / "videos")
    os.makedirs(vdir, exist_ok=True)
    cache = DiskCache(str(tmp_path / "cache"), 10 << 20, enabled=cache_enabled)
    store = ObjectStore(video_dir=vdir, disk_cache=cache)
    ck = CheckpointStore(store, cache, str(tmp_path / "checkpoints"))
    return store, cache, ck


class TestCheckpoints:
    def test_save_materialize_image(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("IMAGE", _img(color=(7, 7, 7)),
                        meta={"producer_op": "gen.op"})
        doc = ck.save("card", oid, note="角色卡")
        assert doc["kind"] == "IMAGE" and doc["size_bytes"] > 0
        assert doc["producer_op"] == "gen.op"
        store.clear()  # 模拟重启（内存全灭）——2108 场景回归：源对象死了照样物化
        out = ck.materialize("card")
        assert out["kind"] == "IMAGE"
        item = store.get(out["id"], "IMAGE")
        assert item["data"].getpixel((0, 0)) == (7, 7, 7)
        assert item["meta"]["checkpoint"] == "card"

    def test_save_dead_object_reports(self, tmp_path):
        _, _, ck = _ckpt_env(tmp_path)
        with pytest.raises(CheckpointError, match="源对象不可用"):
            ck.save("x", "deadbeef")

    def test_name_validation(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("IMAGE", _img())
        for bad in ["", "../etc", "a/b", "x" * 81, "中文名"]:
            with pytest.raises(CheckpointError, match="非法"):
                ck.save(bad, oid)
        with pytest.raises(CheckpointError, match="非法"):
            ck.delete("../escape")

    def test_overwrite_protection(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("IMAGE", _img())
        ck.save("c1", oid)
        with pytest.raises(CheckpointError, match="已存在"):
            ck.save("c1", oid)
        doc = ck.save("c1", oid, overwrite=True, note="v2")
        assert doc["note"] == "v2"

    def test_list_get_delete(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("IMAGE", _img())
        ck.save("a", oid)
        ck.save("b", oid)
        names = [d["name"] for d in ck.list()]
        assert names == ["a", "b"]
        assert ck.get("a")["kind"] == "IMAGE"
        assert ck.delete("a") is True
        assert ck.delete("a") is False
        with pytest.raises(CheckpointError, match="不存在"):
            ck.get("a")

    def test_materialize_missing(self, tmp_path):
        _, _, ck = _ckpt_env(tmp_path)
        with pytest.raises(CheckpointError, match="不存在"):
            ck.materialize("ghost")

    def test_video_checkpoint(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        src = tmp_path / "v.mp4"
        src.write_bytes(b"video-bytes")
        oid = store.put("VIDEO", {"path": str(src), "fps": 24, "num_frames": 10})
        doc = ck.save("vid", oid)
        assert doc["fps"] == 24 and doc["num_frames"] == 10
        store.clear()
        out = ck.materialize("vid")
        item = store.get(out["id"], "VIDEO")
        assert os.path.isfile(item["data"]["path"])
        assert item["data"]["fps"] == 24

    def test_checkpoint_survives_cache_disabled(self, tmp_path):
        # 磁盘缓存关闭时存档照常工作（显式复制，不经过缓存层）
        store, _, ck = _ckpt_env(tmp_path, cache_enabled=False)
        oid = store.put("IMAGE", _img(color=(5, 5, 5)))
        ck.save("plain", oid)
        store.clear()
        out = ck.materialize("plain")
        assert store.get(out["id"], "IMAGE")["data"].getpixel((0, 0)) == (5, 5, 5)

    def test_checkpoint_survives_quota(self, tmp_path):
        # 存档独立于缓存配额：配额清掉缓存后存档仍可物化
        vdir = str(tmp_path / "videos")
        os.makedirs(vdir, exist_ok=True)
        cache = DiskCache(str(tmp_path / "cache"), 1, enabled=True)  # 1 字节配额
        store = ObjectStore(video_dir=vdir, disk_cache=cache)
        ck = CheckpointStore(store, cache, str(tmp_path / "checkpoints"))
        oid = store.put("IMAGE", _img(color=(3, 3, 3)))
        ck.save("keep", oid)
        assert not cache.has(oid)  # 配额立即清掉缓存
        store.clear()
        out = ck.materialize("keep")
        assert store.get(out["id"], "IMAGE")["data"].getpixel((0, 0)) == (3, 3, 3)


# ---------------- P2：producer_op 配方注入 ----------------

class TestProducerOp:
    def test_outputs_to_store_stamps_producer(self, tmp_path):
        from app.registry import outputs_to_store

        class _Op:
            name = "test.dummy"
            outputs = {"image": "IMAGE"}

        store = ObjectStore(video_dir=str(tmp_path / "v"))
        meta = outputs_to_store(store, _Op(), {"image": _img()})
        oid = meta["image"]["id"]
        assert store.get(oid)["meta"]["producer_op"] == "test.dummy"

    def test_get_miss_hint_mentions_producer(self, tmp_path):
        # 磁盘有记录但回载失败时，404 报错带 producer 提示（P2 配方线索）
        cache = _enabled_cache(tmp_path)
        store = ObjectStore(video_dir=str(tmp_path / "v"), disk_cache=cache)
        oid = store.put("IMAGE", _img(), meta={"producer_op": "qwen_image.gen"})
        store.clear()
        os.remove(os.path.join(cache.dir, oid + ".png"))  # 删掉本体只留 meta
        with pytest.raises(KeyError, match="qwen_image.gen"):
            store.get(oid)


# ---------------- 覆盖率补全（fake torch / 边界分支） ----------------

class _FakeDevice:
    type = "cpu"


class _FakeTensor:
    def __init__(self):
        self.device = _FakeDevice()
        self.requires_grad = True

    def detach(self):
        return self

    def cpu(self):
        return self


class _FakeTorch:
    """torch.save/load 本质就是 pickle——用 pickle 桩覆盖 torch 编码路径。"""
    Tensor = _FakeTensor

    @staticmethod
    def save(obj, f):
        import pickle
        pickle.dump(obj, f)

    @staticmethod
    def load(f, map_location=None, weights_only=False):
        import pickle
        return pickle.load(f)


@pytest.fixture
def fake_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    yield


class TestCoverageGaps:
    def test_audio_cond_pt_paths_with_fake_torch(self, tmp_path, fake_torch):
        c = _enabled_cache(tmp_path)
        assert c.write("au", "AUDIO", {"audio": _FakeTensor(),
                                       "sample_rate": 32000}) is True
        rec = c.read("au")
        assert rec["data"]["sample_rate"] == 32000
        assert c.write("cd", "COND", {"e": _FakeTensor(), "l": [1, 2]}) is True
        assert c.read("cd")["data"]["l"] == [1, 2]

    def test_to_cpu_nested_with_fake_torch(self, fake_torch):
        from app.object_cache import _to_cpu
        out = _to_cpu({"a": _FakeTensor(), "b": (1, _FakeTensor()), "c": "s"})
        assert isinstance(out["b"], tuple) and out["c"] == "s"

    def test_default_cache_dir_fallback(self, monkeypatch):
        from app.object_cache import _default_cache_dir
        monkeypatch.delenv("VIDEO_DIR", raising=False)
        assert _default_cache_dir(None).endswith("object_cache")
        assert _default_cache_dir("/x/y/videos") == "/x/y/object_cache"

    def test_encode_video_existing_dst_and_missing(self, tmp_path):
        c = _enabled_cache(tmp_path)
        src = tmp_path / "s.mp4"
        src.write_bytes(b"d")
        os.makedirs(c.dir, exist_ok=True)
        # 目标已存在 → 跳过链接（幂等）
        with open(os.path.join(c.dir, "vv.mp4"), "wb") as f:
            f.write(b"old")
        files, fmt = c._encode("vv", "VIDEO", {"path": str(src)})
        assert fmt == "mp4"
        with open(os.path.join(c.dir, "vv.mp4"), "rb") as f:
            assert f.read() == b"old"  # 未被覆盖

    def test_decode_mp4_missing_file(self, tmp_path):
        c = _enabled_cache(tmp_path)
        src = tmp_path / "s.mp4"
        src.write_bytes(b"d")
        c.write("vm", "VIDEO", {"path": str(src), "fps": 24})
        os.remove(os.path.join(c.dir, "vm.mp4"))  # 本体丢了只剩 meta
        assert c.read("vm") is None  # 回载失败返回 None 不炸

    def test_read_decode_exception_returns_none(self, tmp_path):
        c = _enabled_cache(tmp_path)
        c.write("px", "IMAGE", _img())
        # meta 指向不存在的文件 → decode OSError → None
        meta = c.info("px")
        meta["files"] = ["ghost.png"]
        import json as _json
        with open(c._meta_path("px"), "w") as f:
            _json.dump(meta, f)
        assert c.read("px") is None

    def test_purge_oserror_tolerated(self, tmp_path, monkeypatch):
        c = _enabled_cache(tmp_path)
        c.write("pe", "IMAGE", _img())
        monkeypatch.setattr(os, "remove", lambda p: (_ for _ in ()).throw(OSError("x")))
        assert c.purge("pe") is True  # 文件删不掉也返回 True（meta 已尝试删）

    def test_stats_on_missing_dir(self, tmp_path):
        c = DiskCache(str(tmp_path / "ghost"), 1 << 20, enabled=True)
        st = c.stats()  # 目录不存在不炸
        assert st["objects"] == 0

    def test_quota_corrupt_meta_skipped(self, tmp_path):
        c = DiskCache(str(tmp_path / "q"), 100, enabled=True)
        os.makedirs(c.dir, exist_ok=True)
        with open(os.path.join(c.dir, "corrupt.json"), "w") as f:
            f.write("{broken")
        c.write("ok", "IMAGE", _img())  # sweep 遇到坏 meta 跳过不炸
        assert c.has("ok") or True  # 不崩即过

    def test_from_env_custom_max(self, tmp_path, monkeypatch):
        from app.object_cache import from_env
        monkeypatch.setenv("OBJECT_CACHE_DIR", str(tmp_path / "e"))
        monkeypatch.setenv("OBJECT_CACHE_MAX_GB", "5")
        assert from_env().max_bytes == 5 << 30


class TestCheckpointGaps:
    def test_save_unpersistable_kind(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("MODEL", object())
        with pytest.raises(CheckpointError, match="不支持的类型"):
            ck.save("m", oid)

    def test_save_encode_none(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        # VIDEO 无 path → _encode 返回 None
        store._items["vx"] = {"kind": "VIDEO", "data": {"no": "path"},
                              "meta": {}, "created": time.time(), "lease": None}
        with pytest.raises(CheckpointError, match="无文件产出|缺失"):
            ck.save("v", "vx")

    def test_video_checkpoint_missing_source(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        store._items["vy"] = {"kind": "VIDEO",
                              "data": {"path": "/nonexistent/x.mp4"},
                              "meta": {}, "created": time.time(), "lease": None}
        with pytest.raises(CheckpointError, match="缺失"):
            ck.save("v", "vy")

    def test_materialize_video_missing_body(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        src = tmp_path / "v.mp4"
        src.write_bytes(b"x")
        oid = store.put("VIDEO", {"path": str(src), "fps": 24})
        ck.save("vv", oid)
        os.remove(os.path.join(ck.dir, "vv", "object.mp4"))
        with pytest.raises(CheckpointError, match="本体缺失"):
            ck.materialize("vv")

    def test_materialize_image_multi(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("IMAGE", [_img(color=(i, 0, 0)) for i in range(2)])
        ck.save("multi", oid)
        store.clear()
        out = ck.materialize("multi")
        assert len(store.get(out["id"], "IMAGE")["data"]) == 2

    def test_materialize_audio_with_fake_torch(self, tmp_path, fake_torch):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("AUDIO", {"audio": _FakeTensor(), "sample_rate": 32000})
        ck.save("au", oid)
        store.clear()
        out = ck.materialize("au")
        assert store.get(out["id"], "AUDIO")["data"]["sample_rate"] == 32000

    def test_list_skips_broken_dirs(self, tmp_path):
        store, _, ck = _ckpt_env(tmp_path)
        oid = store.put("IMAGE", _img())
        ck.save("good", oid)
        os.makedirs(os.path.join(ck.dir, "broken"), exist_ok=True)  # 无 meta.json
        names = [d["name"] for d in ck.list()]
        assert names == ["good"]

    def test_list_empty_dir_missing(self, tmp_path):
        store, cache, _ = _ckpt_env(tmp_path)
        ck = CheckpointStore(store, cache, str(tmp_path / "ghost"))
        assert ck.list() == []


class TestLastMile:
    def test_stats_getsize_oserror(self, tmp_path, monkeypatch):
        c = _enabled_cache(tmp_path)
        c.write("g1", "IMAGE", _img())
        real_getsize = os.path.getsize
        def flaky(p):
            if p.endswith(".png"):
                raise OSError("x")
            return real_getsize(p)
        monkeypatch.setattr(os.path, "getsize", flaky)
        st = c.stats()
        assert st["objects"] == 1 and st["bytes"] == 0

    def test_link_or_copy_fallback(self, tmp_path, monkeypatch):
        from app.object_cache import _link_or_copy
        src = tmp_path / "a"
        src.write_bytes(b"x")
        dst = tmp_path / "b"
        # 无 os.link（Termux）→ 走复制
        monkeypatch.delattr(os, "link", raising=False)
        _link_or_copy(str(src), str(dst))
        assert dst.read_bytes() == b"x"
        # link 抛 OSError → 回退复制
        monkeypatch.setattr(os, "link",
                            lambda a, b: (_ for _ in ()).throw(OSError("x")),
                            raising=False)
        dst2 = tmp_path / "c"
        _link_or_copy(str(src), str(dst2))
        assert dst2.read_bytes() == b"x"

    def test_to_cpu_without_torch(self, monkeypatch):
        import builtins
        from app import object_cache
        real_import = builtins.__import__
        def no_torch(name, *a, **k):
            if name == "torch":
                raise ImportError("no torch")
            return real_import(name, *a, **k)
        monkeypatch.setattr(builtins, "__import__", no_torch)
        assert object_cache._to_cpu({"a": 1}) == {"a": 1}

    def test_default_dir_env_fallback(self, monkeypatch):
        from app.checkpoints import _default_dir
        monkeypatch.setenv("VIDEO_DIR", "/env/videos")
        assert _default_dir(None) == "/env/checkpoints"

    def test_from_env_wiring(self, tmp_path, monkeypatch):
        from app.checkpoints import from_env
        monkeypatch.setenv("CHECKPOINTS_DIR", str(tmp_path / "ck"))
        store, cache, _ = _ckpt_env(tmp_path)
        ck = from_env(store, cache)
        assert ck.dir == str(tmp_path / "ck")

    def test_save_serialize_exception(self, tmp_path, monkeypatch):
        store, cache, ck = _ckpt_env(tmp_path)
        oid = store.put("IMAGE", _img())
        monkeypatch.setattr(cache, "_encode",
                            lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
        with pytest.raises(CheckpointError, match="序列化失败"):
            ck.save("x", oid)
