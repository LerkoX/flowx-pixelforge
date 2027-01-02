"""外部引擎登记簿测试（纯 stdlib，无 torch/fastapi）。

覆盖：
1. register/upsert 校验（name/url/pid/vram）与 items/total_vram_mb；
2. snapshot(probe=True) 实时探测 health_url（stub HTTP）；
3. release(name)：POST release_url → 成功后 vram_mb 归零并记 freed_at；
4. release_all 只释放 auto_release=True 的条目；
5. ObjectStore._adopt_video_file + _delete_source 拷贝后删源（tela 临时产物）；
6. 进程重启风格：unregister/clear。
运行：python3 tests/test_ext_engines.py
"""
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import ext_engines
from app.object_store import ObjectStore

FAILED = []


def check(label, cond):
    print(("✓" if cond else "✗"), label)
    if not cond:
        FAILED.append(label)


class Handler(BaseHTTPRequestHandler):
    calls = []
    health_calls = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            Handler.health_calls += 1
            body = {"ok": True, "ready": True, "version": "0.5.21",
                    "gpu": "RTX 3080 Ti", "vram_free_mb": 4000,
                    "vram_total_mb": 12288}
            self._json(200, body)
        elif self.path == "/broken":
            self._json(503, {"ok": False})
        else:
            self._json(404, {"error": "nope"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        Handler.calls.append((self.path, raw.decode(errors="replace")))
        if self.path == "/free":
            self._json(200, {"ok": True, "vram_free_mb": 11000,
                             "vram_total_mb": 12288})
        else:
            self._json(404, {"error": "nope"})

    def _json(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main():
    ext_engines.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    # 1. register / 校验
    e = ext_engines.register(
        "tela@8765", kind="sidecar", pid=12345, port=8765, vram_mb=8192,
        health_url=f"{base}/health", release_url=f"{base}/free",
        auto_release=True, meta={"checkpoint": "x.safetensors"})
    check("register 返回条目", e["name"] == "tela@8765" and e["vram_mb"] == 8192)
    check("auto_release 有 release_url 才为 True", e["auto_release"] is True)
    check("max_vram_mb 记录峰值", e["max_vram_mb"] == 8192)
    check("total_vram_mb", ext_engines.total_vram_mb() == 8192)
    for bad_kw, label in [
        (dict(name="bad name"), "非法 name 拒绝"),
        (dict(name="x", health_url="ftp://x"), "非 http url 拒绝"),
    ]:
        try:
            ext_engines.register(**bad_kw)
            check(label, False)
        except ValueError:
            check(label, True)

    # upsert 保留未提供的字段；vram_mb=0 清掉 freed 状态？
    e2 = ext_engines.register("tela@8765", pid=12345)
    check("upsert 保留 health_url/release_url",
          e2["health_url"] == f"{base}/health" and e2["release_url"] == f"{base}/free")
    check("upsert 保留 vram_mb", e2["vram_mb"] == 8192)

    # 第二个引擎：不可自动释放
    ext_engines.register("other", pid=222, vram_mb=100,
                         health_url=f"{base}/broken", release_url="",
                         auto_release=False)
    check("total_vram_mb 两条合计", ext_engines.total_vram_mb() == 8292)
    check("auto_release_names 只含可释放", ext_engines.auto_release_names() == ["tela@8765"])

    # 2. snapshot 探活
    snap = ext_engines.snapshot(probe=True)
    by = {x["name"]: x for x in snap}
    check("snapshot alive/ready/live 字段",
          by["tela@8765"]["alive"] is True
          and by["tela@8765"]["live"]["version"] == "0.5.21"
          and by["tela@8765"]["live"]["vram_free_mb"] == 4000)
    check("snapshot 不可用健康端点 alive=False", by["other"]["alive"] is False)
    snap_np = ext_engines.snapshot(probe=False)
    check("snapshot(probe=False) 不探活", "alive" not in snap_np[0])
    # max_age 探活缓存：2s 内复用结果，不重复打 health 端点
    Handler.health_calls = 0
    ext_engines.snapshot(probe=True)
    n1 = Handler.health_calls
    ext_engines.snapshot(probe=True, max_age=5.0)
    ext_engines.snapshot(probe=True, max_age=5.0)
    check("snapshot max_age 复用探活缓存",
          n1 >= 1 and Handler.health_calls == n1)
    ext_engines.snapshot(probe=True)
    check("snapshot max_age=0 强制重探", Handler.health_calls == n1 + 1)

    # 3. release(name)
    r = ext_engines.release("tela@8765")
    check("release 成功", r["ok"] is True and Handler.calls[-1][0] == "/free")
    check("release 后 vram_mb 归零",
          ext_engines.get("tela@8765")["vram_mb"] == 0
          and ext_engines.total_vram_mb() == 100)
    check("已释放引擎不再列入 auto_release_names",
          ext_engines.auto_release_names() == [])
    check("release 记录 freed_at", "freed_at" in ext_engines.get("tela@8765"))
    check("重新登记抬升 vram 清 freed_at",
          "freed_at" not in ext_engines.register("tela@8765", vram_mb=5000))
    check("vram 抬升 total", ext_engines.total_vram_mb() == 5100)

    # 4. release_all 只动 auto_release
    Handler.calls.clear()
    res = ext_engines.release_all()
    check("release_all 只释放 auto_release 条目",
          len(res) == 1 and res[0]["name"] == "tela@8765" and res[0]["ok"])
    check("不可自动释放条目未被 POST",
          all(p != "/free-other" for p, _ in Handler.calls))

    # 5. unregister / clear
    check("unregister 单个", ext_engines.unregister("tela@8765") == ["tela@8765"])
    check("unregister 不存在返回空", ext_engines.unregister("nope") == [])
    ext_engines.clear()
    check("clear 全清", ext_engines.items() == [])

    # 5b. total_vram_mb(live_only=True) 过滤已死 pid 的陈旧条目
    ext_engines.register("dead@1", pid=99999999, vram_mb=700)
    ext_engines.register("alive@1", pid=os.getpid(), vram_mb=300)
    check("total_vram_mb 默认含陈旧条目", ext_engines.total_vram_mb() == 1000)
    check("live_only 过滤死 pid", ext_engines.total_vram_mb(live_only=True) == 300)
    ext_engines.clear()

    # 6. ObjectStore _adopt_video_file + _delete_source
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src.mp4")
        with open(src, "wb") as f:
            f.write(b"MP4DATA")
        out_dir = os.path.join(d, "objects")
        os.makedirs(out_dir, exist_ok=True)
        store = ObjectStore(ttl_seconds=3600, video_dir=out_dir)
        oid = store.put("VIDEO", {"path": src, "fps": 12, "num_frames": 6,
                                  "_delete_source": True})
        meta = store.get(oid, "VIDEO")["data"]
        check("adopt 拷贝到对象目录", os.path.isfile(meta["path"])
              and open(meta["path"], "rb").read() == b"MP4DATA")
        check("adopt 返回干净元数据字段",
              set(meta) == {"path", "fps", "num_frames"} and meta["fps"] == 12)
        check("_delete_source 拷贝后删源", not os.path.exists(src))

        # 不带标志时不删源
        src2 = os.path.join(d, "src2.mp4")
        with open(src2, "wb") as f:
            f.write(b"MP42")
        store.put("VIDEO", {"path": src2, "fps": 24, "num_frames": 2})
        check("默认保留源文件", os.path.exists(src2))

    srv.shutdown()
    print()
    if FAILED:
        print("FAILED:", FAILED)
        sys.exit(1)
    print("ALL EXT_ENGINES TESTS PASSED")


if __name__ == "__main__":
    main()
