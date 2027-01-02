"""sidecar 启动闸门 reserve() 测试（纯 stdlib，无 torch/fastapi）。

覆盖：
1. 预算充足 → ok + 登记预占；register 后预占自动清除
2. 不足 → 按 LRU（updated_at 升序）释放空闲 sidecar
3. 排除自身 / exclude 名单永不动
4. 忙碌（有 jobs_in_progress）跳过，不掐正在渲染的任务
5. 释放失败 → 继续尝试下一个候选，最终不足则 ok=False + shortfall
6. sidecar 释放完仍不足 → 回调 evict_torch 淘汰 torch 模型
7. evict_torch 抛异常 → 不抛，返回不足
8. 预占 TTL 过期回收；cancel_reservation 回滚
9. 两个 reserve 并发 → 串行（第二个看到第一个的预占）
运行：python3 tests/test_ext_engines_reserve.py
"""
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import ext_engines  # noqa: E402

PASS, FAIL = [], []


def check(label, cond, extra=""):
    (PASS if cond else FAIL).append(label if cond else f"{label} {extra}")


class Handler(BaseHTTPRequestHandler):
    """stub sidecar：/health 报 jobs_in_progress，/free 释放。"""
    busy = 0
    free_calls = []
    free_ok = True

    def log_message(self, *a):
        pass

    def _json(self, code, body):
        raw = __import__("json").dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._json(200, {"ok": True, "ready": True,
                         "jobs_in_progress": Handler.busy,
                         "vram_free_mb": 4000, "vram_total_mb": 12000})

    def do_POST(self):
        if self.path.rstrip("/").endswith("/free"):
            Handler.free_calls.append(self.path)
            self._json(200 if Handler.free_ok else 500,
                       {"ok": Handler.free_ok})
        else:
            self._json(404, {"ok": False})


def serve():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def mk_probe(base_mb, names=(), extra=None):
    """模拟真实物理余量：sidecar **释放后**（账本 vram_mb 归零）余量才变大。

    base_mb = 所有 sidecar 都在占着时的物理余量；每释放一个引擎，它原先声明的
    显存回到余量里。extra() 可叠加 torch 淘汰等额外增量。
    """
    init = {}

    def probe():
        freed = 0
        for n in names:
            e = ext_engines.get(n)
            cur = int(e.get("vram_mb") or 0) if e else 0
            if n not in init:
                init[n] = cur
            freed += max(0, init[n] - cur)
        return (base_mb + freed + (extra() if extra else 0)) * 1024 ** 2

    return probe


def setup_engine(name, port, vram_mb, *, age=0.0, auto=True):
    return ext_engines.register(
        name, pid=os.getpid(), port=port, vram_mb=vram_mb,
        health_url=f"http://127.0.0.1:{port}/health",
        release_url=f"http://127.0.0.1:{port}/free",
        auto_release=auto)


def main():
    srv, port = serve()
    MB = 1024 ** 2
    try:
        # ---- 1. 预算充足 ----
        ext_engines.clear()
        Handler.busy, Handler.free_ok, Handler.free_calls = 0, True, []
        r = ext_engines.reserve("tela@1", 4000, probe_free=mk_probe(8000))
        check("1 充足 → ok", r["ok"] and r["shortfall_mb"] == 0, r)
        check("1 预占登记", ext_engines.reserved_mb() == 4000,
              ext_engines.reservations())
        ext_engines.register("tela@1", vram_mb=4000)
        check("1 register 清预占", ext_engines.reserved_mb() == 0)

        # ---- 2. 不足 → LRU 释放 ----
        ext_engines.clear()
        Handler.free_calls = []
        setup_engine("old@1", port, 3000)
        time.sleep(0.02)
        setup_engine("new@1", port, 3000)
        r = ext_engines.reserve("magi2@1", 6000,
                                probe_free=mk_probe(4000, ("old@1", "new@1")))
        check("2 LRU 先放最久未用", r["ok"] and [x["name"] for x in r["released"]] == ["old@1"], r)
        check("2 只放一个就够", len(Handler.free_calls) == 1, Handler.free_calls)

        # ---- 3. 排除自身与 exclude ----
        ext_engines.clear()
        Handler.free_calls = []
        setup_engine("keep@1", port, 6000)
        r = ext_engines.reserve("keep@1", 8000, probe_free=mk_probe(4000, ("keep@1",)))
        check("3 不释放自身", not r["ok"] and Handler.free_calls == [], r)
        r = ext_engines.reserve("other@1", 8000, probe_free=mk_probe(4000, ("keep@1",)),
                                exclude=("keep@1",))
        check("3 exclude 不动", not r["ok"] and Handler.free_calls == [], r)

        # ---- 4. 忙碌跳过 ----
        ext_engines.clear()
        Handler.free_calls, Handler.busy = [], 2
        setup_engine("busy@1", port, 6000)
        r = ext_engines.reserve("new@1", 8000, probe_free=mk_probe(4000, ("busy@1",)))
        check("4 忙碌引擎跳过", (not r["ok"]) and r["skipped_busy"] == ["busy@1"]
              and Handler.free_calls == [], r)
        Handler.busy = 0

        # ---- 5. 释放失败 → 继续 / 最终不足 ----
        ext_engines.clear()
        Handler.free_calls, Handler.free_ok = [], False
        setup_engine("bad@1", port, 6000)
        r = ext_engines.reserve("new@1", 8000, probe_free=mk_probe(4000, ("bad@1",)))
        check("5 释放失败 → 不足", (not r["ok"]) and r["shortfall_mb"] > 0
              and r["failed"], r)
        Handler.free_ok = True

        # ---- 6. sidecar 放完仍不足 → 淘汰 torch ----
        ext_engines.clear()
        Handler.free_calls = []
        setup_engine("s@1", port, 2000)
        evicted = []

        def fake_evict(need_bytes):
            evicted.append(need_bytes)
            return [{"key": "sd:foo", "bytes": 3000 * MB}]

        # 淘汰 torch 后物理余量 +3000MB（真实场景 empty_cache 会还给驱动）
        r = ext_engines.reserve("new@1", 6000,
                                probe_free=mk_probe(3000, ("s@1",),
                                                    extra=lambda: 3000 if evicted else 0),
                                evict_torch=fake_evict)
        check("6 回调淘汰 torch", r["ok"] and r["evicted"] and evicted, r)

        # ---- 7. evict_torch 抛异常不炸 ----
        ext_engines.clear()

        def boom(need_bytes):
            raise RuntimeError("evict failed")

        r = ext_engines.reserve("new@1", 9000, probe_free=mk_probe(1000),
                                evict_torch=boom)
        check("7 evict 异常 → 不足不抛", (not r["ok"]) and r["shortfall_mb"] > 0, r)

        # ---- 8. 预占 TTL / cancel ----
        ext_engines.clear()
        ext_engines.reserve("a@1", 1000, probe_free=mk_probe(8000), ttl=0.05)
        check("8 预占存在", ext_engines.reserved_mb() == 1000)
        time.sleep(0.12)
        check("8 TTL 过期回收", ext_engines.reserved_mb() == 0, ext_engines.reservations())
        ext_engines.reserve("b@1", 1000, probe_free=mk_probe(8000))
        check("8 cancel 回滚", ext_engines.cancel_reservation("b@1")
              and ext_engines.reserved_mb() == 0)

        # ---- 9. 并发 reserve 串行（后者看到前者预占）----
        ext_engines.clear()
        results = []

        def worker(n):
            results.append(ext_engines.reserve(f"c{n}@1", 5000,
                                               probe_free=mk_probe(8000)))

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        oks = [r["ok"] for r in results]
        check("9 并发只有一个成功（另一个看到预占）",
              sorted(oks) == [False, True], results)

        # ---- 10. 同名已有预占也计入可用量（不能靠排除自己超卖）----
        ext_engines.clear()
        r1 = ext_engines.reserve("same@1", 5000, probe_free=mk_probe(8000))
        r2 = ext_engines.reserve("same@1", 5000, probe_free=mk_probe(8000))
        check("10 同名重复 reserve 看到自己的预占", r1["ok"] and not r2["ok"], (r1, r2))

        # ---- 11. auto_release_candidates：只取有占用/非忙/存活的引擎 ----
        ext_engines.clear()
        Handler.busy = 0
        setup_engine("idle@1", port, 6000)
        setup_engine("freed@1", port, 0)
        check("11 候选只含有占用的 auto 引擎",
              ext_engines.auto_release_candidates() == ["idle@1"],
              ext_engines.auto_release_candidates())
        Handler.busy = 2
        check("11 忙碌引擎不进候选", ext_engines.auto_release_candidates() == [])
        Handler.busy = 0
    finally:
        srv.shutdown()

    print("PASS %d / FAIL %d" % (len(PASS), len(FAIL)))
    for f in FAIL:
        print("  ✗", f)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
