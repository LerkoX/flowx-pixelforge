"""外部引擎资源登记簿（sidecar 等非 torch 引擎的统一账本）。

背景（2026-12-31 tela 治理）：
tela / 未来的 magi2 等外部进程（sidecar）占用显存与内存，但 ModelManager
只统计 torch 自己的 `_pipes`（resident_weights / vram_budget / 租约 / 淘汰）。
本模块把外部引擎登记进服务端统一视图：

- `/health` 透出 `external_engines`（含实时探活结果）与 `external_vram_mb`；
- `ModelManager` 腾显存前自动调用注册了 `auto_release` 的引擎 `release_url`
  （例如 tela 的 `POST /free`），不再依赖流水线里人肉插 `tela-free`；
- `/engines` API 支持查询 / 注册 / 注销 / 显式释放；监控页与 sys_probe
  可展示外部引擎 RSS / 显存。

**sidecar 启动闸门（2027-01）**：`_evict_if_needed` 只挂在 torch 模型加载路径上，
`xxx.load` 这类插件算子自己 spawn sidecar 时**完全不经过 ModelManager** ⇒ 两个 sidecar
（tela / magi2）同卡时互相挤占、必 OOM。`reserve()` 补上这一环：

    可用 = 物理余量 − Σ其它引擎声明 − Σ其它预占 − 保留量
    不足 → 先按 LRU 释放空闲 sidecar → 再淘汰无租约 torch 模型 → 仍不足则拒绝

纯 stdlib 可导入（测试不依赖 torch / fastapi）；线程安全。
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

_LOCK = threading.Lock()
_ENGINES = {}
# reserve 全程持这把锁（release 可能耗时数十秒，但必须串行：否则两个 load 同时
# 进来会各自算出"够"然后一起 spawn，双双 OOM）。RLock 允许同线程重入
# （reserve → release → register 都在同一线程）。
_RESERVE_LOCK = threading.RLock()
_RESERVATIONS = {}          # name -> {"need_mb", "at", "expires"}
_PROBE_CACHE = {}           # (name, updated_at, health_url) -> (ts, probed_dict)
RESERVE_TTL = float(os.environ.get("EXT_ENGINE_RESERVE_TTL", "300"))
RESERVE_MARGIN_MB = int(os.environ.get("EXT_ENGINE_RESERVE_MARGIN_MB", "512"))
# 探活里代表"有任务在跑"的字段（tela / magi2 的 /health 都有）
_BUSY_KEYS = ("jobs_in_progress", "jobs_running", "busy")

_NAME_RE = re.compile(r"^[A-Za-z0-9_.@:-]{1,80}$")
PROBE_TIMEOUT = float(os.environ.get("EXT_ENGINE_PROBE_TIMEOUT", "0.5"))
RELEASE_TIMEOUT = float(os.environ.get("EXT_ENGINE_RELEASE_TIMEOUT", "150"))
STALE_SECONDS = float(os.environ.get("EXT_ENGINE_STALE_SECONDS", "7200"))


def _bad(msg):
    raise ValueError(msg)


def _check_url(field, value):
    value = str(value or "").strip()
    if value and not value.startswith(("http://", "https://")):
        _bad(f"{field} must be an http(s) URL, got {value!r}")
    return value


def register(name, *, kind="sidecar", pid=None, port=None, vram_mb=None,
             health_url=None, release_url=None, auto_release=None, meta=None):
    """登记/更新一个外部引擎（按 name 幂等 upsert）。

    字段语义：
    - `pid` / `port`：本地进程标识（可为 None；监控/停止/探活用）
    - `vram_mb`：当前声明的显存占用（MB）；None = 保留旧值（首次默认 0）。
      /free 成功释放后由 release() 归零；下次渲染重新抬升由插件再登记。
    - `health_url`：GET 探活（/health 的 external_engines 实时结果）
    - `release_url`：POST {}/free 式释放（auto_release 时 ModelManager 自动调）
    - `auto_release`：是否允许服务端在需要腾显存时自动 release（默认 True）
    - `meta`：自由扩展字段（checkpoint / version / model 等）
    返回登记后的快照副本。
    """
    name = str(name or "").strip()
    if not _NAME_RE.match(name):
        _bad(f"bad engine name {name!r}: expected {_NAME_RE.pattern}")
    now = time.time()
    with _LOCK:
        cur = dict(_ENGINES.get(name) or {})
        if kind is None:
            kind = cur.get("kind", "sidecar")
        kind = str(kind or "sidecar")
        if pid is None:
            pid = cur.get("pid")
        if pid is not None:
            try:
                pid = int(pid)
            except (TypeError, ValueError):
                _bad(f"pid must be an int, got {pid!r}")
            if pid <= 0:
                pid = None
        if port is None:
            port = cur.get("port")
        if port is not None:
            try:
                port = int(port)
            except (TypeError, ValueError):
                _bad(f"port must be an int, got {port!r}")
            if not (0 <= port <= 65535):
                _bad(f"port out of range: {port}")
        if vram_mb is None:
            vram_mb = cur.get("vram_mb", 0)
        try:
            vram_mb = max(0, int(vram_mb or 0))
        except (TypeError, ValueError):
            _bad(f"vram_mb must be an int, got {vram_mb!r}")
        if health_url is None:
            health_url = cur.get("health_url", "")
        if release_url is None:
            release_url = cur.get("release_url", "")
        health_url = _check_url("health_url", health_url)
        release_url = _check_url("release_url", release_url)
        if auto_release is None:
            auto_release = cur.get("auto_release", True)
        auto_release = bool(auto_release)
        if meta is None:
            meta = cur.get("meta", {})
        if not isinstance(meta, dict):
            _bad("meta must be a dict")
        entry = {
            "name": name,
            "kind": kind,
            "pid": pid,
            "port": port,
            "vram_mb": vram_mb,
            "max_vram_mb": max(int(cur.get("max_vram_mb") or 0), vram_mb),
            "health_url": health_url,
            "release_url": release_url,
            "auto_release": bool(auto_release and bool(release_url)),
            "meta": dict(meta),
            "registered_at": cur.get("registered_at") or now,
            "updated_at": now,
        }
        if vram_mb > 0:
            entry.pop("freed_at", None)
        elif cur.get("freed_at"):
            entry["freed_at"] = cur["freed_at"]
        _ENGINES[name] = entry
        # 登记成功 = spawn 完成 → 同名预占作废（预占额度转成实际声明）
        _RESERVATIONS.pop(name, None)
        return dict(entry)


def unregister(name=None):
    """注销一个（name）或全部（name 空）外部引擎，返回被移除的名字列表。"""
    with _LOCK:
        if name:
            _RESERVATIONS.pop(str(name), None)
            return [str(name)] if _ENGINES.pop(str(name), None) is not None else []
        names = list(_ENGINES)
        _ENGINES.clear()
        _RESERVATIONS.clear()
        return names


def items():
    """当前登记的引擎条目副本列表（不探活；监控/sys_probe 用）。"""
    with _LOCK:
        return [dict(v) for v in _ENGINES.values()]


def get(name):
    with _LOCK:
        v = _ENGINES.get(str(name))
        return dict(v) if v else None


def clear():
    """测试用：清空登记簿与预占。"""
    with _LOCK:
        _ENGINES.clear()
        _RESERVATIONS.clear()
        _PROBE_CACHE.clear()


def _pid_alive(pid):
    """本地进程是否存活（pid 未知 → 视为存活，不能据此剔除条目）。"""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    # 僵尸进程也算死亡（Linux：/proc/<pid>/stat 第三字段为 Z）
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as f:
            fields = f.read().split()
        if len(fields) > 2 and fields[2] == "Z":
            return False
    except OSError:
        pass
    return True


def total_vram_mb(live_only=False):
    """当前声明的外部引擎显存合计（MB）。

    live_only=True 时跳过本地 pid 已死亡的陈旧条目（sidecar 崩溃未注销时，
    声明值不应继续扣减 _check_total_budget 的预算）。pid 未知的条目仍计入。
    """
    with _LOCK:
        vals = list(_ENGINES.values())
    total = 0
    for v in vals:
        if live_only and not _pid_alive(v.get("pid")):
            continue
        total += int(v.get("vram_mb") or 0)
    return total


def auto_release_names():
    """可自动释放（auto_release + 有 release_url + 当前声明占用显存）的引擎名列表。

    已被 /free 清零（vram_mb=0）的引擎不再纳入——否则每次模型加载余量不足
    都会对它重复 POST /free。
    """
    with _LOCK:
        return sorted(k for k, v in _ENGINES.items()
                      if v.get("auto_release") and v.get("release_url")
                      and int(v.get("vram_mb") or 0) > 0)


def auto_release_candidates(skip_busy=True):
    """供 ModelManager 自动腾显存用的候选名单（已排除忙碌/探活失败/无占用）。"""
    allowed = set(auto_release_names())
    out = []
    for e in snapshot(probe=True):
        if e.get("name") not in allowed:
            continue
        if e.get("alive") is False:
            continue
        if skip_busy and _is_busy(e):
            continue
        out.append(e["name"])
    return out


def _http_json(url, payload=None, timeout=10.0):
    """带状态的 JSON HTTP：返回 (status, body)。连接失败 status=0、body=错误串。"""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            try:
                return r.status, json.loads(raw.decode())
            except ValueError:
                return r.status, raw.decode(errors="replace")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except ValueError:
            return e.code, str(e)
    except OSError as e:
        return 0, str(e)


def _probe_one(entry):
    """探活单个条目：返回带 alive/live 字段的副本。"""
    out = dict(entry)
    out["age_s"] = round(max(0.0, time.time() - float(entry.get("updated_at") or 0)), 1)
    url = entry.get("health_url") or ""
    if not url:
        out["alive"] = None
        return out
    st, body = _http_json(url, timeout=PROBE_TIMEOUT)
    if st == 200 and isinstance(body, dict):
        out["alive"] = bool(body.get("ok", True))
        out["live"] = {k: body.get(k) for k in
                       ("ok", "ready", "version", "gpu", "vram_free_mb",
                        "vram_total_mb", "jobs_in_progress", "jobs_queued",
                        "jobs_running", "busy")}
    else:
        out["alive"] = False
        out["live"] = {"error": str(body)[:200]}
    return out


def snapshot(probe=True, max_age=0.0):
    """登记簿快照；probe=True 时对带 health_url 的条目做实时探活（不持锁）。

    max_age>0 时复用最近一次探活结果（按条目 updated_at/health_url 失效），
    避免高频 /health 轮询在失效 sidecar 上每次阻塞 PROBE_TIMEOUT。
    """
    with _LOCK:
        entries = [dict(v) for v in _ENGINES.values()]
    if not probe:
        return [{**e, "age_s": round(max(0.0, time.time() - float(e.get("updated_at") or 0)), 1)}
                for e in entries]
    now = time.time()
    out = []
    for e in entries:
        ck = (e.get("name"), e.get("updated_at"), e.get("health_url"))
        if max_age > 0 and e.get("health_url"):
            with _LOCK:
                cached = _PROBE_CACHE.get(ck)
            if cached is not None and now - cached[0] <= max_age:
                out.append(dict(cached[1]))
                continue
        probed = _probe_one(e)
        if e.get("health_url"):
            with _LOCK:
                _PROBE_CACHE[ck] = (now, probed)
        out.append(dict(probed))
    return out


def release(name, timeout=None):
    """POST 外部引擎的 release_url 释放其显存/资源（如 tela /free）。

    成功（2xx 且响应非 {"ok": false}）后把登记项的 vram_mb 归零并记 freed_at；
    失败不抛异常（返回 ok=False + error），由调用方决定是否继续（腾显存失败
    不应让 load 直接崩，后续还有淘汰/预算检查）。
    """
    entry = get(name)
    if not entry:
        return {"ok": False, "name": str(name), "error": "engine not registered"}
    url = entry.get("release_url") or ""
    if not url:
        return {"ok": False, "name": str(name), "error": "no release_url"}
    t0 = time.time()
    st, body = _http_json(url, payload={},
                          timeout=float(timeout or RELEASE_TIMEOUT))
    ok = st == 200 and not (isinstance(body, dict) and body.get("ok") is False)
    res = {"ok": ok, "name": str(name), "status": st,
           "elapsed_s": round(time.time() - t0, 1),
           "response": body if isinstance(body, (dict, list)) else str(body)[:300]}
    if ok:
        now = time.time()
        with _LOCK:
            cur = _ENGINES.get(str(name))
            if cur is not None and cur.get("pid") == entry.get("pid"):
                cur["vram_mb"] = 0
                cur["freed_at"] = now
                cur["updated_at"] = now
    return res


def release_all(names=None):
    """对所有可自动释放的引擎依次调用 release；返回结果列表。"""
    with _LOCK:
        if names is None:
            targets = [k for k, v in _ENGINES.items()
                       if v.get("auto_release") and v.get("release_url")]
        else:
            targets = [str(n) for n in names]
    return [release(n) for n in targets]


# ---------- sidecar 启动闸门（reserve） ----------

def _sweep_reservations(now=None):
    """清掉过期预占（spawn 崩溃没来 register 时靠 TTL 回收）。"""
    now = time.time() if now is None else now
    with _LOCK:
        dead = [k for k, v in _RESERVATIONS.items() if float(v.get("expires") or 0) < now]
        for k in dead:
            _RESERVATIONS.pop(k, None)
        return dead


def reservations():
    """当前预占快照（/health 透出，便于排查"显存去哪了"）。"""
    _sweep_reservations()
    with _LOCK:
        return [dict(name=k, **{kk: vv for kk, vv in v.items()}) for k, v in _RESERVATIONS.items()]


def reserved_mb(exclude=()):
    """预占显存合计（MB），可排除指定引擎。"""
    _sweep_reservations()
    ex = {str(x) for x in (exclude or ())}
    with _LOCK:
        return sum(int(v.get("need_mb") or 0) for k, v in _RESERVATIONS.items() if k not in ex)


def cancel_reservation(name):
    """spawn 失败时回滚预占（register 成功则自动清除预占）。"""
    with _LOCK:
        return bool(_RESERVATIONS.pop(str(name), None))


def _is_busy(entry):
    """引擎是否有任务在跑（探活 live 里的 jobs_in_progress 等）。无健康信息 → False。"""
    live = entry.get("live") or {}
    for k in _BUSY_KEYS:
        try:
            if int(live.get(k) or 0) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def reserve(name, need_mb, *, probe_free=None, evict_torch=None, exclude=(),
            busy_check=True, margin_mb=None, ttl=None, release_timeout=None):
    """为即将启动的 sidecar 预留显存；不足时按 LRU 释放其它引擎 / 淘汰 torch 模型。

    参数：
    - `name`：引擎名（与 register 同名；重入时不会把自己释放掉）
    - `need_mb`：本次需要的显存（MB，声明值/预算档）
    - `probe_free`：callable() -> 可用字节（或 None=未知）。服务端传 ModelManager._free_bytes
    - `evict_torch`：callable(need_bytes) -> [{"key","bytes"}]，淘汰无租约 torch 模型；
      None = 不允许动 torch 模型（只释放 sidecar）
    - `exclude`：永不动这些引擎（如同一次执行里刚登记的）
    - `busy_check`：跳过有任务在跑的 sidecar（否则会掐掉正在渲染的任务）
    - `margin_mb`：额外保留量（默认 RESERVE_MARGIN_MB）
    返回 dict：
      {"ok", "name", "need_mb", "available_before_mb", "available_after_mb",
       "released":[{name,ok,vram_mb,elapsed_s}], "evicted":[{key,bytes}],
       "skipped_busy":[name], "failed":[{name,error}], "shortfall_mb", "reservation_ttl"}
    不抛异常（调用方按 ok 决定是否 spawn）。
    """
    name = str(name or "").strip()
    if not _NAME_RE.match(name):
        return {"ok": False, "name": name, "error": f"bad engine name {name!r}"}
    try:
        need = max(0, int(need_mb or 0))
    except (TypeError, ValueError):
        return {"ok": False, "name": name, "error": f"need_mb must be an int, got {need_mb!r}"}
    margin = int(RESERVE_MARGIN_MB if margin_mb is None else margin_mb)
    ttl_s = float(RESERVE_TTL if ttl is None else ttl)
    # ex：用户指定的永不释放名单（只作用于释放候选，不影响占用计算）。
    ex = {str(x) for x in (exclude or ())}
    skip_release = ex | {name}

    released, evicted, skipped_busy, failed = [], [], [], []
    with _RESERVE_LOCK:
        _sweep_reservations()

        def _free_mb():
            if probe_free is None:
                return None
            try:
                b = probe_free()
            except Exception as e:  # noqa: BLE001 - 探测失败按未知处理
                print(f"[ext-engines] probe_free 异常（按未知处理）: {e}", flush=True)
                return None
            return None if b is None else int(b // 1024**2)

        def _available():
            """可用显存（MB）。

            ⚠️ 只扣**预占**与 margin：物理余量（probe_free 实时读驱动）已经反映了
            其它引擎与 torch 模型的真实占用，再减它们的声明值就是双重扣减
            （单测 test_ext_engines_reserve.py 抓到的 bug）。
            释放 sidecar 后必须**重新**调本函数（重读物理余量），不能用旧值。
            """
            f = _free_mb()
            if f is None:
                return None
            # 所有预占都计入（包含同名已有预占——否则并发/重复 reserve 会基于
            # 漏算的可用量超卖）
            return f - reserved_mb() - margin

        before = _available()
        avail = before

        # ---- 第 1 步：LRU 释放空闲 sidecar ----
        # 物理余量未知（probe_free=None / 无 CUDA）时也走一遍：把空闲 sidecar 全放掉
        # 腾地方，但不阻塞启动（avail 未知 ⇒ 后续判定放行，交给 OOM 自愈兜底）。
        if avail is None or avail < need:
            entries = snapshot(probe=True) if busy_check else items()
            cands = [e for e in entries
                     if e.get("name") not in skip_release
                     and e.get("auto_release") and e.get("release_url")
                     and int(e.get("vram_mb") or 0) > 0]
            cands.sort(key=lambda e: float(e.get("updated_at") or 0))  # LRU：最久未用先放
            for e in cands:
                if avail is not None and avail >= need:
                    break
                # 已崩溃的 sidecar（探活失败）不浪费 release 超时，直接跳过
                if e.get("alive") is False:
                    continue
                if busy_check and _is_busy(e):
                    skipped_busy.append(e["name"])
                    continue
                claimed = int(e.get("vram_mb") or 0)
                res = release(e["name"], timeout=release_timeout)
                released.append({"name": e["name"], "ok": bool(res.get("ok")),
                                 "vram_mb": claimed,
                                 "elapsed_s": res.get("elapsed_s"),
                                 "error": res.get("error")})
                if res.get("ok"):
                    avail = _available()
                else:
                    failed.append({"name": e["name"],
                                   "error": str(res.get("error") or res.get("response"))[:200]})

        # ---- 第 2 步：仍不足且允许动 torch → 淘汰无租约模型（LRU）----
        if avail is not None and avail < need and evict_torch is not None:
            shortfall = (need - avail) * 1024**2
            try:
                got = evict_torch(shortfall) or []
            except Exception as e:  # noqa: BLE001 - 淘汰失败不抛，返回不足
                print(f"[ext-engines] evict_torch 异常（忽略）: {e}", flush=True)
                got = []
            for it in got:
                evicted.append({"key": it.get("key"),
                                "bytes": int(it.get("bytes") or 0)})
            if got:
                avail = _available()

        ok = avail is None or avail >= need
        shortfall = 0 if ok else int(need - (avail or 0))
        if ok:
            now = time.time()
            with _LOCK:
                _RESERVATIONS[name] = {"need_mb": need, "at": now,
                                       "expires": now + ttl_s}
        out = {"ok": ok, "name": name, "need_mb": need,
               "available_before_mb": before, "available_after_mb": avail,
               "released": released, "evicted": evicted,
               "skipped_busy": skipped_busy, "failed": failed,
               "shortfall_mb": shortfall,
               "reservation_ttl": ttl_s if ok else 0}
        print(f"[ext-engines] reserve({name}, need={need}MB) -> ok={ok} "
              f"avail {before}→{avail}MB released={[r['name'] for r in released if r['ok']]} "
              f"evicted={[e['key'] for e in evicted]} busy={skipped_busy} "
              f"shortfall={shortfall}MB", flush=True)
        return out
