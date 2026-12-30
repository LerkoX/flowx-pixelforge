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
        return dict(entry)


def unregister(name=None):
    """注销一个（name）或全部（name 空）外部引擎，返回被移除的名字列表。"""
    with _LOCK:
        if name:
            return [str(name)] if _ENGINES.pop(str(name), None) is not None else []
        names = list(_ENGINES)
        _ENGINES.clear()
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
    """测试用：清空登记簿。"""
    with _LOCK:
        _ENGINES.clear()


def total_vram_mb():
    """当前声明的外部引擎显存合计（MB）。"""
    with _LOCK:
        return sum(int(v.get("vram_mb") or 0) for v in _ENGINES.values())


def auto_release_names():
    """可自动释放（auto_release + 有 release_url）的引擎名列表。"""
    with _LOCK:
        return sorted(k for k, v in _ENGINES.items()
                      if v.get("auto_release") and v.get("release_url"))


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
                        "vram_total_mb")}
    else:
        out["alive"] = False
        out["live"] = {"error": str(body)[:200]}
    return out


def snapshot(probe=True):
    """登记簿快照；probe=True 时对带 health_url 的条目做实时探活（不持锁）。"""
    with _LOCK:
        entries = [dict(v) for v in _ENGINES.values()]
    if not probe:
        return [{**e, "age_s": round(max(0.0, time.time() - float(e.get("updated_at") or 0)), 1)}
                for e in entries]
    return [_probe_one(e) for e in entries]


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
