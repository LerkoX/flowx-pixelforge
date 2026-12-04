"""object_store._miss_error 三类报错场景测试（2026-12-05）。

覆盖用户痛点：对象过期报错要一眼看懂——
① MODEL 组件过期（墓碑命中 MODEL kind → 提示重置 loader）
② 媒体对象被清理（墓碑命中 IMAGE/VIDEO → 提示重跑产出节点）
③ 从未创建（无记录 → 提示检查 id 来源）
"""
import time

from app.object_store import ObjectStore


def _store(ttl=3600):
    return ObjectStore(ttl_seconds=ttl)


def test_miss_never_created():
    st = _store()
    try:
        st.get("deadbeef" * 4)
        assert False, "应抛 KeyError"
    except KeyError as e:
        msg = str(e)
        assert "从未创建过" in msg, msg
        assert "请检查对象 id 来源" in msg, msg


def test_miss_model_tombstone_hint():
    st = _store(ttl=0.05)
    oid = st.put("MODEL", {"fake": "pipe"}, meta={"producer_op": "qwen_image.pipe@abc123"})
    time.sleep(0.1)
    st._sweep()
    try:
        st.get(oid)
        assert False, "应抛 KeyError"
    except KeyError as e:
        msg = str(e)
        assert "kind=MODEL" in msg, msg
        assert "qwen_image.pipe@abc123" in msg, msg
        assert "TTL 到期" in msg, msg
        assert "--from <组件 loader 节点>" in msg, msg
        assert "不持久化" in msg, msg


def test_miss_media_tombstone_hint():
    st = _store(ttl=0.05)
    oid = st.put("IMAGE", {"fake": "img"}, meta={"producer_op": "qwen_image.gen@def456"})
    time.sleep(0.1)
    st._sweep()
    try:
        st.get(oid)
        assert False, "应抛 KeyError"
    except KeyError as e:
        msg = str(e)
        assert "kind=IMAGE" in msg, msg
        assert "--from <产出节点>" in msg, msg
        assert "--from <组件 loader 节点>" not in msg, msg


def test_miss_orphan_reason():
    """孤儿到期原因要标注（区分常规 TTL）。"""
    st = ObjectStore(ttl_seconds=86400, orphan_ttl_seconds=0.05,
                     lease_alive=lambda lid: False)  # 租约已死
    from app import lease as _lease
    _lease.bind("lease-1")
    try:
        oid = st.put("COND", {"x": 1})
    finally:
        _lease.unbind()
    time.sleep(0.1)
    st._sweep()
    try:
        st.get(oid)
        assert False, "应抛 KeyError"
    except KeyError as e:
        assert "孤儿到期" in str(e), str(e)


def test_tombstone_bounded():
    st = _store(ttl=0.01)
    for _ in range(250):
        oid = st.put("COND", {})
        time.sleep(0.011)
        st._sweep()
    assert len(st._tombstones) <= 200
