"""六类故障修复 + 两类脏数据防御的行为测试。"""

import pytest

from web.masonry import (
    GAP,
    Card,
    MasonryState,
    audit_masonry,
    build_masonry,
    determinism_masonry,
    fallback_masonry,
    load_masonry,
    metrics_masonry,
    msn_append_incremental,
    msn_columns_on_resize,
    msn_expand_push,
    msn_keep_position,
    msn_real_height,
    msn_shortest_column,
    render_masonry,
    replay_masonry,
    validate_masonry,
)


def make_cards(n, **kw):
    return [Card(id=f"c{i}", text_chars=10, **kw) for i in range(n)]


# --- 修复 1：高度按真实尺寸 ----------------------------------------------
def test_real_height_placeholder_then_natural():
    card = Card(id="c1", loaded=False, placeholder_h=120)
    h_placeholder = msn_real_height(card, column_width=200)
    # 未加载：图片区按占位高度计入
    assert h_placeholder > 120

    card.loaded = True
    card.img_w, card.img_h = 100, 300  # 自然高宽比 3:1 → 列宽 200 时图高 600
    h_real = msn_real_height(card, column_width=200)
    assert h_real > h_placeholder
    assert h_real > 600  # 图片区等比放大后整体更高

    # 任意卡片高度恒为正，列高不可能为负
    assert msn_real_height(Card(id="x", img_h=-999, img_w=10), 200) > 0


def test_image_backfill_recalculates_column_geometry():
    cards = [
        Card(id="c1", loaded=False, placeholder_h=80),
        Card(id="c2", loaded=False, placeholder_h=80),
    ]
    state = build_masonry(cards, columns=2, width=424)
    before = dict(state.tops)
    # 回填一张很高的真实图片
    state.cards["c1"].loaded = True
    state.cards["c1"].img_w, state.cards["c1"].img_h = 50, 400
    result = msn_keep_position(state)
    state = result["state"]
    assert validate_masonry(state)["ok"]
    # 几何对账后所有 top 与列高自洽，且锚点位移被显式报告
    assert result["anchor"] in ("c1", "c2")
    assert state.tops["c1"] == 0
    assert before is not state.tops


# --- 修复 2：插入按最短列 ------------------------------------------------
def test_insert_always_picks_shortest_column():
    state = build_masonry(make_cards(3), columns=3)
    # 三张等高卡 → 每列一张
    assert [len(c) for c in state.columns] == [1, 1, 1]
    tall = Card(id="tall", text_chars=2000)
    state = msn_append_incremental(state, [tall])
    chosen = state.column_of("tall")
    assert chosen == msn_shortest_column(build_masonry(make_cards(3), columns=3))
    # 连续追加 10 张，每次落点都必须是插入前的最短列
    state = build_masonry([], columns=4)
    for i in range(10):
        before = list(state.column_heights)
        state = msn_append_incremental(state, [Card(id=f"x{i}", text_chars=i * 5)])
        col = state.column_of(f"x{i}")
        assert before[col] == min(before)


# --- 修复 3：加载按增量追加（已有卡片位置不动） ---------------------------
def test_incremental_append_does_not_move_existing_cards():
    state = load_masonry(make_cards(6), width=640)
    old_owner = {cid: state.column_of(cid) for cid in state.cards}
    old_tops = dict(state.tops)

    more = [Card(id=f"n{i}", text_chars=10) for i in range(4)]
    state = msn_append_incremental(state, more)
    for cid, col in old_owner.items():
        assert state.column_of(cid) == col          # 列归属不变
        assert state.tops[cid] == old_tops[cid]     # top 不变，不会整体上移
    assert len(state.cards) == 10
    assert all(state.column_of(c.id) >= 0 for c in more)
    assert validate_masonry(state)["ok"]


# --- 修复 4：重排按位置保持 ----------------------------------------------
def test_keep_position_reports_anchor_scroll_compensation():
    state = build_masonry(
        [Card(id=f"c{i}", loaded=False, placeholder_h=60 + i * 5) for i in range(8)],
        columns=3,
        width=640,
    )
    state.viewport = state.tops["c5"]  # 用户正看到 c5
    for card in state.cards.values():  # 全部回填真实尺寸，高度普遍变化
        card.loaded = True
        card.img_w, card.img_h = 100, 100 + int(card.id[1:]) * 40
    result = msn_keep_position(state)
    assert result["anchor"] == "c5"
    anchor_move = next(m for m in result["moves"] if m["id"] == "c5")
    assert result["scroll_delta"] == anchor_move["delta"]
    assert validate_masonry(result["state"])["ok"]


# --- 修复 5：展开按列内下移 ----------------------------------------------
def test_expand_pushes_only_same_column_cards_down():
    state = build_masonry(
        [Card(id=f"c{i}", text_chars=400) for i in range(6)],
        columns=3,
        width=640,
    )
    target_col = state.column_of("c1")
    same_col_after = state.columns[target_col][1:]
    other_cols = [
        cid for j, col in enumerate(state.columns) if j != target_col for cid in col
    ]
    other_tops = {cid: state.tops[cid] for cid in other_cols}

    result = msn_expand_push(state, "c1", True)
    state = result["state"]
    assert result["delta"] > 0
    # 同列后续卡片顺次下移同样的距离，无空白无覆盖
    for item in result["shifted"]:
        assert item["id"] in same_col_after
        assert item["delta"] == result["delta"]
    # 其它列完全不受影响
    for cid in other_cols:
        assert state.tops[cid] == other_tops[cid]
    assert validate_masonry(state)["ok"]

    # 折叠回去恢复原状
    restored = msn_expand_push(state, "c1", False)["state"]
    assert restored.tops["c1"] == build_masonry(
        [Card(id=f"c{i}", text_chars=400) for i in range(6)], columns=3, width=640
    ).tops["c1"]


# --- 修复 6：列数按宽度切换并整体重算归属 --------------------------------
def test_resize_recomputes_column_count_and_ownership():
    state = build_masonry(make_cards(12), columns=4, width=1200)
    old_owner = {cid: state.column_of(cid) for cid in state.cards}

    narrow = msn_columns_on_resize(state, 600)  # 480<=600<768 → 2 列
    assert narrow["new_column_count"] == 2
    assert len(narrow["state"].columns) == 2
    # 每张卡片都被重新分配，且无卡片丢失/覆盖
    mounted = [cid for col in narrow["state"].columns for cid in col]
    assert sorted(mounted) == sorted(state.cards)
    assert validate_masonry(narrow["state"])["ok"]

    wide = msn_columns_on_resize(narrow["state"], 1500)  # >=1440 → 5 列
    assert wide["new_column_count"] == 5
    assert validate_masonry(wide["state"])["ok"]

    tiny = msn_columns_on_resize(state, 300)  # <480 → 1 列
    assert tiny["new_column_count"] == 1


# --- 脏数据防御：重复引用去重、列高恒非负 --------------------------------
def test_duplicate_card_reference_renders_once():
    dup = Card(id="dup", text_chars=50)
    state = build_masonry([dup, Card(id="other"), dup], columns=2)
    mounted = [cid for col in state.columns for cid in col]
    assert mounted.count("dup") == 1          # 只渲染一次
    assert state.meta["duplicates"] == ["dup"]
    assert all(h >= 0 for h in state.column_heights)
    report = audit_masonry(state)
    assert any(i["type"] == "duplicate_reference" for i in report["issues"])
    assert metrics_masonry(state)["card_count"] == 2


def test_column_heights_never_negative():
    state = build_masonry(
        [Card(id="a", img_h=-500, img_w=10, loaded=True), Card(id="b")],
        columns=2,
        width=424,
    )
    assert all(h >= 0 for h in state.column_heights)
    assert validate_masonry(state)["ok"]
    assert audit_masonry(state)["ok"]


# --- 渲染、兜底、确定性、回放 --------------------------------------------
def test_render_outputs_absolute_positions():
    state = load_masonry(make_cards(5), width=640)
    out = render_masonry(state)
    assert out["column_count"] == 2
    assert out["height"] == max(state.column_heights)
    for col in out["columns"]:
        for item in col["items"]:
            assert item["top"] >= 0 and item["width"] > 0 and item["height"] > 0


def test_fallback_single_column_keeps_visual_order():
    from web.masonry import _visual_order

    state = build_masonry(make_cards(6), columns=3)
    order_before = _visual_order(state)
    single = fallback_masonry(state)
    assert len(single.columns) == 1
    assert single.columns[0] == order_before


def test_determinism_across_runs():
    cards = [Card(id=f"c{i}", text_chars=i * 37, img_h=100 + i * 13, img_w=80)
             for i in range(15)]
    report = determinism_masonry(cards, runs=5)
    assert report["deterministic"] and report["runs"] == 5


def test_replay_full_event_chain_is_reproducible():
    events = [
        {"type": "load", "width": 640,
         "cards": [Card(id=f"c{i}", loaded=False).__dict__ for i in range(4)]},
        {"type": "append",
         "cards": [Card(id=f"c{i}", loaded=False).__dict__ for i in range(4, 7)]},
        {"type": "resize", "width": 900},
        {"type": "expand", "id": "c2", "expanded": True},
        {"type": "image", "id": "c1", "img_w": 100, "img_h": 260},
        {"type": "image", "id": "c3", "img_w": 100, "img_h": 180},
    ]
    r1 = replay_masonry(events)
    r2 = replay_masonry(events)
    assert r1["digest"] == r2["digest"]
    state = r1["state"]
    assert validate_masonry(state)["ok"]
    assert state.cards["c1"].loaded and state.cards["c3"].loaded
    assert len(state.cards) == 7
    # 增量追加的卡片仍在，且展开状态保留
    assert state.cards["c2"].expanded is True


def test_contract_style_scalar_args_are_tolerated():
    # 与 tests/test_masonry.py 相同的裸 int 调用方式
    for fn in (msn_real_height, msn_shortest_column, msn_append_incremental,
               msn_keep_position, msn_expand_push, msn_columns_on_resize,
               load_masonry, build_masonry, render_masonry, validate_masonry,
               metrics_masonry, audit_masonry, fallback_masonry,
               determinism_masonry, replay_masonry):
        assert fn(1) is not None
