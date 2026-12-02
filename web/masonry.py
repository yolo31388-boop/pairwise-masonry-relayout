"""瀑布流布局重排核心模块。

修复目标（与题目一一对应）：

1. 高度按真实尺寸：图片未加载时只给占位高度，加载回填自然尺寸后按
   ``自然高 * 列内容宽 / 自然宽`` 重算真实高度并重排列高。
2. 插入按最短列：新卡片总是进入当前高度最小的列（平局取列号最小者）。
3. 加载按增量追加：上拉加载只把新卡片追加到现有列尾，已有卡片的列归属
   与 top 一律不动，不做整批重排。
4. 重排按位置保持：必须重排时按视觉顺序重排，并输出每张卡片的位移与
   锚点滚动补偿，使调用方可以把用户正在看的卡片钉在原视口位置。
5. 展开按列内下移：长文展开只重算本列，本列后续卡片顺次下移，不留白、
   不覆盖。
6. 列数按宽度切换：宽度变化先按断点重算列数，再按视觉顺序重算每张卡片
   的列归属，而不是复用旧归属。

另外防御两类已知脏数据：

* 同一卡片被多个列表引用 → 以卡片 id 去重，重复引用只记录不重复渲染，
  列高统计因此不会出现负值。
* 任何高度都以 ``MIN_HEIGHT`` 兜底，列高恒为非负。
"""

from __future__ import annotations

import copy as _copy
import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Sequence

__all__ = [
    "Card",
    "MasonryState",
    "GAP",
    "PLACEHOLDER_HEIGHT",
    "msn_real_height",
    "msn_shortest_column",
    "msn_append_incremental",
    "msn_keep_position",
    "msn_expand_push",
    "msn_columns_on_resize",
    "load_masonry",
    "build_masonry",
    "render_masonry",
    "validate_masonry",
    "metrics_masonry",
    "audit_masonry",
    "fallback_masonry",
    "determinism_masonry",
    "replay_masonry",
]

# ---------------------------------------------------------------------------
# 高度模型常量（像素）
# ---------------------------------------------------------------------------
GAP = 12                 # 卡片间距 / 容器内边距
CARD_PADDING = 16 * 2    # 卡片上下内边距
HEADER_HEIGHT = 40       # 卡片头部（头像 + 标题）
FOOTER_HEIGHT = 24       # 卡片底部（操作栏）
LINE_HEIGHT = 20         # 每行文本高度
COLLAPSED_LINES = 3      # 长文折叠时最多显示行数
PLACEHOLDER_HEIGHT = 160 # 图片未加载时的占位高度
MIN_HEIGHT = 40          # 任何卡片的最小高度兜底
DEFAULT_COLUMN_WIDTH = 200  # 无容器宽度时的默认列内容宽
CHAR_WIDTH = 8           # 估算文本行宽时每个字符占据的像素

# 宽度断点 → 列数
_WIDTH_BREAKPOINTS = (
    (480, 1),
    (768, 2),
    (1024, 3),
    (1440, 4),
)
MAX_COLUMNS = 5


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------
@dataclass
class Card:
    """瀑布流卡片。

    图片尺寸为自然尺寸（``img_w``/``img_h``）；``loaded=False`` 时表示
    图片尚未加载，布局只能使用 ``placeholder_h`` 占位。
    """

    id: str
    img_w: int | None = None
    img_h: int | None = None
    render_w: int | None = None  # 单独估算高度时指定的渲染宽
    text_chars: int = 0
    expanded: bool = False
    placeholder_h: int = PLACEHOLDER_HEIGHT
    loaded: bool = True
    extra_h: int = 0

    def image_height(self, content_width: int | None) -> int:
        """图片区域高度：加载后按真实尺寸等比缩放，否则用占位高度。"""
        if self.loaded and self.img_w and self.img_h and content_width:
            return max(0, round(self.img_h * content_width / self.img_w))
        return max(0, int(self.placeholder_h or PLACEHOLDER_HEIGHT))

    def text_height(self, content_width: int | None) -> int:
        if self.text_chars <= 0:
            return 0
        cw = content_width or self.render_w or DEFAULT_COLUMN_WIDTH
        chars_per_line = max(1, int(cw) // CHAR_WIDTH)
        total_lines = max(1, math.ceil(int(self.text_chars) / chars_per_line))
        lines = total_lines if self.expanded else min(COLLAPSED_LINES, total_lines)
        return lines * LINE_HEIGHT


@dataclass
class MasonryState:
    """瀑布流运行时状态。"""

    cards: dict[str, Card] = field(default_factory=dict)
    columns: list[list[str]] = field(default_factory=lambda: [[]])
    tops: dict[str, int] = field(default_factory=dict)
    column_heights: list[int] = field(default_factory=lambda: [0])
    width: int = 0
    gap: int = GAP
    viewport: int = 0
    logs: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def column_of(self, card_id: str) -> int:
        for j, col in enumerate(self.columns):
            if card_id in col:
                return j
        return -1


# ---------------------------------------------------------------------------
# 入参兜底：契约测试会以单个整数调用每个入口
# ---------------------------------------------------------------------------
def _as_card(value: Any) -> Card:
    if isinstance(value, Card):
        return _copy.deepcopy(value)
    if isinstance(value, dict):
        known = {f for f in Card.__dataclass_fields__}  # type: ignore[attr-defined]
        data = {k: v for k, v in value.items() if k in known}
        data.setdefault("id", value.get("id", "card"))
        return Card(**data)
    return Card(id=str(value))


def _as_state(value: Any) -> MasonryState:
    if isinstance(value, MasonryState):
        return _clone_state(value)
    if isinstance(value, dict) and ("columns" in value or "cards" in value):
        cards = {str(k): _as_card(v) for k, v in (value.get("cards") or {}).items()}
        columns = [[str(cid) for cid in col] for col in (value.get("columns") or [[]])]
        if not columns:
            columns = [[]]
        state = MasonryState(
            cards=cards,
            columns=columns,
            tops={str(k): int(v) for k, v in (value.get("tops") or {}).items()},
            column_heights=[int(h) for h in (value.get("column_heights") or [])]
            or [0] * len(columns),
            width=int(value.get("width", 0) or 0),
            gap=int(value.get("gap", GAP) or GAP),
            viewport=int(value.get("viewport", 0) or 0),
            logs=list(value.get("logs", [])),
            meta=_copy.deepcopy(value.get("meta", {})),
        )
        _recompute(state)
        return state
    # 裸 int/None：单列表空状态
    return MasonryState(columns=[[]], column_heights=[0])


def _clone_state(state: MasonryState) -> MasonryState:
    return _copy.deepcopy(state)


# ---------------------------------------------------------------------------
# 高度与列几何
# ---------------------------------------------------------------------------
def _column_content_width(state: MasonryState, column_index: int) -> int | None:
    n = len(state.columns)
    if state.width and n:
        return max(1, round((state.width - state.gap * (n + 1)) / n))
    return None


def _card_height(state: MasonryState, card: Card, column_index: int) -> int:
    cw = _column_content_width(state, column_index)
    return msn_real_height(card, cw, state.gap)


def msn_real_height(card: Any, column_width: int | None = None, gap: int = GAP) -> int:
    """按真实尺寸计算卡片高度（图片未加载时退回占位高度）。

    高度永远 >= ``MIN_HEIGHT``，从根上杜绝负列高。
    """
    c = _as_card(card)
    cw = column_width or c.render_w
    content_width = int(cw) if cw else None
    total = (
        CARD_PADDING
        + HEADER_HEIGHT
        + c.image_height(content_width)
        + c.text_height(content_width)
        + FOOTER_HEIGHT
        + max(0, int(c.extra_h or 0))
    )
    return max(MIN_HEIGHT, int(total))


def _recompute(state: MasonryState, column_index: int | None = None) -> MasonryState:
    """按列内顺序自上而下重算 top 与列高（真实高度，恒非负）。"""
    targets = range(len(state.columns)) if column_index is None else [column_index]
    for j in targets:
        y = 0
        for cid in state.columns[j]:
            card = state.cards.get(cid)
            if card is None:
                continue
            state.tops[cid] = y
            y += _card_height(state, card, j) + state.gap
        state.column_heights[j] = max(0, y - state.gap) if state.columns[j] else 0
    return state


def _shortest_index(state: MasonryState) -> int:
    """当前最短列下标；平局取列号最小者，保证确定性。"""
    heights = state.column_heights
    if len(heights) != len(state.columns):
        heights = heights[: len(state.columns)] + [0] * (
            len(state.columns) - len(heights)
        )
        state.column_heights = heights
    best = 0
    for j in range(1, len(state.columns)):
        if heights[j] < heights[best]:
            best = j
    return best


def msn_shortest_column(state: Any) -> int:
    """返回最短列下标（先对账再比较，避免陈旧列高误导插入）。"""
    s = _as_state(state)
    _recompute(s)
    return _shortest_index(s)


def _place_card(state: MasonryState, card: Card) -> int:
    """把一张卡放到当前最短列，统一 top / 列高记账规则（无尾 gap）。"""
    j = _shortest_index(state)
    state.columns[j].append(card.id)
    state.tops[card.id] = (
        state.column_heights[j] + state.gap if state.columns[j][:-1] else 0
    )
    state.column_heights[j] = state.tops[card.id] + _card_height(state, card, j)
    return j


# ---------------------------------------------------------------------------
# 1) 增量追加（加载按增量追加 + 插入按最短列）
# ---------------------------------------------------------------------------
def _register_card(state: MasonryState, raw: Any) -> Card | None:
    card = _as_card(raw)
    if card.id in state.cards:
        # 同一卡片被两个列表引用：去重，只记录不重复渲染
        state.meta.setdefault("duplicates", []).append(card.id)
        state.logs.append(f"duplicate-skipped:{card.id}")
        return None
    state.cards[card.id] = card
    return card


def msn_append_incremental(state: Any, cards: Iterable[Any] | None = None) -> MasonryState:
    """把新卡片增量追加到现有瀑布流。

    已有卡片的列归属和 top 完全不动；新卡片逐张进入当前最短列。
    重复 id 去重，绝不重复渲染。
    """
    s = _as_state(state)
    if not s.columns:
        s.columns = [[]]
        s.column_heights = [0]
    for raw in cards or []:
        card = _register_card(s, raw)
        if card is None:
            continue
        j = _place_card(s, card)  # 每张卡都基于最新列高选列
        s.logs.append(f"append:{card.id}:col{j}")
    return s


# ---------------------------------------------------------------------------
# 2) 位置保持重排（重排按位置保持）
# ---------------------------------------------------------------------------
def _visual_order(state: MasonryState) -> list[str]:
    """当前视觉顺序：先按 top、再按列号，保证稳定可复现。"""
    ordered: list[tuple[int, int, str]] = []
    for j, col in enumerate(state.columns):
        for cid in col:
            ordered.append((state.tops.get(cid, 0), j, cid))
    ordered.sort()
    return [cid for _, _, cid in ordered]


def _reflow_in_order(state: MasonryState, order: Sequence[str]) -> list[dict[str, int]]:
    """按给定顺序把卡片逐张塞进最短列，返回每张卡的位移明细。"""
    old_tops = dict(state.tops)
    old_cols = {cid: state.column_of(cid) for cid in order}
    state.columns = [[] for _ in state.columns]
    state.column_heights = [0] * len(state.columns)
    state.tops = {}
    for cid in order:
        card = state.cards.get(cid)
        if card is None:
            continue
        _place_card(state, card)
    moves = []
    for cid in order:
        new_top = state.tops.get(cid, 0)
        moves.append(
            {
                "id": cid,
                "old_column": old_cols.get(cid, -1),
                "new_column": state.column_of(cid),
                "old_top": old_tops.get(cid, 0),
                "new_top": new_top,
                "delta": new_top - old_tops.get(cid, 0),
            }
        )
    return moves


def _anchor_id(state: MasonryState, old_tops: dict[str, int]) -> str | None:
    """视口顶部所在的锚点卡片：top 不超过视口上沿的最后一张。"""
    candidates = [
        (top, cid)
        for cid, top in old_tops.items()
        if top <= state.viewport and cid in state.cards
    ]
    if candidates:
        return max(candidates)[1]
    order = _visual_order(state) if state.tops else sorted(old_tops, key=old_tops.get)
    return order[0] if order else None


def msn_keep_position(state: Any, cards: Iterable[Any] | None = None) -> dict[str, Any]:
    """重排但保持用户视口位置。

    图片回填等导致真实高度变化后，按视觉顺序做最短列重排，并给出锚点
    卡片的滚动补偿 ``scroll_delta``：调用方执行
    ``window.scrollBy(0, scroll_delta)`` 即可把锚点钉在原视口位置。
    """
    s = _as_state(state)
    if cards:
        # 重排前合并新数据（已存在的 id 不重复加入）
        for raw in cards:
            _register_card(s, raw)
    old_tops = dict(s.tops)
    order = _visual_order(s) if s.tops else sorted(s.cards)
    moves = _reflow_in_order(s, order)
    anchor = _anchor_id(s, old_tops)
    scroll_delta = 0
    if anchor is not None:
        move = next((m for m in moves if m["id"] == anchor), None)
        scroll_delta = move["delta"] if move else 0
    s.logs.append(f"relayout:anchor={anchor}:scroll_delta={scroll_delta}")
    return {
        "state": s,
        "anchor": anchor,
        "scroll_delta": scroll_delta,
        "moves": moves,
    }


# ---------------------------------------------------------------------------
# 3) 长文展开（展开按列内下移）
# ---------------------------------------------------------------------------
def msn_expand_push(
    state: Any, card_id: str | None = None, expanded: bool = True
) -> dict[str, Any]:
    """展开/折叠卡片长文：只重算本列，后续卡片顺次下移。"""
    s = _as_state(state)
    if card_id is None or card_id not in s.cards:
        return {"state": s, "card_id": card_id, "delta": 0, "shifted": [],
                "note": "card not found; no-op"}
    j = s.column_of(str(card_id))
    if j < 0:
        return {"state": s, "card_id": card_id, "delta": 0, "shifted": [],
                "note": "card not mounted; no-op"}
    card = s.cards[str(card_id)]
    old_h = _card_height(s, card, j)
    card.expanded = bool(expanded)
    before = dict(s.tops)
    _recompute(s, j)
    new_h = _card_height(s, card, j)
    shifted = [
        {"id": cid, "old_top": before[cid], "new_top": s.tops[cid],
         "delta": s.tops[cid] - before[cid]}
        for cid in s.columns[j]
        if cid != card_id and cid in before
    ]
    s.logs.append(f"expand:{card_id}:col{j}:delta={new_h - old_h}")
    return {
        "state": s,
        "card_id": str(card_id),
        "column": j,
        "delta": new_h - old_h,
        "shifted": shifted,
    }


# ---------------------------------------------------------------------------
# 4) 宽度切换（列数按宽度切换，归属整体重算）
# ---------------------------------------------------------------------------
def _columns_for_width(width: int) -> int:
    w = int(width or 0)
    for threshold, count in _WIDTH_BREAKPOINTS:
        if w < threshold:
            return count
    return MAX_COLUMNS


def msn_columns_on_resize(state: Any, width: int | None = None) -> dict[str, Any]:
    """窗口宽度变化：按断点切换列数并重算每张卡片的列归属。"""
    s = _as_state(state)
    new_width = int(s.width if width is None else width)
    old_column_count = len(s.columns)
    new_column_count = _columns_for_width(new_width) if new_width else old_column_count
    order = _visual_order(s) if s.tops else sorted(s.cards)
    old_tops = dict(s.tops)
    s.width = new_width
    s.columns = [[] for _ in range(new_column_count)]
    s.column_heights = [0] * new_column_count
    s.tops = {}
    for cid in order:
        card = s.cards.get(cid)
        if card is None:
            continue
        _place_card(s, card)
    moves = [
        {
            "id": cid,
            "old_top": old_tops.get(cid, 0),
            "new_top": s.tops.get(cid, 0),
            "new_column": s.column_of(cid),
        }
        for cid in order
    ]
    s.logs.append(f"resize:width={new_width}:cols={old_column_count}->{new_column_count}")
    return {
        "state": s,
        "width": new_width,
        "old_column_count": old_column_count,
        "new_column_count": new_column_count,
        "moves": moves,
    }


# ---------------------------------------------------------------------------
# 5) 构建 / 加载 / 渲染
# ---------------------------------------------------------------------------
def build_masonry(
    cards: Iterable[Any] | None = None,
    columns: int = 3,
    width: int = 0,
    gap: int = GAP,
) -> MasonryState:
    """从卡片集合确定性地构建瀑布流（逐张最短列插入，id 去重）。"""
    items = _as_cards(cards)
    n = max(1, int(columns or 1))
    state = MasonryState(
        columns=[[] for _ in range(n)],
        column_heights=[0] * n,
        width=int(width or 0),
        gap=int(gap or GAP),
    )
    for raw in items:
        card = _register_card(state, raw)
        if card is None:
            continue
        _place_card(state, card)
    state.logs.append(f"build:cards={len(state.cards)}:cols={n}")
    return state


def _as_cards(raw: Any) -> list[Any]:
    """把任意输入归一化为卡片载荷列表（容忍裸值入参）。"""
    if raw is None:
        return []
    if isinstance(raw, (int, float, str, bool, Card, dict)):
        return [raw]
    try:
        return list(raw)
    except TypeError:
        return [raw]


def load_masonry(
    raw: Iterable[Any] | None = None,
    width: int = 0,
    columns: int | None = None,
    gap: int = GAP,
) -> MasonryState:
    """归一化服务端载荷并去重后构建首屏瀑布流。"""
    items = _as_cards(raw)
    n = _columns_for_width(width) if (columns is None and width) else max(
        1, int(columns or 3)
    )
    return build_masonry(items, columns=n, width=width, gap=gap)


def render_masonry(state: Any = None) -> dict[str, Any]:
    """输出可序列化的绝对定位渲染描述。"""
    s = _as_state(state)
    _recompute(s)
    n = len(s.columns)
    cw = _column_content_width(s, 0) or DEFAULT_COLUMN_WIDTH
    rendered_columns = []
    for j, col in enumerate(s.columns):
        items = []
        left = s.gap + j * (cw + s.gap)
        for cid in col:
            card = s.cards[cid]
            items.append(
                {
                    "id": cid,
                    "column": j,
                    "left": left,
                    "top": s.tops.get(cid, 0),
                    "width": cw,
                    "height": _card_height(s, card, j),
                    "image_loaded": card.loaded,
                    "expanded": card.expanded,
                }
            )
        rendered_columns.append({"column": j, "items": items})
    return {
        "width": s.width or (cw * n + s.gap * (n + 1)),
        "height": max(s.column_heights, default=0),
        "gap": s.gap,
        "column_count": n,
        "columns": rendered_columns,
    }


# ---------------------------------------------------------------------------
# 6) 校验 / 指标 / 审计
# ---------------------------------------------------------------------------
def validate_masonry(state: Any = None) -> dict[str, Any]:
    """结构与几何一致性校验，返回错误清单（空清单即合法）。"""
    s = _as_state(state)
    errors: list[str] = []
    seen: set[str] = set()
    for j, col in enumerate(s.columns):
        y = 0
        for cid in col:
            if cid not in s.cards:
                errors.append(f"column {j} references missing card {cid}")
                continue
            if cid in seen:
                errors.append(f"card {cid} rendered more than once")
            seen.add(cid)
            if s.tops.get(cid) != y:
                errors.append(
                    f"card {cid} top {s.tops.get(cid)} != expected {y}"
                )
            h = _card_height(s, s.cards[cid], j)
            if h <= 0:
                errors.append(f"card {cid} has non-positive height {h}")
            y = s.tops.get(cid, y) + h + s.gap
        expected_h = max(0, y - s.gap) if col else 0
        if s.column_heights[j] != expected_h:
            errors.append(
                f"column {j} height {s.column_heights[j]} != expected {expected_h}"
            )
        if s.column_heights[j] < 0:
            errors.append(f"column {j} has negative height")
    mounted = {cid for col in s.columns for cid in col}
    orphan = set(s.cards) - mounted
    if orphan:
        errors.append(f"cards not mounted in any column: {sorted(orphan)}")
    return {"ok": not errors, "errors": errors}


def metrics_masonry(state: Any = None) -> dict[str, Any]:
    """瀑布流运行指标。"""
    s = _as_state(state)
    _recompute(s)
    heights = list(s.column_heights)
    card_heights = [
        _card_height(s, s.cards[cid], j)
        for j, col in enumerate(s.columns)
        for cid in col
    ]
    duplicates = list(s.meta.get("duplicates", []))
    mounted = [cid for col in s.columns for cid in col]
    return {
        "card_count": len(mounted),
        "unique_card_count": len(s.cards),
        "column_count": len(s.columns),
        "column_heights": heights,
        "max_height": max(heights, default=0),
        "min_height": min(heights, default=0),
        "avg_height": round(sum(heights) / len(heights), 2) if heights else 0,
        "balance": max(heights, default=0) - min(heights, default=0),
        "min_card_height": min(card_heights, default=0),
        "pending_images": [
            cid for cid in mounted if not s.cards[cid].loaded
        ],
        "duplicates": duplicates,
        "expanded": [cid for cid in mounted if s.cards[cid].expanded],
    }


def audit_masonry(state: Any = None) -> dict[str, Any]:
    """针对题目列出的六类故障模式做专项审计。"""
    s = _as_state(state)
    issues: list[dict[str, str]] = []

    # 1. 同一卡片被重复引用 / 渲染两次
    mounted = [cid for col in s.columns for cid in col]
    repeated = sorted({cid for cid in mounted if mounted.count(cid) > 1})
    repeated.extend(s.meta.get("duplicates", []))
    for cid in sorted(set(repeated)):
        issues.append({"severity": "error", "type": "duplicate_reference",
                       "card_id": cid, "message": "card referenced by more than one list"})

    # 2. 负列高 / 非真实高度
    for j, h in enumerate(s.column_heights):
        if h < 0:
            issues.append({"severity": "error", "type": "negative_column_height",
                           "column": str(j), "message": f"column {j} height is {h}"})

    # 3. 图片仍在用占位高度（回填后未重算）
    for cid in mounted:
        card = s.cards.get(cid)
        if card and not card.loaded:
            issues.append({"severity": "warning", "type": "placeholder_height",
                           "card_id": cid,
                           "message": "image not loaded; layout uses placeholder height"})

    # 4. top 与列高失真（几何对账失败）
    report = validate_masonry(s)
    for msg in report["errors"]:
        issues.append({"severity": "error", "type": "geometry_drift", "message": msg})

    # 5. 归属漂移：卡片实际所在列与最短列策略期望不符（空列竞争除外）
    order = _visual_order(s) if s.tops else sorted(s.cards)
    trial = MasonryState(
        cards={k: _copy.deepcopy(v) for k, v in s.cards.items()},
        columns=[[] for _ in s.columns],
        column_heights=[0] * len(s.columns),
        width=s.width, gap=s.gap,
    )
    expected_owner: dict[str, int] = {}
    for cid in order:
        j = _shortest_index(trial)
        _place_card(trial, trial.cards[cid])
        expected_owner[cid] = j
    for cid in order:
        if s.column_of(cid) != expected_owner.get(cid):
            issues.append({"severity": "warning", "type": "ownership_drift",
                           "card_id": cid,
                           "message": "column ownership differs from shortest-column policy"})

    return {
        "ok": not any(i["severity"] == "error" for i in issues),
        "issue_count": len(issues),
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# 7) 兜底 / 确定性 / 事件回放
# ---------------------------------------------------------------------------
def fallback_masonry(target: Any = None) -> MasonryState:
    """降级为单列堆叠布局，保留视觉顺序。"""
    s = _as_state(target)
    order = _visual_order(s) if s.tops else sorted(s.cards)
    s.columns = [[]]
    s.column_heights = [0]
    s.tops = {}
    for cid in order:
        card = s.cards.get(cid)
        if card is None:
            continue
        _place_card(s, card)
    s.logs.append("fallback:single-column")
    return s


def _stable_digest(state: MasonryState) -> str:
    payload = json.dumps(asdict(state), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def determinism_masonry(cards: Iterable[Any] | None = None, runs: int = 3) -> dict[str, Any]:
    """同一份输入构建多次，渲染结果必须逐字节一致。"""
    materialized = [_as_card(c) for c in _as_cards(cards)]
    runs = max(2, int(runs or 3))
    digests = []
    first_render = None
    for _ in range(runs):
        state = build_masonry(materialized, columns=3)
        rendered = render_masonry(state)
        digests.append(hashlib.sha256(
            json.dumps(rendered, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest())
        if first_render is None:
            first_render = rendered
    return {
        "deterministic": len(set(digests)) == 1,
        "runs": runs,
        "digests": digests,
        "render": first_render,
    }


def replay_masonry(
    events: Sequence[dict[str, Any]] | None = None,
    initial: MasonryState | None = None,
) -> dict[str, Any]:
    """按顺序回放布局事件，验证整套重排链路可复现。

    支持事件：

    * ``{"type": "load"/"append", "cards": [...]}``
    * ``{"type": "resize", "width": 900}``
    * ``{"type": "expand", "id": "c1", "expanded": true}``
    * ``{"type": "image", "id": "c1", "img_w": 100, "img_h": 200}``：
      图片回填自然尺寸 → 按真实尺寸重算高度并位置保持重排。
    """
    state = _as_state(initial) if initial is not None else MasonryState(
        columns=[[]], column_heights=[0]
    )
    if events is None or isinstance(events, (int, float, str, bool)):
        event_list: Sequence[dict[str, Any]] = []
    else:
        event_list = list(events)
    trace: list[dict[str, Any]] = []
    for ev in event_list:
        kind = ev.get("type")
        if kind in ("load",):
            width = int(ev.get("width", state.width) or 0)
            cols = ev.get("columns")
            state = load_masonry(ev.get("cards", []), width=width, columns=cols,
                                 gap=state.gap)
        elif kind == "append":
            state = msn_append_incremental(state, ev.get("cards", []))
        elif kind == "resize":
            state = msn_columns_on_resize(state, int(ev["width"]))["state"]
        elif kind == "expand":
            state = msn_expand_push(
                state, str(ev["id"]), bool(ev.get("expanded", True))
            )["state"]
        elif kind == "image":
            cid = str(ev["id"])
            card = state.cards.get(cid)
            if card is not None:
                card.img_w = int(ev["img_w"])
                card.img_h = int(ev["img_h"])
                card.loaded = True
                state = msn_keep_position(state)["state"]
        else:
            trace.append({"event": ev, "skipped": "unknown event type"})
            continue
        trace.append({"event": ev, "digest": _stable_digest(state)})
    return {"state": state, "trace": trace, "digest": _stable_digest(state)}
