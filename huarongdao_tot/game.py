"""
华容道游戏引擎 — Piece, State, 移动合法性判断, 棋盘渲染。
所有棋子只能滑动，不能拿出棋盘。逻辑与 LLM 无关（确定性计算）。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
from functools import lru_cache


class Shape(IntEnum):
    BIG_SQUARE   = 0   # 曹操 2x2
    HORIZONTAL_2 = 1   # 关羽 2x1 横
    VERTICAL_2   = 2   # 五虎将 1x2 竖
    SMALL_1      = 3   # 小兵 1x1

    @property
    def w(self): return [2, 2, 1, 1][self.value]
    @property
    def h(self): return [2, 1, 2, 1][self.value]

    @property
    def label(self): return ["2×2 大方块", "2×1 横条", "1×2 竖条", "1×1 小兵"][self.value]

DIRECTIONS = [(-1, 0, "上"), (1, 0, "下"), (0, -1, "左"), (0, 1, "右")]

PIECE_NAMES = {
    "caocao": "曹操", "guanyu": "关羽", "zhangfei": "张飞",
    "zhaoyun": "赵云", "machao": "马超", "huangzhong": "黄忠",
}

PIECE_DISPLAY = {"曹操": "曹", "关羽": "关", "张飞": "张", "赵云": "赵",
                 "马超": "马", "黄忠": "黄",
                 "兵1": "兵", "兵2": "卒", "兵3": "勇", "兵4": "士"}


@dataclass(frozen=True)
class Piece:
    """不可变棋子"""
    name: str
    shape: Shape
    row: int
    col: int

    def cells(self) -> set[tuple[int, int]]:
        return {(self.row + dr, self.col + dc)
                for dr in range(self.shape.h)
                for dc in range(self.shape.w)}

    def moved(self, dr: int, dc: int) -> Piece:
        return Piece(self.name, self.shape, self.row + dr, self.col + dc)

    def __hash__(self): return hash((self.name, self.shape, self.row, self.col))


@dataclass(frozen=True)
class State:
    """不可变棋盘状态 — 支持哈希去重"""
    pieces: tuple[Piece, ...]
    parent: State | None = field(default=None, repr=False, compare=False)
    move_desc: str = field(default="", repr=False, compare=False)
    depth: int = field(default=0, repr=False, compare=False)

    COLS, ROWS = 5, 4
    EXIT_COLS = (1, 2)

    @property
    def occupied(self) -> set[tuple[int, int]]:
        return set().union(*(p.cells() for p in self.pieces))

    def get_piece_at(self, r: int, c: int) -> Piece | None:
        for p in self.pieces:
            if (r, c) in p.cells():
                return p
        return None

    def get_piece_by_name(self, name: str) -> Piece | None:
        for p in self.pieces:
            if p.name == name:
                return p
        return None

    @property
    def caocao(self) -> Piece:
        for p in self.pieces:
            if p.shape == Shape.BIG_SQUARE:
                return p
        raise ValueError("no caocao")

    @property
    def is_solved(self) -> bool:
        cao = self.caocao
        return cao.row == 2 and cao.col == 1

    def can_move(self, piece: Piece, dr: int, dc: int) -> bool:
        new_cells = {(r + dr, c + dc) for r, c in piece.cells()}
        for r, c in new_cells:
            if not (0 <= r < self.ROWS and 0 <= c < self.COLS):
                return False
        other = self.occupied - piece.cells()
        return not (new_cells & other)

    def move(self, piece: Piece, dr: int, dc: int, dname: str) -> State:
        new_pieces = tuple(
            p.moved(dr, dc) if p is piece else p for p in self.pieces
        )
        return State(new_pieces, parent=self,
                     move_desc=f"{piece.name}向{dname}移1格",
                     depth=self.depth + 1)

    def succ(self) -> list[State]:
        """生成所有合法后继 (确定性计算，不依赖 LLM)"""
        result = []
        for p in self.pieces:
            for dr, dc, dname in DIRECTIONS:
                if self.can_move(p, dr, dc):
                    result.append(self.move(p, dr, dc, dname))
        return result

    def hash_key(self) -> int:
        return hash(tuple(sorted(
            (p.name, p.shape.value, p.row, p.col) for p in self.pieces)))

    def __hash__(self): return self.hash_key()
    def __eq__(self, o): return isinstance(o, State) and self.hash_key() == o.hash_key()

    def to_grid_str(self) -> str:
        """渲染为文本棋盘 (用于 LLM prompt)"""
        lines = ["    0   1   2   3   4", "  ┌──────────────┐"]
        grid = [["  " for _ in range(self.COLS)] for _ in range(self.ROWS)]
        for p in self.pieces:
            ch = PIECE_DISPLAY.get(p.name, p.name[0])
            for r, c in p.cells():
                grid[r][c] = ch
        for r in range(self.ROWS):
            lines.append(f"{r} │" + " ".join(grid[r]) + " │")
        lines.append("  └──────出口─────┘" if self.is_solved else "  └──────────────┘")
        return "\n".join(lines)

    def to_position_list(self) -> str:
        """列出每枚棋子的位置 (结构化，便于 LLM 解析)"""
        lines = []
        for p in sorted(self.pieces, key=lambda x: (x.shape.value, x.name)):
            lines.append(
                f"  {p.name} ({p.shape.label}) — "
                f"左上角行={p.row},列={p.col}, "
                f"占据格子: {sorted(p.cells())}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_grid_str()


# ── 经典布局 ──

def make_classic_layout() -> State:
    """横刀立马"""
    pieces = [
        Piece("曹操", Shape.BIG_SQUARE,   row=0, col=1),
        Piece("关羽", Shape.HORIZONTAL_2, row=2, col=1),
        Piece("张飞", Shape.VERTICAL_2,   row=0, col=0),
        Piece("赵云", Shape.VERTICAL_2,   row=0, col=3),
        Piece("马超", Shape.VERTICAL_2,   row=0, col=4),
        Piece("黄忠", Shape.VERTICAL_2,   row=2, col=0),
        Piece("兵1", Shape.SMALL_1,       row=2, col=3),
        Piece("兵2", Shape.SMALL_1,       row=2, col=4),
        Piece("兵3", Shape.SMALL_1,       row=3, col=1),
        Piece("兵4", Shape.SMALL_1,       row=3, col=2),
    ]
    state = State(tuple(pieces), depth=0)
    _validate_no_overlap(state)
    return state


def _validate_no_overlap(state: State):
    seen: dict[tuple[int, int], str] = {}
    for p in state.pieces:
        for cell in p.cells():
            if cell in seen:
                raise ValueError(f"重叠! {cell}: '{p.name}' & '{seen[cell]}'\n{state}")
            seen[cell] = p.name
