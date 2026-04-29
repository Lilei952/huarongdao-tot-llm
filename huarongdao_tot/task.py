"""
HuarongDaoTask — 华容道 ToT 任务定义
======================================
参考 princeton-nlp/tree-of-thought-llm/src/tot/tasks/game24.py 的接口设计。

Task 是对 ToT 搜索算法暴露的唯一接口:
  - get_input(idx)   → 初始状态
  - test_output(idx, output) → 验证解的正确性
  - *_prompt_wrap()  → 将状态转为 LLM prompt
  - *_outputs_unwrap() → 解析 LLM 返回结果
"""
from __future__ import annotations
import re
from typing import Callable

from .game import State, Piece, Shape, DIRECTIONS, make_classic_layout
from .prompts import (
    standard_prompt, propose_prompt, value_prompt, vote_prompt, check_prompt
)


class HuarongDaoTask:
    """
    Huarong Dao Task — 与参考 repo 的 Game24Task 同构。

    Input (x):  初始棋盘 State
    Output (y): 走法序列字符串 (多行 "棋子名 方向")
    """

    def __init__(self, init_state: State | None = None):
        """
        Args:
            init_state: 初始棋盘，默认使用"横刀立马"布局
        """
        self.init_state = init_state or make_classic_layout()
        self.value_cache: dict[str, float] = {}  # prompt → score
        self.steps = 200        # Huarong Dao 最多探索 200 步
        self.stops = [None] * 200  # 每步的 stop token

    # ── Task 标准接口 ──

    def get_input(self, idx: int = 0) -> State:
        """返回初始状态 (idx 可用于多实例)"""
        return self.init_state

    def test_output(self, idx: int, output: str) -> dict:
        """
        验证 LLM 输出的走法序列是否合法并求解成功。
        返回 {'r': 1} 成功, {'r': 0} 失败。
        """
        state = self.get_input(idx)
        steps = self._parse_steps(output)
        for step_str in steps:
            parsed = self._parse_single_step(state, step_str)
            if parsed is None:
                return {'r': 0, 'reason': f'非法走法: {step_str}'}
            piece, dr, dc, dname = parsed
            if not state.can_move(piece, dr, dc):
                return {'r': 0, 'reason': f'走法被阻挡: {step_str}'}
            state = state.move(piece, dr, dc, dname)
        return {'r': 1 if state.is_solved else 0,
                'final_state': state,
                'steps_executed': len(steps)}

    # ── Prompt Wraps (对应参考 repo 的 *_prompt_wrap) ──

    def standard_prompt_wrap(self, x: State, y: str = "") -> str:
        """直接求解 prompt — 用于 naive run"""
        return standard_prompt.format(
            state=x.to_grid_str(),
            position_list=x.to_position_list(),
        ) + y

    def propose_prompt_wrap(self, x: State, y: str = "") -> str:
        """提议下一步走法 prompt"""
        return propose_prompt.format(
            state=x.to_grid_str(),
            position_list=x.to_position_list(),
            depth=x.depth,
        ) + y

    def value_prompt_wrap(self, x: State, move_str: str) -> str:
        """状态评估 prompt — 展示走法后的棋盘，让 LLM 评估"""
        return value_prompt.format(
            state=x.to_grid_str(),
            move=move_str,
        )

    def vote_prompt_wrap(self, x: State, ys: list[str]) -> str:
        """候选投票 prompt"""
        candidates_str = "\n".join(
            f"候选{i+1}: {y}" for i, y in enumerate(ys)
        )
        return vote_prompt.format(
            state=x.to_grid_str(),
            position_list=x.to_position_list(),
            candidates=candidates_str,
        )

    # ── Output Unwraps (解析 LLM 输出) ──

    @staticmethod
    def value_outputs_unwrap(x: State, y: str, value_outputs: list[str]) -> float:
        """
        将 LLM 的价值评估输出转为数值分数。
        解析格式: "结论: sure" / "结论: likely" / "结论: impossible"
        也兼容 "判断: xxx" 格式。
        参考 game24.py: value_map = {'impossible': 0.001, 'likely': 1, 'sure': 20}
        """
        import re
        value_map = {'impossible': 0.001, 'likely': 1.0, 'sure': 20.0}
        total = 0.0
        for output in value_outputs:
            text = output.lower().strip()
            # 匹配 "结论: sure" / "结论: likely" / "结论: impossible"
            m = re.search(r'(?:结论|判断|judgment)[：:]\s*(sure|likely|impossible)', text)
            if m:
                total += value_map.get(m.group(1), 1.0)
                continue
            # 回退: 全文搜索关键字 (仅在没有结构化回答时)
            for key, val in value_map.items():
                if key in text:
                    total += val
                    break
        return total

    @staticmethod
    def vote_outputs_unwrap(vote_outputs: list[str], n_candidates: int) -> list[float]:
        """
        将 LLM 的投票输出转为分数列表。
        返回长度为 n_candidates 的列表，选中的候选得 1 分，其余 0 分。
        """
        scores = [0.0] * n_candidates
        for output in vote_outputs:
            m = re.search(r'最佳[：:]\s*(\d+)', output)
            if m:
                idx = int(m.group(1)) - 1
                if 0 <= idx < n_candidates:
                    scores[idx] += 1.0
        # 归一化
        total = sum(scores)
        if total > 0:
            scores = [s / total for s in scores]
        return scores

    @staticmethod
    def propose_outputs_unwrap(x: State, propose_output: str) -> list[str]:
        """
        解析 LLM 的提议输出，提取走法字符串列表。
        提取所有形如 "棋子名 方向" 的行 (忽略分析文字)。
        """
        steps = []
        for line in propose_output.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            # 匹配 "棋子名 方向"
            if re.search(r'(曹操|关羽|张飞|赵云|马超|黄忠|兵\d|卒|勇|士)\s*[上下左右]', line):
                # 提取走法部分
                m = re.search(r'(曹操|关羽|张飞|赵云|马超|黄忠|兵\d|卒|勇|士)\s*[上下左右]', line)
                if m:
                    steps.append(m.group())
        return steps

    # ── 辅助方法 ──

    @staticmethod
    def _parse_steps(output: str) -> list[str]:
        """解析走法序列文本，返回走法字符串列表"""
        steps = []
        for line in output.strip().split('\n'):
            line = line.strip()
            # 尝试匹配 "N. 棋子名 方向" 或 "棋子名 方向" 或 "棋子名向方向"
            if re.search(r'(曹操|关羽|张飞|赵云|马超|黄忠|兵\d|卒|勇|士).*[上下左右]', line):
                steps.append(line)
        return steps

    @staticmethod
    def _parse_single_step(state: State, step_str: str) -> tuple[Piece, int, int, str] | None:
        """
        将走法描述字符串解析为 (piece, dr, dc, dname)。
        例如: "关羽 右" → 关羽向右移1格的移动向量
        """
        # 长键优先，避免 "兵" 误匹配 "兵2"
        name_map_list = [
            ('曹操', '曹操'), ('关羽', '关羽'), ('张飞', '张飞'),
            ('赵云', '赵云'), ('马超', '马超'), ('黄忠', '黄忠'),
            ('兵1', '兵1'), ('兵2', '兵2'), ('兵3', '兵3'), ('兵4', '兵4'),
            ('卒', '兵2'), ('勇', '兵3'), ('士', '兵4'), ('兵', '兵1'),
        ]
        dir_map = {'上': (-1, 0, '上'), '下': (1, 0, '下'),
                   '左': (0, -1, '左'), '右': (0, 1, '右')}

        # 提取棋子名
        piece_name = None
        for key, val in name_map_list:
            if key in step_str:
                piece_name = val
                break
        if piece_name is None:
            return None

        # 提取方向
        direction = None
        for key, val in dir_map.items():
            if key in step_str:
                direction = val
                break
        if direction is None:
            return None

        piece = state.get_piece_by_name(piece_name)
        if piece is None:
            return None

        return (piece, direction[0], direction[1], direction[2])

    def execute_deterministic_move(self, state: State, move_str: str) -> State | None:
        """
        执行一个确定性走法 (由 moves_engine 生成，不经过 LLM)。
        返回新状态，如果走法非法则返回 None。
        """
        parsed = self._parse_single_step(state, move_str)
        if parsed is None:
            return None
        piece, dr, dc, dname = parsed
        if not state.can_move(piece, dr, dc):
            return None
        return state.move(piece, dr, dc, dname)


# ── 确定性走法描述生成器 (替代 LLM propose) ──

def generate_move_descriptions(state: State) -> list[str]:
    """
    生成当前状态的所有合法走法描述字符串。
    用于 method_generate='deterministic' 模式 —
    走法生成不需要 LLM，这是组合问题非创意问题。
    """
    moves = []
    display = {
        '曹操': '曹操', '关羽': '关羽', '张飞': '张飞',
        '赵云': '赵云', '马超': '马超', '黄忠': '黄忠',
        '兵1': '兵1', '兵2': '兵2', '兵3': '兵3', '兵4': '兵4',
    }
    for p in state.pieces:
        for dr, dc, dname in DIRECTIONS:
            if state.can_move(p, dr, dc):
                name = display.get(p.name, p.name)
                moves.append(f"{name} {dname}")
    return moves


def make_move_state(state: State, move_str: str) -> State | None:
    """根据走法描述执行一步，返回新状态"""
    task = HuarongDaoTask.__new__(HuarongDaoTask)
    return task.execute_deterministic_move(state, move_str)
