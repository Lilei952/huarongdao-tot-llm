"""
BFS / ToT 搜索算法 — 华容道适配版
=================================
参考 princeton-nlp/tree-of-thought-llm/src/tot/methods/bfs.py

核心流程 (每步):
  1. Generate  — 生成候选走法 (LLM propose 或 确定性枚举)
  2. Evaluate  — LLM 评估每个候选状态的价值
  3. Select    — 贪心选择 top-k
  4. Backtrack — 深层失败时回到上一步的其他候选

与参考 repo 的关键区别:
  - 华容道用 State 对象而非纯文本字符串作输出
  - 走法生成可选"确定性"模式 (走法是组合问题，无需 LLM)
  - LLM 专注于价值评估 (这与 ToT 核心思想一致)
"""
from __future__ import annotations
import itertools
from functools import partial
from typing import Any

from ..models import gpt, usage_info
from ..game import State, DIRECTIONS
from ..task import HuarongDaoTask, generate_move_descriptions, make_move_state


# ── Generate: 生成候选走法 ──

def get_proposals_llm(task: HuarongDaoTask, x: State, y: str) -> list[str]:
    """
    让 LLM 提议下一步走法 (method_generate='propose')
    y 是走法历史字符串，x 是当前棋盘
    """
    prompt = task.propose_prompt_wrap(x, y)
    outputs = gpt(prompt, n=1, stop=None)
    if not outputs or not outputs[0]:
        return []
    return task.propose_outputs_unwrap(x, outputs[0])


def get_proposals_deterministic(task: HuarongDaoTask, x: State, _y) -> list[str]:
    """
    确定性走法生成 (method_generate='deterministic')
    直接枚举所有合法移动，不需要 LLM。
    """
    return generate_move_descriptions(x)


def get_samples(task: HuarongDaoTask, x: State, y: str,
                n_generate_sample: int, prompt_sample: str = 'standard',
                stop=None) -> list[str]:
    """
    让 LLM 直接给出完整解 (naive run)。
    对应参考 repo 的 get_samples()。
    """
    if prompt_sample == 'standard':
        prompt = task.standard_prompt_wrap(x, y)
    else:
        raise ValueError(f'prompt_sample {prompt_sample} not recognized')
    samples = gpt(prompt, n=n_generate_sample, stop=stop)
    return [y + _ for _ in samples]


# ── Evaluate: LLM 评估状态价值 ──

def get_value_llm(task: HuarongDaoTask, cur_state: State, next_state: State,
                   move_str: str, n_evaluate_sample: int,
                   cache_value: bool = True) -> float:
    """
    LLM 评估走法价值 — 展示走法后的新棋盘让 LLM 判断。
    对应参考 repo 的 get_value()。

    返回数值: 0.001 (impossible) ~ 20+ (sure)
    """
    prompt = task.value_prompt_wrap(next_state, move_str)
    if cache_value and prompt in task.value_cache:
        return task.value_cache[prompt]

    value_outputs = gpt(prompt, n=n_evaluate_sample, stop=None)
    value = task.value_outputs_unwrap(cur_state, move_str, value_outputs)
    if cache_value:
        task.value_cache[prompt] = value
    return value


def get_votes_llm(task: HuarongDaoTask, x: State, ys: list[str],
                  n_evaluate_sample: int) -> list[float]:
    """
    LLM 投票评估多个候选 (method_evaluate='vote')
    对应参考 repo 的 get_votes()。
    """
    vote_prompt = task.vote_prompt_wrap(x, ys)
    vote_outputs = gpt(vote_prompt, n=n_evaluate_sample, stop=None)
    return task.vote_outputs_unwrap(vote_outputs, len(ys))


def get_evaluation_heuristic(task: HuarongDaoTask, x: State, move_str: str) -> float:
    """
    启发式评估 (method_evaluate='heuristic') — 不调用 LLM。
    用于对比和离线测试。

    返回分数 (越高越好)，归一化到 LLM 量级 (0-20)。
    """
    next_state = make_move_state(x, move_str)
    if next_state is None:
        return 0.001

    cao = next_state.caocao
    target_r, target_c = 2, 1
    dist = abs(cao.row - target_r) + abs(cao.col - target_c)

    # 出口路径阻挡
    blockers = 0
    for r in range(cao.row + 2, State.ROWS):
        for c in range(1, 3):
            if next_state.get_piece_at(r, c) is not None:
                blockers += 1

    # 可移动性
    mobility = sum(1 for p in next_state.pieces
                   for dr, dc, _ in DIRECTIONS
                   if next_state.can_move(p, dr, dc))

    # 归一化: 分数越高越好
    raw = 20 - dist * 5 - blockers * 2 + mobility * 0.5
    return max(0.001, raw)


# ── Select: 贪心选择 ──

def greedy_select(ids: list[int], values: list[float],
                  n_select: int) -> list[int]:
    """贪心选择得分最高的 n_select 个"""
    sorted_ids = sorted(ids, key=lambda i: values[i], reverse=True)
    return sorted_ids[:n_select]


# ── 核心 Solve 函数 ──

def solve(state: State,
          task: HuarongDaoTask,
          method_generate: str = 'deterministic',
          method_evaluate: str = 'value',
          method_select: str = 'greedy',
          n_generate_sample: int = 1,
          n_evaluate_sample: int = 1,
          n_select_sample: int = 5,
          max_steps: int = 200,
          backend: str = 'gpt-sonnet-4-6',
          temperature: float = 0.7,
          use_llm: bool = True,
          to_print: bool = True) -> tuple[list[str], dict]:
    """
    ToT BFS 求解器 — 主入口。

    与参考 repo solve() 的对应关系:
      - x (input)  → 初始 State
      - y (output) → 走法描述字符串 (如 "关羽 右")
      - ys          → 每步保留的候选走法列表
      - new_ys      → 当前步生成的新候选走法

    参数:
        state:            初始棋盘
        task:             HuarongDaoTask 实例
        method_generate:  'deterministic' (默认) | 'propose' (LLM 提议)
        method_evaluate:  'value' (LLM评估) | 'vote' (LLM投票) | 'heuristic' (启发式)
        method_select:    'greedy'
        n_generate_sample: LLM 生成采样数
        n_evaluate_sample: LLM 评估采样数
        n_select_sample:  每步保留候选数 (beam width)
        max_steps:        最大探索步数
        backend:          Claude 模型名
        temperature:      LLM 温度
        use_llm:          False = 纯离线 (deterministic + heuristic)
        to_print:         打印中间过程

    返回: (ys, info) — ys 是走法序列, info 含搜索统计
    """
    global _gpt_fn
    _gpt_fn = partial(gpt, model=backend, temperature=temperature)

    # 当前层: (state, trace) 对
    nodes: list[tuple[State, str]] = [(state, '')]
    visited: set[int] = {state.hash_key()}
    infos: list[dict] = []
    llm_calls_start = usage_info(backend).get('api_calls', 0)

    for step in range(max_steps):
        if to_print and step % 5 == 0:
            print(f"\r  ToT 第 {step} 步 | 活跃节点 {len(nodes)} | "
                  f"已探索 {len(visited)}", end="", flush=True)

        # ── 1. GENERATE: 展开每个活跃节点的全部合法走法 ──
        # 每条候选: (move_str, current_state, parent_trace, next_state)
        candidates: list[tuple[str, State, str, State]] = []

        for cur_state, trace in nodes:
            if method_generate == 'propose' and use_llm:
                move_strs = get_proposals_llm(task, cur_state, trace)
                # LLM 提议的走法需要解析并验证
                for ms in move_strs:
                    next_st = make_move_state(cur_state, ms)
                    if next_st is not None:
                        candidates.append((ms, cur_state, trace, next_st))
            else:  # deterministic: 枚举所有合法走法
                for ms in get_proposals_deterministic(task, cur_state, ''):
                    next_st = make_move_state(cur_state, ms)
                    if next_st is not None:
                        candidates.append((ms, cur_state, trace, next_st))

        if not candidates:
            if to_print:
                print(f"\n  ❌ 第 {step} 步无合法走法")
            break

        # 去重: 同一层中相同 hash 的状态只保留最早的
        seen: dict[int, tuple[str, State, str, State]] = {}
        for cand in candidates:
            h = cand[3].hash_key()
            if h not in seen:
                seen[h] = cand
        candidates = list(seen.values())

        # ── 2. EVALUATE: 对每个候选 (move_str, current_state) 评分 ──
        if method_evaluate == 'vote' and use_llm:
            move_strs = [c[0] for c in candidates]
            # 投票需要一个代表性状态 — 用第一个 current_state
            repr_state = candidates[0][1] if candidates else state
            values = get_votes_llm(task, repr_state, move_strs, n_evaluate_sample)
        elif method_evaluate == 'heuristic' or not use_llm:
            values = [get_evaluation_heuristic(task, c[1], c[0])
                      for c in candidates]
        else:  # method_evaluate == 'value' — LLM + heuristic 混合
            # 先启发式快评 (免费)
            h_values = [get_evaluation_heuristic(task, c[1], c[0])
                        for c in candidates]
            # 只对启发式 top-k 调用 LLM (省钱)
            n_llm = min(len(candidates), max(3, n_select_sample * 2))
            if n_llm < len(candidates):
                top_idx = sorted(range(len(candidates)),
                                 key=lambda i: h_values[i], reverse=True)[:n_llm]
            else:
                top_idx = list(range(len(candidates)))
            values = [0.0] * len(candidates)
            for i in top_idx:
                move_str, cur_state, trace, next_state = candidates[i]
                val = get_value_llm(task, cur_state, next_state,
                                    move_str, n_evaluate_sample)
                values[i] = val * 0.7 + h_values[i] * 0.3
            for i in range(len(candidates)):
                if values[i] == 0.0:
                    values[i] = h_values[i]

        # ── 3. SELECT: 贪心选 top-k ──
        ids = list(range(len(candidates)))
        if method_select == 'greedy':
            select_ids = greedy_select(ids, values, n_select_sample)
        else:
            select_ids = ids[:n_select_sample]

        # ── 4. 构建下一层节点 ──
        next_nodes: list[tuple[State, str]] = []
        for i in select_ids:
            move_str, cur_state, trace, next_state = candidates[i]
            h = next_state.hash_key()

            if next_state.is_solved:
                final_trace = trace + move_str + '\n'
                if to_print:
                    print(f"\n  ✅ 第 {next_state.depth} 步找到解!")
                    _print_usage(backend, llm_calls_start)
                return [final_trace], {'steps': infos, 'solved': True,
                                        'depth': next_state.depth,
                                        'states_explored': len(visited)}

            if h not in visited:
                visited.add(h)
                next_nodes.append((next_state, trace + move_str + '\n'))

        if to_print:
            sorted_cands = sorted(zip(
                [c[0] for c in candidates], values), key=lambda x: x[1], reverse=True)
            if step % 5 == 0 or any(s[3].is_solved for s in candidates):
                top_n = sorted_cands[:min(5, len(sorted_cands))]
                print(f"\n  --- 第 {step} 步 top-{len(top_n)} (共{len(candidates)}候选) ---")
                for move, val in top_n:
                    print(f"    {move:20s}  评分: {val:.2f}")

        infos.append({
            'step': step, 'n_candidates': len(candidates),
            'n_selected': len(select_ids),
            'top_values': [values[i] for i in select_ids[:5]],
        })

        nodes = next_nodes
        if not nodes:
            if to_print:
                print(f"\n  ❌ 第 {step} 步后无活跃节点 (所有状态已访问)")
            break

    if to_print:
        _print_usage(backend, llm_calls_start)
    return [], {'steps': infos, 'solved': False,
                'states_explored': len(visited)}


def naive_solve(state: State, task: HuarongDaoTask,
                n_generate_sample: int = 1,
                prompt_sample: str = 'standard',
                backend: str = 'gpt-sonnet-4-6',
                temperature: float = 0.7) -> tuple[list[str], dict]:
    """
    Naive run — 直接让 LLM 给出完整解 (无 ToT 搜索)。
    对应参考 repo 的 naive_solve()。
    """
    x = state
    ys = get_samples(task, x, '', n_generate_sample, prompt_sample, stop=None)
    return ys, {}


def _print_usage(backend: str, start_calls: int):
    info = usage_info(backend)
    print(f"  📊 LLM 用量: {info['api_calls']} 次调用, "
          f"输入 {info['prompt_tokens']} tokens, "
          f"输出 {info['completion_tokens']} tokens, "
          f"预估费用 ${info['estimated_cost_usd']:.4f}")
