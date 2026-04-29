#!/usr/bin/env python3
"""
华容道 ToT 求解器 — CLI 入口
============================
参考 princeton-nlp/tree-of-thought-llm/run.py 的 CLI 设计。

用法:
  # LLM 提议走法 + LLM 评估 (纯 ToT)
  python3 run.py --method_generate propose --method_evaluate value
"""

import argparse
import os
import sys
import time

from huarongdao_tot.game import make_classic_layout
from huarongdao_tot.task import HuarongDaoTask
from huarongdao_tot.methods.bfs import solve, naive_solve
from huarongdao_tot.models import usage_info

def parse_args():
    p = argparse.ArgumentParser(
        description="华容道 Tree of Thoughts 求解器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python3 run.py --offline
  python3 run.py --method_evaluate value --n_select_sample 5
  python3 run.py --method_generate propose --method_evaluate value
  python3 run.py --naive_run
        """,
    )

    # ── LLM 配置 ──
    from huarongdao_tot.models import DEFAULT_MODEL, AVAILABLE_MODELS
    p.add_argument('--backend', type=str, default=DEFAULT_MODEL,
                   choices=AVAILABLE_MODELS,
                   help=f'模型 (默认: {DEFAULT_MODEL})')
    p.add_argument('--api_key', type=str, default='',
                   help='DeepSeek API Key (也可用环境变量 DEEPSEEK_API_KEY)')
    p.add_argument('--temperature', type=float, default=0.7,
                   help='LLM 温度 (默认: 0.7)')

    # ── ToT 方法配置 ──
    p.add_argument('--method_generate', type=str, default='deterministic',
                   choices=['deterministic', 'propose'],
                   help='走法生成方式 (默认: deterministic=枚举合法走法, '
                        'propose=LLM提议)')
    p.add_argument('--method_evaluate', type=str, default='value',
                   choices=['value', 'vote', 'heuristic'],
                   help='评估方式 (默认: value=LLM评分, '
                        'vote=LLM投票, heuristic=启发式)')
    p.add_argument('--method_select', type=str, default='greedy',
                   choices=['greedy'],
                   help='选择策略 (默认: greedy=贪心top-k)')

    # ── 搜索参数 ──
    p.add_argument('--n_generate_sample', type=int, default=1,
                   help='生成时的 LLM 采样数')
    p.add_argument('--n_evaluate_sample', type=int, default=1,
                   help='评估时的 LLM 采样数')
    p.add_argument('--n_select_sample', type=int, default=5,
                   help='每步保留的候选数 (beam width)')
    p.add_argument('--max_steps', type=int, default=200,
                   help='最大探索步数')

    # ── 运行模式 ──
    p.add_argument('--offline', action='store_true',
                   help='完全离线模式 (deterministic + heuristic, 不调LLM)')
    p.add_argument('--naive_run', action='store_true',
                   help='Naive 模式: 直接让 LLM 一次给出完整解 (无搜索)')

    return p.parse_args()


def main():
    args = parse_args()
    print(args)
    print()

    # 检查 API key
    if not args.offline:
        api_key = os.getenv("ANTHROPIC_API_KEY", "sk-...")
        if not api_key:
            print("⚠️  未设置 ANTHROPIC_API_KEY，自动切换到离线模式。")
            print("   设置方法: export ANTHROPIC_API_KEY='sk-ant-...'")
            args.offline = True

    # 初始化
    init_state = make_classic_layout()
    task = HuarongDaoTask(init_state)

    print("🀄 华容道 Tree of Thoughts 求解器")
    print(f"   走法生成: {args.method_generate}")
    print(f"   状态评估: {args.method_evaluate}")
    print(f"   选择策略: {args.method_select} (k={args.n_select_sample})")
    print(f"   LLM: {'离线启发式' if args.offline else args.backend}")
    print()
    print("初始棋盘:")
    print(init_state)

    t0 = time.time()

    # ── 执行 ──
    if args.naive_run:
        print("\n📝 Naive Run: LLM 直接生成完整解...")
        ys, info = naive_solve(
            init_state, task,
            n_generate_sample=args.n_generate_sample,
            backend=args.backend,
            temperature=args.temperature,
        )
        print(f"\n生成的解:\n{ys}")
        # 验证
        for i, y in enumerate(ys):
            result = task.test_output(0, y)
            print(f"  解 {i}: {'✅ 合法' if result['r'] else '❌ ' + result.get('reason', '')}")
    else:
        use_llm = not args.offline
        ys, info = solve(
            init_state, task,
            method_generate=args.method_generate,
            method_evaluate=args.method_evaluate,
            method_select=args.method_select,
            n_generate_sample=args.n_generate_sample,
            n_evaluate_sample=args.n_evaluate_sample,
            n_select_sample=args.n_select_sample,
            max_steps=args.max_steps,
            backend=args.backend,
            temperature=args.temperature,
            use_llm=use_llm,
            to_print=True,
        )

    elapsed = time.time() - t0

    # ── 结果 ──
    print(f"\n{'='*60}")
    print(f"⏱  耗时: {elapsed:.1f}s")
    if info.get('solved'):
        print(f"✅ 求解成功! 步数: {info.get('depth', '?' )}")
        print(f"   探索状态数: {info.get('states_explored', '?')}")
        if ys:
            print(f"\n走法序列 ({len(ys[0].strip().split(chr(10)))} 步):")
            print(ys[0][:500])
    else:
        print(f"❌ 未找到解。探索了 {info.get('states_explored', '?')} 个状态。")

    if not args.offline:
        usage = usage_info(args.backend)
        print(f"\n📊 LLM 用量统计:")
        print(f"   API 调用次数: {usage['api_calls']}")
        print(f"   输入 tokens:  {usage['prompt_tokens']:,}")
        print(f"   输出 tokens:  {usage['completion_tokens']:,}")
        print(f"   估算费用:     ${usage['estimated_cost_usd']:.4f}")


if __name__ == '__main__':
    main()
