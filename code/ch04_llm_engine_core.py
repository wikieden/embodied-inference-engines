"""讲义：第 4 章 LLM 引擎核心解剖：PagedAttention、Continuous Batching 与 RadixAttention；运行：uv run python ch04_llm_engine_core.py"""
from __future__ import annotations

import math


def paged_vs_contiguous_waste(
    actual_tokens: int = 520,
    max_len: int = 2048,
    block_size: int = 16,
) -> dict[str, float | int]:
    """对比传统按 max_len 连续预分配与 PagedAttention 分页块表的显存浪费率。"""
    contig_waste_pct = (max_len - actual_tokens) / max_len * 100.0
    num_blocks = math.ceil(actual_tokens / block_size)
    paged_slots = num_blocks * block_size
    paged_waste_pct = (paged_slots - actual_tokens) / paged_slots * 100.0
    return {
        "contig_waste_pct": contig_waste_pct,
        "num_blocks": num_blocks,
        "paged_slots": paged_slots,
        "paged_waste_pct": paged_waste_pct,
    }


def radix_prefix_savings(shared_prefix: int = 600, new_tokens: int = 200) -> dict[str, float | int]:
    """计算 RadixAttention 命中共享前缀后省下的 Prefill 计算比例。"""
    total = shared_prefix + new_tokens
    saved_pct = shared_prefix / total * 100.0
    speedup = total / new_tokens
    return {
        "total_tokens": total,
        "compute_tokens": new_tokens,
        "saved_pct": saved_pct,
        "speedup": speedup,
    }


def main() -> None:
    print("第一步 · PagedAttention 分页块表碎片账（实际 520 Token，max_len=2048，block=16）")
    p = paged_vs_contiguous_waste()
    print(
        f"  传统连续预分配浪费 {p['contig_waste_pct']:.1f}% | "
        f"Paged ({p['num_blocks']} 块 = {p['paged_slots']} 槽) 浪费仅 {p['paged_waste_pct']:.1f}%"
    )

    print("\n第二步 · RadixAttention 前缀复用（600 固定前缀 + 200 新增观测）")
    r = radix_prefix_savings()
    print(f"  总 {r['total_tokens']} Token 只需算 {r['compute_tokens']} → 省 {r['saved_pct']:.1f}% ({r['speedup']:.1f}×)")


if __name__ == "__main__":
    main()
