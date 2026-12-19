"""讲义：第 22 章 流派对比（一）：自回归 vs Flow；运行：uv run python ch22_paradigm_diff_ar_vs_flow.py"""
from __future__ import annotations


def paradigm_lever_matrix() -> dict[str, dict[str, float]]:
    """量化对照 4 项核心优化在流派 ①（自回归）与流派 ②（Flow 专家）上的典型加速比。"""
    return {
        "kv_freeze": {"ar": 1.0, "flow": 6.48},
        "speculative_decoding": {"ar": 1.91, "flow": 1.0},
        "reflow_distill": {"ar": 1.0, "flow": 2.50},
        "fused_w4a16": {"ar": 3.75, "flow": 1.50},
    }


def main() -> None:
    for k, v in paradigm_lever_matrix().items():
        print(f"  {k:22s} | ① 自回归 {v['ar']:.2f}× | ② Flow 专家 {v['flow']:.2f}×")


if __name__ == "__main__":
    main()
