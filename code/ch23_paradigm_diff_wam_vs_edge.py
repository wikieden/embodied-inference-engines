"""讲义：第 23 章 流派对比（二）：WAM vs 端侧小模型；运行：uv run python ch23_paradigm_diff_wam_vs_edge.py"""
from __future__ import annotations


def edge_small_model_overhead(
    model_ms: float = 6.0,
    cpu_pre_ms: float = 9.6,
    launch_wall_ms: float = 4.8,
) -> dict[str, float]:
    """计算未优化端侧小模型中，系统开销（预处理 + 发令墙）占总延迟的比例。"""
    sys_ms = cpu_pre_ms + launch_wall_ms
    total_ms = model_ms + sys_ms
    return {
        "total_ms": total_ms,
        "sys_ms": sys_ms,
        "sys_share_pct": sys_ms / total_ms * 100.0,
        "speedup_if_sys_cut_to_1ms": total_ms / (model_ms + 1.0),
    }


def main() -> None:
    r = edge_small_model_overhead()
    print(
        f"端侧小模型总耗时 {r['total_ms']:.1f} ms（系统开销 {r['sys_ms']:.1f} ms 占 {r['sys_share_pct']:.1f}%），"
        f"清掉系统开销即提速 {r['speedup_if_sys_cut_to_1ms']:.2f}×"
    )


if __name__ == "__main__":
    main()
