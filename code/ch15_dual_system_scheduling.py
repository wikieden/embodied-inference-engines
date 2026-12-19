"""讲义：第 15 章 高低频双系统调度；运行：uv run python ch15_dual_system_scheduling.py"""
from __future__ import annotations


def mps_isolation_latency(
    high_level_ms: float = 200.0,
    low_level_base_ms: float = 25.0,
    low_budget_ms: float = 50.0,
    low_sm_quota: float = 0.4,
    scaling_eff: float = 0.6,
) -> dict[str, float | bool]:
    """对比无隔离抢占与 CUDA MPS 算力配额隔离下的低层最坏控制延迟。"""
    no_iso_ms = high_level_ms + low_level_base_ms
    mps_ms = (low_level_base_ms / low_sm_quota) * scaling_eff
    return {
        "no_iso_ms": no_iso_ms,
        "mps_ms": mps_ms,
        "dropped_frames_no_iso": int((no_iso_ms - low_budget_ms) // low_budget_ms) + 1,
        "mps_meets_budget": mps_ms <= low_budget_ms,
    }


def main() -> None:
    r = mps_isolation_latency()
    print(f"无隔离抢占：{r['no_iso_ms']:.1f} ms（丢 {r['dropped_frames_no_iso']} 帧）| MPS 隔离：{r['mps_ms']:.1f} ms（达标={r['mps_meets_budget']}）")


if __name__ == "__main__":
    main()
