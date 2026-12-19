"""讲义：第 11 章 扩散 / Flow 动作头加速；运行：uv run python ch11_diffusion_flow_acceleration.py"""
from __future__ import annotations


def ode_acceleration_stack(
    base_steps: int = 10,
    distill_steps: int = 4,
    ms_per_step: float = 3.0,
    teacache_keep_ratio: float = 0.8,
    launch_overhead_ms: float = 3.84,
    graph_launch_ms: float = 0.025,
) -> dict[str, float]:
    """拆解动作专家三连击：Reflow 少步蒸馏 + TeaCache 步间缓存 + 整段 CUDA Graph。"""
    s0 = base_steps * ms_per_step + launch_overhead_ms
    s1 = distill_steps * ms_per_step + launch_overhead_ms
    s2 = distill_steps * ms_per_step * teacache_keep_ratio + launch_overhead_ms
    s3 = distill_steps * ms_per_step * teacache_keep_ratio + graph_launch_ms
    return {
        "baseline_ms": s0,
        "distill_ms": s1,
        "teacache_ms": s2,
        "cuda_graph_ms": s3,
        "total_speedup": s0 / s3,
    }


def main() -> None:
    print("动作专家三连击加速瀑布（10 步 Eager → 4 步 + TeaCache + CUDA Graph）")
    r = ode_acceleration_stack()
    print(
        f"  基线 {r['baseline_ms']:.2f} ms → 4 步蒸馏 {r['distill_ms']:.2f} ms → "
        f"+TeaCache {r['teacache_ms']:.2f} ms → +CUDA Graph {r['cuda_graph_ms']:.2f} ms "
        f"（总提速 {r['total_speedup']:.2f}×）"
    )


if __name__ == "__main__":
    main()
