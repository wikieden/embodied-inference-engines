"""讲义：第 1 章 为什么具身与多模态需要专门的推理引擎；运行：uv run python ch01_why_multimodal_engine.py"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class StageSpec:
    name: str
    params_b: float        # 权重参数量（十亿，B）
    tokens: int            # 单步处理的 token 数
    steps: int             # 循环步数（ViT/Prefill 为 1，Flow 动作专家为 10）
    bytes_per_param: int = 2  # BF16 / FP16 = 2 bytes


def stage_lower_bounds_ms(
    spec: StageSpec,
    effective_tflops: float = 100.0,
    effective_bw_gbs: float = 200.0,
) -> dict[str, float | str]:
    """用屋顶线（Roofline）公式算单个子图的算力下限与访存下限（毫秒）。

    - 近似线性层 FLOPs ≈ 2 * N_params * N_tokens * steps
    - 近似权重读取 Bytes ≈ N_params * bytes_per_param * steps（每步都要重读权重）
    """
    flops = 2.0 * (spec.params_b * 1e9) * spec.tokens * spec.steps
    bytes_read = (spec.params_b * 1e9) * spec.bytes_per_param * spec.steps
    t_compute_ms = (flops / (effective_tflops * 1e12)) * 1e3
    t_memory_ms = (bytes_read / (effective_bw_gbs * 1e9)) * 1e3
    t_bound_ms = max(t_compute_ms, t_memory_ms)
    bottleneck = "compute" if t_compute_ms >= t_memory_ms else "memory"
    return {
        "name": spec.name,
        "flops_g": flops / 1e9,
        "bytes_gb": bytes_read / 1e9,
        "t_compute_ms": t_compute_ms,
        "t_memory_ms": t_memory_ms,
        "t_bound_ms": t_bound_ms,
        "bottleneck": bottleneck,
    }


def expired_steps(latency_ms: float, control_hz: float = 50.0) -> int:
    """给定端到端延迟（ms）与控制频率（Hz），算到达时已经过期的控制步数 d = ceil(L * f)。"""
    return math.ceil((latency_ms / 1000.0) * control_hz)


def analyze_groot2_waterfall(latencies_ms: list[tuple[str, float]]) -> list[dict[str, float | str]]:
    """按 GR00T 2 白皮书 Fig. 19（L1424–L1437）的逐层延迟，算每一步省下的毫秒与占总降幅比例。"""
    baseline = latencies_ms[0][1]
    final = latencies_ms[-1][1]
    total_saved = baseline - final
    rows: list[dict[str, float | str]] = []
    for i, (stage, ms) in enumerate(latencies_ms):
        saved = 0.0 if i == 0 else latencies_ms[i - 1][1] - ms
        share_pct = 0.0 if i == 0 else (saved / total_saved) * 100.0
        rows.append(
            {
                "stage": stage,
                "ms": ms,
                "saved_ms": saved,
                "share_pct": share_pct,
                "cum_speedup": baseline / ms,
            }
        )
    return rows


def main() -> None:
    print("第一步 · 具身 VLA 三段异构子图的屋顶线下限（简化芯片：100 TFLOPS / 200 GB/s）")
    stages = [
        StageSpec("① ViT 视觉编码 (3×256)", params_b=0.4, tokens=768, steps=1),
        StageSpec("② VLM Prefill (800 tok)", params_b=3.0, tokens=800, steps=1),
        StageSpec("③ Action Expert (×10步)", params_b=0.3, tokens=50, steps=10),
    ]
    total_ms = 0.0
    for s in stages:
        r = stage_lower_bounds_ms(s)
        total_ms += float(r["t_bound_ms"])
        print(
            f"  {r['name']:24s} | 算力 {r['t_compute_ms']:5.2f} ms | "
            f"访存 {r['t_memory_ms']:5.2f} ms | 下限 {r['t_bound_ms']:5.2f} ms ({r['bottleneck']})"
        )
    print(f"  三段理论下限合计：{total_ms:.2f} ms（理论最高 {1000.0 / total_ms:.2f} Hz）")

    print("\n第二步 · 均值 vs p99 延迟下的过期步数（50 Hz 控制，Δt = 20 ms）")
    for label, lat in [("均值延迟", 120.0), ("p99 尾延迟", 380.0)]:
        d = expired_steps(lat, control_hz=50.0)
        print(f"  {label} {lat:5.1f} ms → 过期步数 d = {d} 步")

    print("\n第三步 · GR00T 2 Turbo 逐层优化瀑布（Jetson Thor 120 W，白皮书 Fig. 19）")
    thor_data = [
        ("Baseline (Eager BF16)", 720.41),
        ("+ Runtime optimizations", 614.53),
        ("+ TensorRT base recipe", 256.12),
        ("+ CUDA graph replay", 254.00),
        ("+ FP8 mixed precision", 182.22),
        ("+ Denoising-step tuning", 123.97),
    ]
    for row in analyze_groot2_waterfall(thor_data):
        print(
            f"  {row['stage']:26s} | {row['ms']:6.2f} ms | "
            f"本步省 {row['saved_ms']:6.2f} ms ({row['share_pct']:5.1f}%) | 累计 {row['cum_speedup']:.2f}×"
        )


if __name__ == "__main__":
    main()
