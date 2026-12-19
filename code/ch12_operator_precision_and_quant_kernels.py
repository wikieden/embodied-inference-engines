"""讲义：第 12 章 算子精度优化与混合精度量化内核；运行：uv run python ch12_operator_precision_and_quant_kernels.py"""
from __future__ import annotations

import math


def quant_kernel_decode_ms(params_b: float = 3.0, bw_gbs: float = 200.0) -> dict[str, float]:
    """比较 FP16、Naive INT8（反量化写回 HBM）、Fused FP8/W8A16 与 Fused W4A16 的单步 Decode 耗时（ms）。"""
    fp16_gb = params_b * 2.0                           # 6.0 GB
    naive_int8_gb = params_b * 1.0 + fp16_gb + fp16_gb  # 读 3 + 写 6 + 读 6 = 15.0 GB
    fused_w8_gb = params_b * 1.0 + 0.05                # 权重 3.0 GB + scale 0.05 GB
    fused_w4_gb = params_b * 0.5 + 0.10                # 权重 1.5 GB + group scale 0.10 GB
    return {
        "fp16_ms": fp16_gb / bw_gbs * 1000.0,
        "naive_int8_ms": naive_int8_gb / bw_gbs * 1000.0,
        "fused_w8_ms": fused_w8_gb / bw_gbs * 1000.0,
        "fused_w4_ms": fused_w4_gb / bw_gbs * 1000.0,
    }


def smoothquant_outlier_demo(
    normal_val: float = 1.2,
    normal_max: float = 2.0,
    outlier_peak: float = 64.0,
    alpha: float = 0.5,
) -> dict[str, float]:
    """量化对比 Per-tensor INT8 在异常值下的相对误差，以及 SmoothQuant 迁徙后的步长缩窄。"""
    raw_step = outlier_peak / 127.0
    raw_q = round(normal_val / raw_step) * raw_step
    raw_rel_err_pct = abs(raw_q - normal_val) / normal_val * 100.0

    # SmoothQuant 缩放因子 s = (outlier_peak^alpha) / (normal_max^(1 - alpha))
    s = (outlier_peak ** alpha) / (normal_max ** (1.0 - alpha))
    smooth_peak = outlier_peak / s
    smooth_step = smooth_peak / 127.0
    smooth_q = round(normal_val / smooth_step) * smooth_step
    smooth_rel_err_pct = abs(smooth_q - normal_val) / normal_val * 100.0
    return {
        "raw_step": raw_step,
        "raw_rel_err_pct": raw_rel_err_pct,
        "scale_s": s,
        "smooth_peak": smooth_peak,
        "smooth_step": smooth_step,
        "smooth_rel_err_pct": smooth_rel_err_pct,
    }


def rmsnorm_fp16_overflow_check(hidden: int = 2048, val: float = 100.0) -> dict[str, float | bool]:
    """验证 RMSNorm 平方和在 FP16（上限 65504）下的溢出与 FP32 累加保护。"""
    fp16_max = 65504.0
    sum_sq = hidden * (val ** 2)
    return {
        "sum_sq": sum_sq,
        "fp16_overflow": sum_sq > fp16_max,
        "fp32_rms": math.sqrt(sum_sq / hidden),
    }


def main() -> None:
    print("第一步 · Naive INT8 vs 寄存器内融合反量化（3B @ 200 GB/s）")
    q = quant_kernel_decode_ms()
    print(
        f"  FP16 {q['fp16_ms']:.2f} ms | Naive INT8 {q['naive_int8_ms']:.2f} ms（慢 2.5×!）| "
        f"Fused W8/FP8 {q['fused_w8_ms']:.2f} ms | Fused W4A16 {q['fused_w4_ms']:.2f} ms"
    )

    print("\n第二步 · 异常值治理（SmoothQuant，正常=1.2，峰值=64.0）")
    s = smoothquant_outlier_demo()
    print(
        f"  平滑前步长 {s['raw_step']:.3f}（相对误差 {s['raw_rel_err_pct']:.1f}%）→ "
        f"SmoothQuant (s={s['scale_s']:.2f}) 步长 {s['smooth_step']:.3f}（相对误差 {s['smooth_rel_err_pct']:.2f}%）"
    )

    print("\n第三步 · RMSNorm FP16 累加溢出验证（D=2048，激活=100）")
    o = rmsnorm_fp16_overflow_check()
    print(f"  平方和 = {o['sum_sq']:.1e}（超过 FP16 上限 65504 → 溢出={o['fp16_overflow']}）；FP32 累加 RMS = {o['fp32_rms']:.1f}")


if __name__ == "__main__":
    main()
