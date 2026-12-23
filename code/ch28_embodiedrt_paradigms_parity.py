"""讲义：第 28 章 EmbodiedRT 门禁；运行：uv run python ch28_embodiedrt_paradigms_parity.py"""
from __future__ import annotations

import math

# (模型, 精度, 实测 SNR dB)，来自 EmbodiedRT v0.1.0 在 Jetson Thor 上的报告
MEASURED = [
    ("GR00T N1.7", "FP8-E4M3", 38.27),
    ("SmolVLA", "FP8-Mixed", 30.01),
    ("π0.5", "FP8 整张量", 17.25),
    ("π0.5", "BF16", 37.54),
    ("Motubrain 2.0", "FP8 整张量", 27.37),
]
# (模型, 重要性采样比 r, 单步 KL)，BF16 推理对 BF16 训练，sigma = 1.0
RL_MEASURED = [("SmolVLA", 1.0029, 5.70e-5), ("GR00T N1.7", 1.0022, 5.58e-5)]


def check_layer_parity(ref: list[float], out: list[float], min_snr_db: float = 30.0) -> tuple[float, float, bool]:
    """返回 (SNR, 余弦, 是否通过)，判据与 ert-parity 相同：SNR ≥ 30 dB 且余弦 ≥ 0.999。"""
    signal = sum(a * a for a in ref)
    noise = sum((a - b) ** 2 for a, b in zip(ref, out))
    if noise == 0:
        return math.inf, 1.0, True
    snr = 10 * math.log10(signal / noise)
    cos = sum(a * b for a, b in zip(ref, out)) / math.sqrt(signal * sum(b * b for b in out))
    return snr, cos, snr >= min_snr_db and cos >= 0.999


def rl_gate(seq_ratio: float, mean_kl: float, rl_kl_threshold: float = 1e-3) -> bool:
    return 0.90 <= seq_ratio <= 1.15 and mean_kl < rl_kl_threshold


def sequence_ratio(steps: int, per_step_dlogp: float) -> float:
    """每步 log prob 只差一点点，乘起来是 exp(T·Δ)。"""
    return math.exp(steps * per_step_dlogp)


def audit_real_models_gate(min_snr_db: float = 30.0, rl_kl_threshold: float = 1e-3) -> dict[str, dict[str, bool]]:
    return {
        "deploy": {f"{m} {p}": snr >= min_snr_db for m, p, snr in MEASURED},
        "rl": {m: rl_gate(r, kl, rl_kl_threshold) for m, r, kl in RL_MEASURED},
    }


def main() -> None:
    gate = audit_real_models_gate()
    for (model, precision, snr), ok in zip(MEASURED, gate["deploy"].values()):
        print(f"{model:<14}{precision:<12}{snr:6.2f} dB → {'放行' if ok else '拦下'}")
    for (model, ratio, kl), ok in zip(RL_MEASURED, gate["rl"].values()):
        print(f"RL {model:<12} r={ratio:.4f} KL={kl:.2e} → {'放行' if ok else '拦下'}")
    for dlogp in (0.002, 0.015):
        r = sequence_ratio(64, dlogp)
        print(f"64 步、每步差 {dlogp} → r={r:.2f}，{'在' if 0.9 <= r <= 1.15 else '超出'}允许范围")


if __name__ == "__main__":
    main()
