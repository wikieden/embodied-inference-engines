"""讲义：第 13 章 后训练与推理的算子对应关系 & 精度 Badcase 诊所；运行：uv run python ch13_posttrain_infer_mismatch_and_badcases.py"""
from __future__ import annotations

import math


def rl_importance_ratio_drift(seq_len: int = 64, per_step_dlogp: float = 0.015) -> dict[str, float | bool]:
    """计算同权重下，Trainer 与 Rollout 算子差异导致的序列级 Importance Sampling Ratio 漂移。"""
    ratio = math.exp(seq_len * per_step_dlogp)
    return {
        "seq_len": seq_len,
        "per_step_dlogp": per_step_dlogp,
        "ratio": ratio,
        "breaks_ppo_clip": ratio > 1.2,
    }


def closed_loop_action_drift_mm(steps: int = 20, bias_per_step_mm: float = 0.5) -> dict[str, float]:
    """演示动作头单步微小量化偏置在连续闭环执行中的累积位置偏移（mm）。"""
    return {
        "static_err_mm": bias_per_step_mm,
        "cum_err_mm": steps * bias_per_step_mm,
    }


def non_associative_float_demo() -> dict[str, float]:
    """用最小 3 个浮点数演示 (a + b) + c != a + (b + c)，解释 Split-KV / 分块归约差异根源。"""
    a, b, c = 1e16, 1.0, -1e16
    left_first = (a + b) + c   # (1e16 + 1.0) 丢失 1.0 -> 0.0
    right_first = a + (b + c)  # 1e16 + (1.0 - 1e16) -> 0.0; 换 (a + c) + b -> 1.0
    grouped = (a + c) + b
    return {
        "sequential_sum": left_first,
        "reordered_sum": grouped,
        "abs_diff": abs(grouped - left_first),
    }


def main() -> None:
    print("第一步 · 浮点非结合律复现（Split-KV / 分块归约差异的数学根源）")
    f = non_associative_float_demo()
    print(f"  顺序加 (1e16 + 1) - 1e16 = {f['sequential_sum']} | 重排加 (1e16 - 1e16) + 1 = {f['reordered_sum']}（差 {f['abs_diff']}！）")

    print("\n第二步 · RL 后训练 Train–Infer Mismatch 指数放大（T=64 步）")
    for dl in (0.002, 0.015):
        r = rl_importance_ratio_drift(64, dl)
        print(f"  Δlogp={dl:.3f} → ratio={r['ratio']:.2f}（突破 PPO clip 1.20 = {r['breaks_ppo_clip']}）")

    print("\n第三步 · 动作头“低静态 MSE、高闭环抓空”（0.5 mm/步 × 20 步）")
    c = closed_loop_action_drift_mm()
    print(f"  离线单步误差 {c['static_err_mm']:.1f} mm → 20 步累积偏移 {c['cum_err_mm']:.1f} mm")


if __name__ == "__main__":
    main()
