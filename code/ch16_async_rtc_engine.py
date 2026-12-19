"""讲义：第 16 章 异步推理与 RTC 引擎；运行：uv run python ch16_async_rtc_engine.py"""
from __future__ import annotations

import math


def async_horizon_budget(
    latency_ms: float = 160.0,
    control_hz: float = 50.0,
    horizon_h: int = 50,
    replan_r: int = 25,
    blend_m: int = 5,
) -> dict[str, float | int]:
    """验证异步视野铁律 H >= d + R + M，并算剩余抗 p99 抖动余量（步数与毫秒）。"""
    d = math.ceil((latency_ms / 1000.0) * control_hz)
    used = d + replan_r + blend_m
    margin_steps = horizon_h - used
    margin_ms = margin_steps * (1000.0 / control_hz)
    return {"d": d, "used": used, "margin_steps": margin_steps, "margin_ms": margin_ms}


def blend_seam_jump(old_val: float = 100.0, new_val: float = 112.0, m: int = 3) -> dict[str, float]:
    """比较硬切与 M 步线性过渡的首步位置跳变（mm）。"""
    hard_jump = abs(new_val - old_val)
    w0 = 1.0 / (m + 1)
    soft_jump = abs(((1.0 - w0) * old_val + w0 * new_val) - old_val)
    return {"hard_jump": hard_jump, "soft_jump": soft_jump, "reduction_pct": (1.0 - soft_jump / hard_jump) * 100.0}


def main() -> None:
    b = async_horizon_budget()
    s = blend_seam_jump()
    print(f"过期 d={b['d']}，已用 {b['used']}/50 步，余量 {b['margin_steps']} 步 ({b['margin_ms']:.0f} ms)")
    print(f"接缝跳变：硬切 {s['hard_jump']:.1f} mm → 平滑首步 {s['soft_jump']:.1f} mm（降 {s['reduction_pct']:.1f}%）")


if __name__ == "__main__":
    main()
