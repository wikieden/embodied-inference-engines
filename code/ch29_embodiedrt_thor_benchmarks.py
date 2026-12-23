"""讲义：第 29 章 Jetson Thor 实测；运行：uv run python ch29_embodiedrt_thor_benchmarks.py"""
from __future__ import annotations

# 模型 → {引擎: (p50 延迟 ms, 整板功耗 W)}，来自 EmbodiedRT v0.1.0 报告（2026-12-20）
THOR_V010 = {
    "SmolVLA": {"ert": (12.74, 41.1), "trt": (12.75, 61.0)},
    "GR00T N1.7": {"ert": (25.35, 44.0), "trt": (29.43, 70.2)},
    "π0.5": {"ert": (40.08, 47.0), "trt": (56.34, 52.7)},
}


def energy_mj(latency_ms: float, watts: float) -> float:
    return latency_ms * watts


def perf_per_watt(latency_ms: float, watts: float) -> float:
    return 1000.0 / latency_ms / watts


def thor_perf_per_watt_summary() -> dict[str, dict[str, float]]:
    out = {}
    for model, row in THOR_V010.items():
        ert, trt = row["ert"], row["trt"]
        out[model] = {
            "ert_mj": energy_mj(*ert),
            "trt_mj": energy_mj(*trt),
            "energy_saving": 1 - energy_mj(*ert) / energy_mj(*trt),
            "power_saving": 1 - ert[1] / trt[1],
            "perf_per_watt_gain": perf_per_watt(*ert) / perf_per_watt(*trt),
        }
    return out


def amdahl_ms(latency_ms: float, bound_fraction: float, speedup: float) -> float:
    """只有占比 bound_fraction 的那部分变快。"""
    return latency_ms * ((1 - bound_fraction) + bound_fraction / speedup)


def main() -> None:
    for model, r in thor_perf_per_watt_summary().items():
        print(
            f"{model:<11} {r['ert_mj']:6.0f} vs {r['trt_mj']:6.0f} mJ | 能耗低 {r['energy_saving']:.0%}"
            f"（其中功率低 {r['power_saving']:.0%}）| 每瓦频率 {r['perf_per_watt_gain']:.2f}×"
        )
    print(f"GR00T 带宽受限段占 75%、权重再减半的理论延迟：{amdahl_ms(25.35, 0.75, 2):.1f} ms")


if __name__ == "__main__":
    main()
