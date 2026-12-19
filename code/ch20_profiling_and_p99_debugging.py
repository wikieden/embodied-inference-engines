"""讲义：第 20 章 端到端性能剖析与排障；运行：uv run python ch20_profiling_and_p99_debugging.py"""
from __future__ import annotations

import math


def system_overhead_share(
    driver_ms: float = 18.0,
    cpu_pre_ms: float = 10.0,
    gil_gc_ms: float = 22.0,
    extra_sync_ms: float = 15.0,
    model_ms: float = 100.0,
) -> dict[str, float]:
    """拆解端到端延迟中非模型系统开销占比。"""
    sys_ms = driver_ms + cpu_pre_ms + gil_gc_ms + extra_sync_ms
    total_ms = sys_ms + model_ms
    return {"sys_ms": sys_ms, "total_ms": total_ms, "sys_share_pct": sys_ms / total_ms * 100.0}


def snr_db(ref: list[float], test: list[float]) -> float:
    """计算训推激活向量的信噪比 SNR (dB)。"""
    sig = sum(x * x for x in ref)
    noise = sum((a - b) ** 2 for a, b in zip(ref, test))
    return 10.0 * math.log10((sig + 1e-12) / (noise + 1e-12))


def main() -> None:
    r = system_overhead_share()
    print(f"总延迟 {r['total_ms']:.1f} ms，其中非模型系统毛刺 {r['sys_ms']:.1f} ms（占比 {r['sys_share_pct']:.1f}%）")
    print(f"示例健康 SNR = {snr_db([1.0, 2.0, 3.0], [1.001, 2.002, 2.998]):.1f} dB")


if __name__ == "__main__":
    main()
