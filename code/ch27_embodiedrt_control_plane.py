"""讲义：第 27 章 EmbodiedRT 控制面；运行：uv run python ch27_embodiedrt_control_plane.py"""
from __future__ import annotations

import math

NORMAL, FALLBACK, STOP = "CloudEdgeNormal", "LocalFallback", "SafeDampedStop"


def colocation_and_async_metrics(
    iso_p99_ms: float = 14.34, coloc_p99_ms: float = 14.57, slo: float = 0.10
) -> dict[str, float | bool]:
    """由 v0.1.0 报告里的原始毫秒数算出讲义引用的比值。"""
    jitter = (coloc_p99_ms - iso_p99_ms) / iso_p99_ms
    return {
        "p99_jitter": jitter,
        "within_slo": jitter < slo,
        "smolvla_async_speedup": 42.0 / 12.79,
        "pi05_async_speedup": 63.5 / 40.13,
        "act_budget_used": 0.41 / 10.0,
    }


def horizon_slack(horizon: int, latency_ms: float, hz: float, replan: int, blend: int) -> int:
    """H − (d + R + M)：小于 0 说明动作会断档。"""
    return horizon - (math.ceil(latency_ms / 1000 * hz) + replan + blend)


class MiniRtcQueue:
    """MultiDofRtcQueue 的单自由度 Python 版，规则与 v0.1.0 一致。"""

    def __init__(self, blend: int = 5, watchdog_ms: float = 300.0, damping: float = 0.9):
        self.blend, self.watchdog_ms, self.damping = blend, watchdog_ms, damping
        self.queue: list[float] = []
        self.state, self.last_action = NORMAL, 0.0
        self.last_primary_ms = self.last_fallback_ms = 0.0

    def _ingest(self, chunk: list[float], delay: int) -> None:
        fresh = chunk[delay:]
        m = min(self.blend, len(self.queue), len(fresh))
        for k in range(m):
            w = (k + 1) / (m + 1)
            fresh[k] = (1 - w) * self.queue[k] + w * fresh[k]
        self.queue = fresh

    def push_primary(self, chunk: list[float], delay: int, now_ms: float) -> None:
        self._ingest(chunk, delay)
        self.last_primary_ms = self.last_fallback_ms = now_ms
        self.state = NORMAL

    def push_fallback(self, chunk: list[float], delay: int, now_ms: float) -> None:
        self._ingest(chunk, delay)
        self.last_fallback_ms = now_ms

    def pop(self, now_ms: float) -> tuple[str, float]:
        if now_ms - self.last_primary_ms > self.watchdog_ms:
            if self.queue and now_ms - self.last_fallback_ms <= self.watchdog_ms:
                self.state = FALLBACK
            elif self.queue and self.state == NORMAL:  # 第一次超时：先用队列里剩下的动作
                self.state, self.last_fallback_ms = FALLBACK, now_ms
            else:
                self.state = STOP
        if self.state == STOP or not self.queue:
            self.state = STOP
            self.last_action *= self.damping  # 逐拍衰减，不突然归零
        else:
            self.last_action = self.queue.pop(0)
        return self.state, self.last_action


def outage_timeline(fallback_until_ms: float = 1100.0, ticks: int = 100) -> list[tuple[float, str, float]]:
    """主链路每 200 ms 更新一次，400 ms 起断开；兜底每 100 ms 更新，到 fallback_until_ms 也停。"""
    rtc, out = MiniRtcQueue(), []
    for i in range(ticks):
        now = i * 20.0
        if now < 400 and now % 200 == 0:
            rtc.push_primary([0.6] * 50, 0, now)
        elif rtc.state == FALLBACK and now < fallback_until_ms and now % 100 == 0:
            rtc.push_fallback([0.45] * 50, 0, now)
        out.append((now, *rtc.pop(now)))
    return out


def main() -> None:
    m = colocation_and_async_metrics()
    print(f"混部 p99 变化：{m['p99_jitter']:+.1%}，在 10% 目标内：{m['within_slo']}")
    print(f"异步单步：SmolVLA {m['smolvla_async_speedup']:.2f}×，π0.5 {m['pi05_async_speedup']:.2f}×")
    print(f"H=50, 40 ms, R=10, M=5 的余量：{horizon_slack(50, 40, 50, 10, 5)} 步")
    prev = None
    for now, state, action in outage_timeline():
        if state != prev:
            print(f"{now:>6.0f} ms → {state:<15} 动作={action:.3f}")
            prev = state


if __name__ == "__main__":
    main()
