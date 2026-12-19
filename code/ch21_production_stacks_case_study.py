"""讲义：第 21 章 真实工业栈解剖；运行：uv run python ch21_production_stacks_case_study.py"""
from __future__ import annotations


def production_stack_summary() -> list[dict[str, float | str]]:
    """汇总三大真实工业具身栈的实测中位延迟与核心加速技术。"""
    return [
        {"stack": "openpi (RTX 4090)", "latency_ms": 73.0, "tech": "JAX/XLA JIT + WebSocket"},
        {"stack": "GR00T 2 Turbo (Thor)", "latency_ms": 123.97, "tech": "TRT + CUDA Graph + FP8 + Prefetch"},
        {"stack": "LeRobot Async", "latency_ms": 95.0, "tech": "PyTorch + gRPC + RTC"},
    ]


def main() -> None:
    for s in production_stack_summary():
        print(f"  {s['stack']:22s} | {s['latency_ms']:6.2f} ms | {s['tech']}")


if __name__ == "__main__":
    main()
