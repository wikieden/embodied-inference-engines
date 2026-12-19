"""讲义：第 17 章 端云协同推理架构；运行：uv run python ch17_cloud_edge_engine.py"""
from __future__ import annotations


def cloud_edge_routes() -> dict[str, dict[str, float]]:
    """对比公有云 Split VLA、局域网 Edge Server 与全端侧兜底小模型的均值与 p99 延迟（ms）。"""
    return {
        "public_cloud": {"mean_ms": 160.0 + 70.0 + 20.0, "p99_ms": 900.0},
        "lan_edge": {"mean_ms": 35.0 + 3.0 + 20.0, "p99_ms": 75.0},
        "on_device": {"mean_ms": 85.0 + 0.0 + 20.0, "p99_ms": 115.0},
    }


def main() -> None:
    for k, v in cloud_edge_routes().items():
        print(f"  {k:14s} | 均值 {v['mean_ms']:5.1f} ms | p99 {v['p99_ms']:5.1f} ms")


if __name__ == "__main__":
    main()
