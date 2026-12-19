"""讲义：第 9 章 四类动作头的推理画像；运行：uv run python ch09_action_head_profiles.py"""
from __future__ import annotations


def action_head_bandwidth_ms(
    params_b: float,
    steps: int,
    bytes_per_param: int = 2,
    bw_gbs: float = 200.0,
) -> dict[str, float]:
    """按带宽下限计算动作头生成一整块 50×7 动作的耗时（ms）与理论最高频率（Hz）。"""
    bytes_gb = params_b * bytes_per_param * steps
    ms = (bytes_gb / bw_gbs) * 1000.0
    return {"bytes_gb": bytes_gb, "ms": ms, "max_hz": 1000.0 / ms}


def main() -> None:
    print("四类动作头生成 50 步×7 DoF 动作块的带宽下限（200 GB/s，BF16）")
    configs = [
        ("① 自回归 256 格 (OpenVLA 7B×350词)", 7.0, 350),
        ("② FAST 压缩自回归 (3B×35词)", 3.0, 35),
        ("③ 并行回归 (OpenVLA-OFT 7B×1次)", 7.0, 1),
        ("④ Flow 动作专家 (π0 0.3B×10步)", 0.3, 10),
    ]
    for name, p, s in configs:
        r = action_head_bandwidth_ms(p, s)
        print(f"  {name:34s} | 读 {r['bytes_gb']:7.1f} GB | {r['ms']:8.1f} ms | {r['max_hz']:6.2f} Hz")


if __name__ == "__main__":
    main()
