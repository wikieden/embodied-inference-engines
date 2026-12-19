"""讲义：第 14 章 投机解码与并行解码在具身模型上的实操；运行：uv run python ch14_speculative_and_parallel_decoding.py"""
from __future__ import annotations


def speculative_decoding_speedup(
    gamma: int = 4,
    alpha: float = 0.75,
    draft_cost_ratio: float = 0.15,
) -> dict[str, float]:
    """Leviathan / Chen 投机解码期望接受 Token 数与严格无损净加速比。"""
    exp_accepted = (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)
    round_cost = gamma * draft_cost_ratio + 1.0
    speedup = exp_accepted / round_cost
    return {
        "exp_accepted": exp_accepted,
        "round_cost": round_cost,
        "speedup": speedup,
    }


def main() -> None:
    print("投机解码严格无损加速比（γ=4, c=0.15, α=75%）")
    r = speculative_decoding_speedup()
    print(
        f"  每轮期望接受 {r['exp_accepted']:.2f} 词 | 单轮耗时 {r['round_cost']:.2f} 步 | "
        f"无损净提速 {r['speedup']:.2f}×"
    )


if __name__ == "__main__":
    main()
