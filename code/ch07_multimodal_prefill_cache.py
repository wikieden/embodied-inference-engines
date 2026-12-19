"""讲义：第 7 章 多模态前缀融合与 VLM Prefill 优化；运行：uv run python ch07_multimodal_prefill_cache.py"""
from __future__ import annotations


def prefix_cache_hit_rate(
    static_prompt_tokens: int = 200,
    static_prior_tokens: int = 256,
    dynamic_image_tokens: int = 512,
    dynamic_first: bool = False,
) -> dict[str, float | int]:
    """对比“动态图在前”与“静态前缀在前”的多模态 Prefix Cache 命中率。"""
    total = static_prompt_tokens + static_prior_tokens + dynamic_image_tokens
    if dynamic_first:
        hit = 0
    else:
        hit = static_prompt_tokens + static_prior_tokens
    recompute = total - hit
    return {
        "total_tokens": total,
        "hit_tokens": hit,
        "recompute_tokens": recompute,
        "hit_pct": hit / total * 100.0,
    }


def main() -> None:
    print("第一步 · 多模态 Prefix Caching 排布对比（200 指令 + 256 先验 + 512 动态帧 = 968）")
    bad = prefix_cache_hit_rate(dynamic_first=True)
    good = prefix_cache_hit_rate(dynamic_first=False)
    print(f"  错误排布（动态图在前）：命中 {bad['hit_tokens']} Token（{bad['hit_pct']:.1f}%）")
    print(
        f"  正确排布（静态在前）：命中 {good['hit_tokens']} Token（{good['hit_pct']:.1f}%），"
        f"每帧只需算 {good['recompute_tokens']} Token"
    )


if __name__ == "__main__":
    main()
