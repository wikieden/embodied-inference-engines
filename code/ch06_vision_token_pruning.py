"""讲义：第 6 章 视觉 Token 压缩、剪枝与跨帧缓存；运行：uv run python ch06_vision_token_pruning.py"""
from __future__ import annotations


def token_pruning_savings(
    vis_tokens: int = 768,
    txt_tokens: int = 32,
    keep_ratio: float = 0.5,
) -> dict[str, float | int]:
    """计算视觉 Token 保留率 r 下，VLM 线性层（∝ N）与自注意力（∝ N²）的相对算力占比。"""
    orig_total = vis_tokens + txt_tokens
    kept_vis = round(vis_tokens * keep_ratio)
    new_total = kept_vis + txt_tokens
    ratio = new_total / orig_total
    return {
        "orig_total": orig_total,
        "kept_vis": kept_vis,
        "new_total": new_total,
        "linear_pct": ratio * 100.0,
        "attn_pct": (ratio ** 2) * 100.0,
    }


def cross_frame_cache_tokens(vis_tokens: int = 768, static_ratio: float = 0.7) -> dict[str, float | int]:
    """计算跨帧视觉缓存（VLA-Cache）中静止复用与运动重算的 Token 数。"""
    recompute = round(vis_tokens * (1.0 - static_ratio))
    reused = vis_tokens - recompute
    return {
        "reused_tokens": reused,
        "recompute_tokens": recompute,
        "recompute_pct": recompute / vis_tokens * 100.0,
    }


def main() -> None:
    print("第一步 · 视觉 Token 剪枝的线性与二次项收益（768 视觉 + 32 文本，保留 50%）")
    r = token_pruning_savings()
    print(
        f"  总长 {r['orig_total']} → {r['new_total']} Token | "
        f"线性层降为 {r['linear_pct']:.1f}% | 注意力二次项暴降为 {r['attn_pct']:.1f}%"
    )

    print("\n第二步 · 跨帧缓存（70% 桌面背景静止复用）")
    c = cross_frame_cache_tokens()
    print(f"  复用 {c['reused_tokens']} Token，仅重算 {c['recompute_tokens']} Token（{c['recompute_pct']:.1f}%）")


if __name__ == "__main__":
    main()
