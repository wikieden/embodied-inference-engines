"""讲义：第 18 章 视频世界模型与 WAM 实时推理；运行：uv run python ch18_world_model_realtime_engine.py"""
from __future__ import annotations


def wam_realtime_budget(
    dit_ms: float = 75.0,
    vae_orig_ms: float = 45.0,
    vae_tiled_ms: float = 18.0,
    run_secs: int = 100,
    window_secs: int = 4,
) -> dict[str, float]:
    """计算 WAM 中 Causal VAE 解码占比、分块并行提速，以及全历史 vs 滚动 KV 的注意力算力倍数。"""
    orig_total = dit_ms + vae_orig_ms
    opt_total = dit_ms + vae_tiled_ms
    return {
        "vae_share_pct": vae_orig_ms / orig_total * 100.0,
        "orig_fps": 1000.0 / orig_total,
        "opt_fps": 1000.0 / opt_total,
        "full_vs_rolling_attn_mult": (run_secs / window_secs) ** 2,
    }


def main() -> None:
    r = wam_realtime_budget()
    print(f"VAE 占比 {r['vae_share_pct']:.1f}% | 帧率 {r['orig_fps']:.1f} → {r['opt_fps']:.1f} FPS | 100s 全历史算力 {r['full_vs_rolling_attn_mult']:.0f}×")


if __name__ == "__main__":
    main()
