"""讲义：第 10 章 联合注意力与 KV Cache 冻结；运行：uv run python ch10_kv_freeze_action_expert.py"""
from __future__ import annotations


def kv_freeze_comparison_ms(
    vlm_prefill_ms: float = 48.0,
    action_step_ms: float = 3.0,
    ode_steps: int = 10,
    layers: int = 18,
    kv_heads: int = 1,
    head_dim: int = 256,
    prefix_tokens: int = 800,
    bytes_per_elem: int = 2,
    bw_gbs: float = 200.0,
) -> dict[str, float]:
    """比较“10 步全重算 VLM”与“π0 KV 冻结（VLM 算 1 次，动作专家 10 步只读冻结 KV）”。"""
    no_freeze_ms = ode_steps * (vlm_prefill_ms + action_step_ms)
    kv_bytes_mb = (2 * layers * kv_heads * head_dim * prefix_tokens * bytes_per_elem) / 1e6
    kv_read_10_ms = (ode_steps * kv_bytes_mb / 1e3) / bw_gbs * 1000.0
    freeze_ms = vlm_prefill_ms + ode_steps * action_step_ms + kv_read_10_ms
    return {
        "no_freeze_ms": no_freeze_ms,
        "kv_bytes_mb": kv_bytes_mb,
        "kv_read_10_ms": kv_read_10_ms,
        "freeze_ms": freeze_ms,
        "speedup": no_freeze_ms / freeze_ms,
    }


def main() -> None:
    print("π0 KV Cache 冻结收益（3B VLM + 0.3B 动作专家 × 10 步）")
    r = kv_freeze_comparison_ms()
    print(f"  单步冻结 KV 体积：{r['kv_bytes_mb']:.2f} MB（10 步读取仅 {r['kv_read_10_ms']:.2f} ms）")
    print(f"  不冻结 {r['no_freeze_ms']:.1f} ms → KV 冻结 {r['freeze_ms']:.2f} ms（提速 {r['speedup']:.2f}×）")


if __name__ == "__main__":
    main()
