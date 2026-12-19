"""讲义：第 8 章 多模态特征解耦：Encoder-Prefill-Decode（EPD）分离架构；运行：uv run python ch08_epd_disaggregation.py"""
from __future__ import annotations


def epd_vs_coupled_two_requests(
    e_ms: float = 12.0,
    p_ms: float = 40.0,
    d_ms: float = 28.0,
    transfer_ms: float = 0.5,
) -> dict[str, float]:
    """比较单卡耦合部署与 EPD 分离架构在 2 个同时到达请求下的完成时间与节点配比。"""
    single_ms = e_ms + p_ms + d_ms
    coupled_req2_done = 2.0 * single_ms
    # EPD: E1(0..e) -> transfer -> P1+D1(e+t .. e+t+p+d); E2(e..2e) 提前编完，P2+D2 紧接 P1+D1
    epd_req2_done = e_ms + transfer_ms + 2.0 * (p_ms + d_ms)
    pd_to_e_ratio = (p_ms + d_ms) / e_ms
    return {
        "coupled_req2_ms": coupled_req2_done,
        "epd_req2_ms": epd_req2_done,
        "saved_ms": coupled_req2_done - epd_req2_done,
        "pd_to_e_ratio": pd_to_e_ratio,
    }


def transfer_payload_mb(
    vis_tokens: int = 768,
    hidden: int = 2048,
    bytes_per_elem: int = 2,
    kv_layers: int = 28,
    kv_heads: int = 4,
    head_dim: int = 128,
    kv_seq: int = 800,
) -> dict[str, float]:
    """对比传 ViT Embedding 与传 3B VLM 全量 KV Cache 的跨节点传输体积（MB）。"""
    emb_mb = (vis_tokens * hidden * bytes_per_elem) / 1e6
    # K + V = 2 份
    kv_mb = (2 * kv_layers * kv_heads * head_dim * kv_seq * bytes_per_elem) / 1e6
    return {
        "emb_mb": emb_mb,
        "kv_mb": kv_mb,
        "ratio": kv_mb / emb_mb,
    }


def main() -> None:
    print("第一步 · 耦合 vs EPD 分离（E=12 ms, P=40 ms, D=28 ms, 传输=0.5 ms）")
    r = epd_vs_coupled_two_requests()
    print(
        f"  双请求完成：耦合 {r['coupled_req2_ms']:.1f} ms → EPD {r['epd_req2_ms']:.1f} ms "
        f"| 建议节点配比 E : P/D = 1 : {r['pd_to_e_ratio']:.1f}"
    )

    print("\n第二步 · 跨节点传输体积对比（ViT Embedding vs 全量 KV Cache）")
    t = transfer_payload_mb()
    print(f"  ViT Embedding {t['emb_mb']:.2f} MB vs 全量 KV Cache {t['kv_mb']:.2f} MB（轻 {t['ratio']:.1f}×）")


if __name__ == "__main__":
    main()
