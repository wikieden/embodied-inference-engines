"""讲义：第 2 章 计算图 IR 与图优化；运行：uv run python ch02_graph_ir_and_fusion.py"""
from __future__ import annotations


def fusion_hbm_bytes_mb(
    batch: int = 1,
    seq_len: int = 800,
    hidden: int = 2048,
    bytes_per_elem: int = 2,
) -> dict[str, float]:
    """比较 Add -> RMSNorm -> SiLU 融合前后的 HBM 总搬运量（MB，十进制 1e6）。"""
    tensor_mb = (batch * seq_len * hidden * bytes_per_elem) / 1e6
    # 未融合：Add(读x,r写y1=3) + RMSNorm(读y1写y2=2) + SiLU(读y2写y3=2) = 7 次
    unfused_mb = 7.0 * tensor_mb
    # 融合后：读x,r写y3 = 3 次
    fused_mb = 3.0 * tensor_mb
    saved_pct = (unfused_mb - fused_mb) / unfused_mb * 100.0
    speedup = unfused_mb / fused_mb
    return {
        "tensor_mb": tensor_mb,
        "unfused_mb": unfused_mb,
        "fused_mb": fused_mb,
        "saved_pct": saved_pct,
        "bw_speedup": speedup,
    }


def shape_bucket_waste(actual_tokens: int, buckets: list[int]) -> dict[str, float | int]:
    """把动态长度向上对齐到静态分桶，计算补零浪费比例。"""
    bucket = next(b for b in sorted(buckets) if b >= actual_tokens)
    waste_pct = (bucket - actual_tokens) / bucket * 100.0
    return {"actual": actual_tokens, "bucket": bucket, "waste_pct": waste_pct}


def main() -> None:
    print("第一步 · 算子融合 HBM 访存账（[1, 800, 2048] BF16）")
    r = fusion_hbm_bytes_mb()
    print(
        f"  单张量 {r['tensor_mb']:.4f} MB | 未融合 {r['unfused_mb']:.2f} MB | "
        f"融合后 {r['fused_mb']:.2f} MB | 省 {r['saved_pct']:.1f}% ({r['bw_speedup']:.2f}×)"
    )

    print("\n第二步 · 静态图分桶浪费比例（buckets=[256, 512, 768, 1024]）")
    b = shape_bucket_waste(600, [256, 512, 768, 1024])
    print(f"  输入 N={b['actual']} → 落入分桶 {b['bucket']}，补零浪费 {b['waste_pct']:.1f}%")


if __name__ == "__main__":
    main()
