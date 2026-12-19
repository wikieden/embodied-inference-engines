"""讲义：第 5 章 多路相机预处理与 ViT 视觉编码引擎；运行：uv run python ch05_vision_encoder_pipeline.py"""
from __future__ import annotations


def camera_pipeline_budget(
    num_cameras: int = 3,
    width: int = 640,
    height: int = 480,
    channels: int = 3,
    target_size: int = 224,
    patch_size: int = 14,
    cpu_per_cam_ms: float = 3.2,
    pcie_gbs: float = 10.0,
    gpu_fused_ms: float = 0.35,
) -> dict[str, float | int]:
    """计算多路相机原始字节数、ViT Token 数，以及 CPU 串行 vs GPU 融合预处理耗时。"""
    raw_mb = (num_cameras * width * height * channels) / 1e6
    tokens_per_cam = (target_size // patch_size) ** 2
    total_tokens = num_cameras * tokens_per_cam
    cpu_total_ms = num_cameras * cpu_per_cam_ms
    h2d_ms = raw_mb / pcie_gbs
    gpu_total_ms = h2d_ms + gpu_fused_ms
    return {
        "raw_mb": raw_mb,
        "tokens_per_cam": tokens_per_cam,
        "total_tokens": total_tokens,
        "cpu_total_ms": cpu_total_ms,
        "h2d_ms": h2d_ms,
        "gpu_total_ms": gpu_total_ms,
        "speedup": cpu_total_ms / gpu_total_ms,
    }


def main() -> None:
    print("第一步 · 3 路 640×480 RGB 相机预处理与 ViT Token 账")
    r = camera_pipeline_budget()
    print(f"  原始帧体积：{r['raw_mb']:.2f} MB | 每路 {r['tokens_per_cam']} Token，3 路合计 {r['total_tokens']} Token")
    print(
        f"  CPU 串行 {r['cpu_total_ms']:.2f} ms → Pinned H2D ({r['h2d_ms']:.2f} ms) + GPU 融合 "
        f"= {r['gpu_total_ms']:.2f} ms（提速 {r['speedup']:.1f}×）"
    )


if __name__ == "__main__":
    main()
