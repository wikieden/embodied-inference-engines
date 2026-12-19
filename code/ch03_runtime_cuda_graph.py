"""讲义：第 3 章 运行时零开销：CUDA Stream、CUDA Graph 与显存池；运行：uv run python ch03_runtime_cuda_graph.py"""
from __future__ import annotations


def cuda_graph_speedup(
    num_kernels: int = 400,
    cpu_launch_us: float = 12.0,
    gpu_exec_us: float = 4.0,
    graph_launch_us: float = 25.0,
) -> dict[str, float]:
    """比较 Eager 逐 Kernel 提交与 CUDA Graph 整图重放的耗时（ms）。"""
    eager_ms = num_kernels * max(cpu_launch_us, gpu_exec_us) / 1000.0
    graph_ms = (graph_launch_us + num_kernels * gpu_exec_us) / 1000.0
    gpu_idle_pct = max(0.0, (cpu_launch_us - gpu_exec_us) / cpu_launch_us * 100.0)
    return {
        "eager_ms": eager_ms,
        "graph_ms": graph_ms,
        "speedup": eager_ms / graph_ms,
        "gpu_idle_pct": gpu_idle_pct,
    }


def multi_stream_overlap_ms(
    num_cameras: int = 3,
    h2d_ms: float = 0.8,
    vit_ms: float = 2.0,
) -> dict[str, float]:
    """比较单流串行与多 CUDA Stream 流水线重叠（拷贝引擎与计算引擎并行）耗时。"""
    serial_ms = num_cameras * (h2d_ms + vit_ms)
    # 理想流水线：首帧 H2D + 连续 N 帧计算（当 vit_ms >= h2d_ms 时后续 H2D 完全藏进计算里）
    overlap_ms = h2d_ms + num_cameras * max(h2d_ms, vit_ms)
    return {
        "serial_ms": serial_ms,
        "overlap_ms": overlap_ms,
        "saved_ms": serial_ms - overlap_ms,
    }


def main() -> None:
    print("第一步 · Kernel Launch 墙与 CUDA Graph 收益（400 个碎核，CPU 12 μs vs GPU 4 μs）")
    r = cuda_graph_speedup()
    print(
        f"  Eager {r['eager_ms']:.2f} ms (GPU 空转 {r['gpu_idle_pct']:.1f}%) → "
        f"CUDA Graph {r['graph_ms']:.3f} ms（提速 {r['speedup']:.2f}×）"
    )

    print("\n第二步 · 3 路相机多 CUDA Stream 重叠（H2D 0.8 ms + ViT 2.0 ms）")
    s = multi_stream_overlap_ms()
    print(f"  串行 {s['serial_ms']:.1f} ms → 多流重叠 {s['overlap_ms']:.1f} ms（省 {s['saved_ms']:.1f} ms）")


if __name__ == "__main__":
    main()
