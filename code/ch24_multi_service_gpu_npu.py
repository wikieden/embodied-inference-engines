"""讲义：第 24 章 多服务共存与异构算力（GPU + NPU/DLA）调度规划；运行：uv run python ch24_multi_service_gpu_npu.py"""
from __future__ import annotations


def multi_service_memory_budget_gb(
    num_cuda_procs: int = 8,
    ctx_gb_per_proc: float = 0.7,
    os_base_gb: float = 3.9,
    isaac_ros_gb: float = 10.0,
    groot2_gb: float = 18.0,
    voice_vlm_gb: float = 12.0,
) -> dict[str, float]:
    """计算未治理多进程与 NITROS + 异构卸载后的主 GPU 统一内存占用（GB）。"""
    unmanaged_os_ctx = os_base_gb + num_cuda_procs * ctx_gb_per_proc  # 3.9 + 5.6 = 9.5 GB
    unmanaged_total = unmanaged_os_ctx + isaac_ros_gb + groot2_gb + voice_vlm_gb  # 49.5 GB

    # NITROS 合并进程后仅保留核心 Context（省 5.5 GB）+ 零拷贝省 2.5 GB + ASR/TTS 卸载省 6.0 GB
    opt_os_ctx = 4.0
    opt_isaac = 7.5
    opt_voice_vlm = 6.0
    opt_total = opt_os_ctx + opt_isaac + groot2_gb + opt_voice_vlm  # 35.5 GB
    return {
        "unmanaged_gb": unmanaged_total,
        "optimized_gb": opt_total,
        "saved_gb": unmanaged_total - opt_total,
    }


def cross_chip_bandwidth_mbs(
    raw_cam_fps: float = 30.0,
    raw_frame_mb: float = 2.76,
    pose_hz: float = 30.0,
    pose_bytes: int = 256,
    asr_text_bytes_per_sec: float = 1024.0,
) -> dict[str, float]:
    """对比跨芯片传原始视频流 vs 仅传结构化结果（6D 位姿 + 文本指令）的带宽占用（MB/s）。"""
    raw_mbs = raw_cam_fps * raw_frame_mb
    struct_mbs = (pose_hz * pose_bytes + asr_text_bytes_per_sec) / 1e6
    return {
        "raw_mbs": raw_mbs,
        "struct_mbs": struct_mbs,
        "ratio": raw_mbs / struct_mbs,
    }


def main() -> None:
    print("第一步 · Jetson Thor 多服务共存显存账（Isaac ROS + GR00T 2 + ASR/TTS/VLM）")
    m = multi_service_memory_budget_gb()
    print(f"  未治理 {m['unmanaged_gb']:.1f} GB → NITROS + 卸载后 {m['optimized_gb']:.1f} GB（省下 {m['saved_gb']:.1f} GB）")

    print("\n第二步 · 异构双芯片（主 GPU ↔ 副 NPU/GPU）跨板通信带宽对比")
    b = cross_chip_bandwidth_mbs()
    print(f"  跨板传原始 3 路 30fps RGB：{b['raw_mbs']:.1f} MB/s vs 仅传结构化结果：{b['struct_mbs']:.4f} MB/s（轻 {b['ratio']:.0f}×！）")


if __name__ == "__main__":
    main()
