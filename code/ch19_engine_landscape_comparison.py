"""讲义：第 19 章 常用经典开源推理引擎全景；运行：uv run python ch19_engine_landscape_comparison.py"""
from __future__ import annotations


def recommend_engine_stack(hardware: str) -> str:
    """按硬件平台返回推荐的开源推理引擎组合。"""
    mapping = {
        "cloud_gpu": "vLLM / SGLang + FlashInfer + DeepGEMM FP8",
        "jetson_thor": "TensorRT + CUDA Graph + CV-CUDA + FP8 白名单",
        "arm_edge": "ONNX Runtime / ExecuTorch / llama.cpp",
        "apple_silicon": "MLX / mlx-lm",
    }
    return mapping[hardware]


def main() -> None:
    for hw in ("cloud_gpu", "jetson_thor", "arm_edge", "apple_silicon"):
        print(f"  {hw:15s} → {recommend_engine_stack(hw)}")


if __name__ == "__main__":
    main()
