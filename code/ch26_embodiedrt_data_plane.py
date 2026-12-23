"""讲义：第 26 章 EmbodiedRT 数据面；运行：uv run python ch26_embodiedrt_data_plane.py

用合成数据比较三种 8 位量化：整张量 INT8、整张量 FP8-E4M3、每 32 个一组的 MXFP8。
SNR 只统计普通元素（异常值本身能量太大，算进去会把结果盖住）。
"""
from __future__ import annotations

import math
import random

GROUP = 32
E4M3_MAX = 448.0


def quantize_e4m3(v: float) -> float:
    """四舍五入到最近的 E4M3 值：1 位符号、4 位指数、3 位尾数，最大 448，最小正规数 2^-6。"""
    a = abs(v)
    if a == 0.0:
        return 0.0
    exp = max(math.floor(math.log2(a)), -6)  # 小于 2^-6 就进入次正规区，间隔不再变小
    ulp = 2.0 ** (exp - 3)
    return math.copysign(min(E4M3_MAX, round(a / ulp) * ulp), v)


def snr_db(pairs: list[tuple[float, float]]) -> float:
    signal = sum(a * a for a, _ in pairs)
    noise = sum((a - b) ** 2 for a, b in pairs)
    return 10.0 * math.log10(signal / noise)


def mxfp8_vs_pertensor_snr(outlier_scale: float = 1000.0, n: int = 8192, seed: int = 26) -> dict[str, float]:
    """每 4 组放 1 个异常值，返回普通元素在三种格式下的 SNR（dB）。"""
    rng = random.Random(seed)
    x = [rng.gauss(0.0, 1.0) for _ in range(n)]
    outliers = set(range(0, n, 4 * GROUP))
    for i in outliers:
        x[i] = outlier_scale

    peak = max(abs(v) for v in x)
    int8_step, fp8_scale = peak / 127, peak / E4M3_MAX
    int8, fp8, mx_same, mx_other = [], [], [], []
    for start in range(0, n, GROUP):
        block = x[start : start + GROUP]
        # UE8M0 只存指数，所以组内缩放因子取 2 的整数次幂
        scale = 2.0 ** math.ceil(math.log2(max(abs(v) for v in block) / E4M3_MAX))
        for i, v in enumerate(block, start):
            if i in outliers:
                continue
            int8.append((v, round(v / int8_step) * int8_step))
            fp8.append((v, quantize_e4m3(v / fp8_scale) * fp8_scale))
            (mx_same if start in outliers else mx_other).append((v, quantize_e4m3(v / scale) * scale))
    return {
        "int8": snr_db(int8),
        "fp8": snr_db(fp8),
        "mxfp8_same_group": snr_db(mx_same),
        "mxfp8_other_groups": snr_db(mx_other),
        "metadata_overhead": 1 / GROUP,
    }


def main() -> None:
    print("异常值倍数 | INT8 整张量 | FP8 整张量 | MXFP8 同组 | MXFP8 其他组   （普通元素 SNR，dB）")
    for scale in (1, 100, 1_000, 10_000, 100_000):
        r = mxfp8_vs_pertensor_snr(scale)
        print(f"{scale:>9,} | {r['int8']:>10.1f} | {r['fp8']:>9.1f} | {r['mxfp8_same_group']:>9.1f} | {r['mxfp8_other_groups']:>9.1f}")
    print(f"每 {GROUP} 个元素多存 1 字节缩放因子：+{r['metadata_overhead']:.3%}")


if __name__ == "__main__":
    main()
