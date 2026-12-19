"""讲义：第 25 章 终章：理想具身专用推理引擎（EmbodiedRT）Mini 原型；运行：uv run python ch25_ideal_embodied_engine_rfc.py"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ParityReport:
    snr_db: float
    cosine_sim: float
    passed: bool


class MiniEmbodiedRT:
    """全书 25 章思想浓缩的纯 Python Mini EmbodiedRT 原型：
    1. 训推同核归一化预处理
    2. 静态前缀缓存（Radix 思想）+ VLM KV 冻结（算 1 次）
    3. 4 步 Flow ODE 动作专家（FP32 积分状态）
    4. 异步 RTC 动作队列（跳过过期 d 步 + M 步平滑 + 看门狗超时保护）
    5. 训推一致性 SNR / Cosine 门禁
    """

    def __init__(self, horizon: int = 16, ode_steps: int = 4, blend_m: int = 3, watchdog_ms: float = 300.0):
        self.horizon = horizon
        self.ode_steps = ode_steps
        self.blend_m = blend_m
        self.watchdog_ms = watchdog_ms
        self.prefix_cache: dict[str, list[float]] = {}
        self.action_queue: list[float] = []
        self.last_update_ms: float = 0.0

    @staticmethod
    def unified_preprocess(raw_pixels_u8: list[int]) -> list[float]:
        """① 训推同核预处理：统一 (x/255 - 0.5) / 0.5 映射到 [-1, 1]。"""
        return [(p / 255.0 - 0.5) * 2.0 for p in raw_pixels_u8]

    def vlm_prefill_with_prefix_cache(self, prompt_key: str, vis_norm: list[float]) -> tuple[list[float], bool]:
        """② VLM 前缀填充：静态指令命中 Prefix Cache，随后与视觉融合并冻结 KV。"""
        hit = prompt_key in self.prefix_cache
        if not hit:
            # 模拟计算固定指令前缀表征并缓存
            self.prefix_cache[prompt_key] = [0.25 + 0.01 * (ord(c) % 7) for c in prompt_key[:4]]
        prefix_feat = self.prefix_cache[prompt_key]
        vis_summary = sum(vis_norm) / max(1, len(vis_norm))
        # 冻结的 VLM KV 摘要（仅算 1 次，供后续 4 步 ODE 只读）
        frozen_kv = [p + 0.5 * vis_summary for p in prefix_feat]
        return frozen_kv, hit

    def flow_action_expert(self, frozen_kv: list[float], init_noise: list[float], quant_noise: float = 0.0) -> list[float]:
        """③ 动作专家：读取冻结 KV 走 4 步 FP32 欧拉积分，吐出 H 步动作块。"""
        dt = 1.0 / self.ode_steps
        x = list(init_noise)
        kv_bias = sum(frozen_kv) / len(frozen_kv)
        for step in range(self.ode_steps):
            t = step * dt
            # 模拟速度场 v(x, t, frozen_kv) 并叠加可选低精度扰动用于门禁测试
            x = [xi + dt * ((kv_bias + 0.1 * k - xi) * (1.0 - 0.2 * t) + quant_noise) for k, xi in enumerate(x)]
        return x

    def infer_chunk(self, prompt_key: str, raw_pixels_u8: list[int], quant_noise: float = 0.0) -> tuple[list[float], bool]:
        vis = self.unified_preprocess(raw_pixels_u8)
        frozen_kv, hit = self.vlm_prefill_with_prefix_cache(prompt_key, vis)
        init_noise = [0.05 * i for i in range(self.horizon)]
        chunk = self.flow_action_expert(frozen_kv, init_noise, quant_noise=quant_noise)
        return chunk, hit

    def push_async_chunk(self, chunk: list[float], delay_steps: int, now_ms: float) -> None:
        """④ 异步 RTC 队列：跳过过期 d 步 + M 步线性平滑过渡。"""
        fresh = list(chunk[delay_steps:])
        m = min(self.blend_m, len(self.action_queue), len(fresh))
        for k in range(m):
            w = (k + 1) / (m + 1)
            fresh[k] = (1.0 - w) * self.action_queue[k] + w * fresh[k]
        self.action_queue = fresh
        self.last_update_ms = now_ms

    def pop_control_step(self, now_ms: float) -> float | None:
        """⑤ 50 Hz 底层控制取动作 + 300 ms 断网/超时看门狗。"""
        if (now_ms - self.last_update_ms) > self.watchdog_ms or not self.action_queue:
            return None
        return self.action_queue.pop(0)

    @staticmethod
    def verify_parity_gate(ref: list[float], opt: list[float], min_snr_db: float = 30.0) -> ParityReport:
        """⑥ 训推一致性门禁：验证 SNR > 30 dB 且余弦相似度 > 0.999。"""
        sig = sum(a * a for a in ref)
        noise = sum((a - b) ** 2 for a, b in zip(ref, opt))
        snr = 10.0 * math.log10((sig + 1e-12) / (noise + 1e-12))
        dot = sum(a * b for a, b in zip(ref, opt))
        cos = dot / (math.sqrt(sig + 1e-12) * math.sqrt(sum(b * b for b in opt) + 1e-12))
        return ParityReport(snr_db=snr, cosine_sim=cos, passed=(snr >= min_snr_db and cos >= 0.999))


def main() -> None:
    eng = MiniEmbodiedRT()
    pixels = [120, 135, 140, 128, 150, 160]

    chunk_ref, hit1 = eng.infer_chunk("pick_red_cup", pixels, quant_noise=0.0)
    chunk_fp8, hit2 = eng.infer_chunk("pick_red_cup", pixels, quant_noise=1e-3)
    report = eng.verify_parity_gate(chunk_ref, chunk_fp8)

    print(f"第 1 帧 Prefix Cache 命中={hit1} | 第 2 帧 Prefix Cache 命中={hit2}")
    print(f"训推一致性门禁：SNR={report.snr_db:.1f} dB, cos={report.cosine_sim:.6f}, 通过={report.passed}")

    eng.push_async_chunk(chunk_ref, delay_steps=2, now_ms=0.0)
    a0 = eng.pop_control_step(now_ms=20.0)
    timeout_a = eng.pop_control_step(now_ms=350.0)
    print(f"正常 20 ms 弹出动作={a0:.4f} | 350 ms 超时看门狗触发返回={timeout_a}（切安全停机！）")


if __name__ == "__main__":
    main()
