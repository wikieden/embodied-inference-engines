# 具身智能与多模态推理引擎

**在线阅读：<https://wikieden.github.io/embodied-inference-engines/>** · [讲义目录](https://wikieden.github.io/embodied-inference-engines/lessons/index.html) · [全部动画](https://wikieden.github.io/embodied-inference-engines/animations/index.html) · [复习卡片](https://wikieden.github.io/embodied-inference-engines/review.html) · [全部讲义书](https://wikieden.github.io/ai-books/)

> 全书 29 章正文全部写完 · 29 个动画（GIF + 可交互页面）· 58 张静态图 · 87 张复习卡片 · 覆盖 VLM 视觉编码 + LLM 引擎核心 + 扩散/Flow 动作头加速 + 算子精度优化与后训练/推理算子对齐 + 实时异步流水线 + 经典开源引擎、四大流派差异、多服务异构（GPU+NPU/DLA）调度与理想具身专用推理引擎蓝图，以及开源实现 `EmbodiedRT` 的源码精读

## 这本书讲什么

纯文本 LLM 的推理引擎（vLLM、SGLang）追求的是**多请求高吞吐**；但把多模态大模型装进机器人（VLA / WAM）时，一次推理要穿过**三段完全不同性格的计算图**：高分辨率多路相机的 ViT 视觉编码、带长前缀的 VLM 骨干，以及反复迭代 10 步的扩散 / Flow Matching 动作头——而且必须卡在严格的 p99 控制节拍里准时交卷。

本书从"为什么 PyTorch Eager 跑不动具身多模态模型"讲起，先拆透**编译图优化、CUDA Graph 与 LLM 引擎核心**（PagedAttention / RadixAttention），再逐段攻克**视觉 Token 压缩与 EPD 分离**、**KV 冻结与动作头加速**、**高低频双系统调度、RTC 异步流水线与端云协同**，最后通过 **Nsight 剖析、openpi / GR00T 2 工业栈解剖**，落脚到**从零手写一个可运行的 Mini VLA 推理引擎**。

- **适合谁**：了解 Transformer 基本结构（Q / K / V、Attention）与 VLA 大致概念的读者；编译器 IR、CUDA Graph、PagedAttention、Flow Matching、实时调度都在用到的那一章现场讲清，或直接链接到仓库对应的基础书。
- **读完能做什么**：
  1. 拿到任意多模态 / VLA / WAM 模型，能拆出三段延迟瓶颈并设计出对应的推理引擎架构；
  2. 能读懂并改造 `nano-vllm`、`mini-sglang`、TensorRT、`openpi`、`lerobot` 的推理与调度代码；
  3. 能独立完成从模型导出、图融合、CUDA Graph、混合精度量化、异步 RTC 调度到 Nsight 剖析上车的全链路落地（对应里程碑 IE-M0–IE-M9、IE-G1–IE-G3）。
- **怎么读**：按章顺序读。每章先看讲解、架构图和交互动画，再自己做练习，最后用复习卡片（`IE01` 起）隔几天考自己。

## 讲解的特点

- **一次一小步**：每个概念按「白话类比 → 公式（每个符号说清楚怎么读）→ 小数字亲手算一遍」讲。
- **关键机制都有图、数据图表和动画**：异构子图、EPD 分离、KV 冻结、双系统调度画静态架构图；延迟瀑布与 Roofline 用数据图表；CUDA Graph、PagedAttention、视觉剪枝、RTC 异步流水线做成可交互动画（▶ 播放、→ 单步、↺ 从头，带参数滑块）。
- **关键环节配真实场景代码**：直接对照 TensorRT、vLLM、SGLang、`openpi`、`lerobot` 的真实 API 与核心代码片段。
- **书间互引，不重复造轮子**：基础账链回《从约束推导 AI Infra》，板卡预算链回《机器人端侧推理》，模型结构链回《VLA 从零到 π0》与《从零读懂扩散模型》。
- **术语不设门槛**：缩写第一次出现就给英文全称并逐词解释，全书缩写见 [缩写与术语表](https://wikieden.github.io/embodied-inference-engines/lessons/appendix-glossary.html)。
- **每章都有代码对照**：`solutions/chapter-code/` 一章一个本机可跑的 Python 模块 + pytest 测试 + notebook；只算讲过的例子，不提前给练习答案。
- **每章收尾有口诀**：全部口诀汇总在本页末尾。

## 示例动画

| | | |
|---|---|---|
| ![](https://wikieden.github.io/embodied-inference-engines/animations/01-heterogeneous-graph.gif) | ![](https://wikieden.github.io/embodied-inference-engines/animations/02-graph-fusion.gif) | ![](https://wikieden.github.io/embodied-inference-engines/animations/03-cuda-graph.gif) |
| **第 1 章 三段异构子图**：ViT/VLM 吃算力，10 步动作卡带宽。[讲义](https://wikieden.github.io/embodied-inference-engines/lessons/01-why-multimodal-engine.html) · [▶ 交互](https://wikieden.github.io/embodied-inference-engines/animations/01-heterogeneous-graph.html) | **第 2 章 算子融合**：7 次 HBM 往返砍成 3 次，省 57%。[讲义](https://wikieden.github.io/embodied-inference-engines/lessons/02-graph-ir-and-fusion.html) · [▶ 交互](https://wikieden.github.io/embodied-inference-engines/animations/02-graph-fusion.html) | **第 3 章 CUDA Graph**：400 次发令合成 1 次，快 2.95×。[讲义](https://wikieden.github.io/embodied-inference-engines/lessons/03-runtime-cuda-graph.html) · [▶ 交互](https://wikieden.github.io/embodied-inference-engines/animations/03-cuda-graph.html) |
| ![](https://wikieden.github.io/embodied-inference-engines/animations/04-paged-radix-kv.gif) | ![](https://wikieden.github.io/embodied-inference-engines/animations/06-vision-token-pruning.gif) | ![](https://wikieden.github.io/embodied-inference-engines/animations/08-epd-disaggregation.gif) |
| **第 4 章 Paged & Radix**：碎片降到 1.5%，前缀省 75%。[讲义](https://wikieden.github.io/embodied-inference-engines/lessons/04-llm-engine-core.html) · [▶ 交互](https://wikieden.github.io/embodied-inference-engines/animations/04-paged-radix-kv.html) | **第 6 章 视觉 Token 剪枝**：留一半视觉，注意力暴降到 27%。[讲义](https://wikieden.github.io/embodied-inference-engines/lessons/06-vision-token-pruning.html) · [▶ 交互](https://wikieden.github.io/embodied-inference-engines/animations/06-vision-token-pruning.html) | **第 8 章 EPD 分离**：3.15 MB 嵌入解耦，消除解码抖动。[讲义](https://wikieden.github.io/embodied-inference-engines/lessons/08-epd-disaggregation.html) · [▶ 交互](https://wikieden.github.io/embodied-inference-engines/animations/08-epd-disaggregation.html) |

## 联系与合作

欢迎来信：<wikieden@gmail.com>。可以合作的方向：

- 讲义勘误与建议
- 课程 / 企业内训
- 内容合作与转载授权
- 赞助本系列持续更新

赞助请发邮件联系。

---

本仓库由私有学习仓库里的脚本 `tools/publish-transformer/build.py` 自动生成，内容摘自讲义目录，不要直接修改这里的文件。
