# Flow Matching on Diffusion Language Model

> 收集时间: 2026-04-30
> 
> 涵盖: 离散扩散语言模型、离散流匹配、掩码扩散语言模型

---

## 目录

1. [核心论文](#1-核心论文)
2. [工程实现](#2-工程实现)
3. [背景脉络](#3-背景脉络)
4. [快速入门建议](#4-快速入门建议)

---

## 1. 核心论文

### 1.1 离散流匹配 (Discrete Flow Matching)

| 论文 | 年份 | 机构 | 标签 |
|------|------|------|------|
| Discrete Flow Matching | 2024.07 | Meta (FAIR) | 🏆 奠基性工作 |
| FS-DFM: Few-Step Discrete Flow-Matching | 2025.10 | Apple + OSU | ⚡ 加速采样 |
| Flow Matching with General Discrete Paths | 2024.12 | Meta (FAIR) | 🔬 理论拓展 |
| Discrete Flow Matching is Surprisingly Effective Post-Training | 2025 | - | 🎯 后训练应用 |

#### 1.1.1 ❚ Discrete Flow Matching
- **arXiv**: [2407.15595](https://arxiv.org/abs/2407.15595) (v2 Nov 2024)
- **作者**: Itai Gat, Tal Remez, Neta Shaul, Felix Kreuk, Ricky T. Q. Chen, Gabriel Synnaeve, Yossi Adi, Yaron Lipman
- **核心贡献**:
  - 将流匹配扩展到离散数据（如语言），定义一族概率路径在源-目标分布间插值
  - 提供通用采样公式：`x`-prediction 和 `ε`-prediction 两种范式
  - 1.7B 参数模型: HumanEval 6.7% Pass@1, MBPP 6.7% Pass@1
  - 非自回归生成，缩小了 AR 模型与离散流模型的差距
- **关键 insight**: 选择合适的 scheduler 定义概率路径，比先前的离散扩散/流模型表现更好

#### 1.1.2 ❚ FS-DFM: Fast and Accurate Long Text Generation with Few-Step Discrete Flow-Matching
- **arXiv**: [2509.20624](https://arxiv.org/abs/2509.20624)
- **作者**: Apple + Ohio State University
- **核心贡献**:
  - 在 DFM 范式上构建，将采样步数作为显式参数训练，使模型跨步数预算一致
  - 1,024 tokens 生成: 以 32 步达到与 1,024 步 baseline 相当的 perplexity
  - 推理加速: 高达 **128×** 相比同规模 AR 模型
  - 保持了扩散/流模型的双向上下文利用和灵活生成优势
- **GitHub**: [apple/ml-fs-dfm](https://github.com/apple/ml-fs-dfm)

#### 1.1.3 ❚ Flow Matching with General Discrete Paths: A Kinetic-Optimal Perspective
- **arXiv**: [2412.03487](https://arxiv.org/abs/2412.03487)
- **作者**: Neta Shaul, Itai Gat, Marton Havasi, Daniel Severo, Anuroop Sriram, Peter Holderrieth, Brian Karrer, Yaron Lipman, Ricky T. Q. Chen (Meta FAIR)
- **核心贡献**:
  - 首个允许在离散马尔可夫链中使用**任意概率路径**（不限于 mask 构造）的通用框架
  - 从对称动能优化视角推导 velocity formulas，将概率路径选择与 velocity 解耦
  - 发现混合概率路径（mixture paths）在离散情况下优化对称动能
  - 在文本生成、无机材料生成、图像生成三个模态上验证
- **意义**: 打开了离散流/扩散模型的全新设计空间

#### 1.1.4 ❚ Discrete Flow Matching is a Surprisingly Effective Post-training Method
- **来源**: ACM (doi: [10.1145/3768292.3770442](https://dl.acm.org/doi/10.1145/3768292.3770442))
- **核心**: 将预训练 AR 模型平滑过渡到离散流匹配模式，利用预训练分布作为流的起点

---

### 1.2 掩码扩散语言模型 (Masked Diffusion LMs)

| 论文 | 年份 | 会议/机构 | 标签 |
|------|------|----------|------|
| MDLM: Simple and Effective Masked Diffusion Language Models | 2024.06 | NeurIPS 2024 | 🏆 SOTA |
| Simplified & Generalized Masked Diffusion for Discrete Data | 2024 | NeurIPS 2024 | 🔬 理论简化 |

#### 1.2.1 ❚ MDLM: Simple and Effective Masked Diffusion Language Models
- **arXiv**: [2406.07524](https://arxiv.org/abs/2406.07524) (NeurIPS 2024)
- **作者**: Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T Chiu, Alexander Rush, Volodymyr Kuleshov
- **核心贡献**:
  - 证明简单的掩码离散扩散比先前认为的更强
  - 推导简化、Rao-Blackwellized 目标函数 = 经典 MLM loss 的混合
  - Encoder-only 架构，支持半自回归生成
  - 在扩散模型中达到 SOTA perplexity，接近 AR 模型
- **GitHub**: [kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm)
- **HuggingFace**: [kuleshov-group/mdlm-owt](https://huggingface.co/kuleshov-group/mdlm-owt)

---

### 1.3 离散扩散经典工作

| 论文 | 年份 | 会议 | 标签 |
|------|------|------|------|
| D3PM: Structured Denoising Diffusion Models in Discrete State-Spaces | 2021 | ICLR 2022 | 🏛️ 奠基 |
| SEDD: Score Entropy Discrete Diffusion | 2024.02 | ICML 2024 **Best Paper** | 🏆 里程碑 |

#### 1.3.1 ❚ D3PM (Discrete Denoising Diffusion Probabilistic Models)
- **arXiv**: [2107.03006](https://arxiv.org/abs/2107.03006)
- **作者**: Jacob Austin, Daniel D. Johnson, et al.
- **核心**: 首次将扩散模型扩展到离散状态空间，使用结构化转移矩阵
- **关键贡献**:
  - 引入多个转移矩阵族：均匀、吸收态（mask）、离散高斯、带词嵌入的矩阵
  - 将扩散过程与掩码语言模型（BERT等）连接
  - 为后续所有离散扩散工作奠定基础
- **GitHub**: [Abdennacer-Badaoui/D3PMs](https://github.com/Abdennacer-Badaoui/D3PMs)

#### 1.3.2 ❚ SEDD (Score Entropy Discrete Diffusion)
- **arXiv**: [2406.11473](https://arxiv.org/abs/2406.11473)
- **会议**: ICML 2024 **Oral, Best Paper**
- **作者**: Aaron Lou, Chenlin Meng, Stefano Ermon (Stanford)
- **核心贡献**:
  - 提出 Score Entropy 框架训练离散扩散模型——近似数据分布的比率（score）
  - 在语言建模中，SEDD 击败了所有先前离散扩散方法（perplexity 降低 25-75%）
  - 与 GPT-2 同等规模下具有竞争力（甚至超过）
  - 支持计算-质量灵活权衡
- **GitHub**: [louaaron/Score-Entropy-Discrete-Diffusion](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion)

---

### 1.4 其他相关工作

| 论文 | 年份 | 标签 |
|------|------|------|
| LanguageFlow: Advancing Diffusion Language Generation | 2024 | NAACL 2024 |
| Seed Diffusion Preview (ByteDance) | 2025 | 🚀 大规模扩散LM |
| Diff2Flow: Training Flow Matching via Diffusion Alignment | 2025 | CVPR 2025 |
| Discrete Diffusion Models for Language Generation | 2025 | 综述论文 |

- **LanguageFlow**: [NAACL 2024](https://aclanthology.org/2024.naacl-long.215/) — 流匹配在文本生成中的应用
- **Seed Diffusion Preview**: Bytance 大规模扩散语言模型，2,146 token/s（H20 GPU）推理速度，代码生成速度-质量 Pareto 前沿
- **Diff2Flow**: [CVPR 2025](https://arxiv.org/abs/2506.02221) — 使用扩散模型对齐来训练流匹配，LoRA 高效迁移
- **Discrete Diffusion Models for Language Generation**: [2507.07050](https://arxiv.org/abs/2507.07050) — 系统比较 D3PM vs AR 模型

---

## 2. 工程实现

### 2.1 官方/核心库

| 仓库 | 维护者 | 说明 |
|------|--------|------|
| [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching) | Meta | PyTorch 流匹配库，含离散流匹配实现 |
| [kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm) | Cornell | MDLM 官方实现 + 预训练权重 |
| [apple/ml-fs-dfm](https://github.com/apple/ml-fs-dfm) | Apple | FS-DFM 官方实现 + 自定义 solver |
| [louaaron/Score-Entropy-Discrete-Diffusion](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) | Stanford | SEDD 官方实现 |
| [CompVis/diff2flow](https://github.com/CompVis/diff2flow) | CompVis | Diff2Flow 官方实现 |

### 2.2 社区实现

| 仓库 | 说明 |
|------|------|
| [Abdennacer-Badaoui/D3PMs](https://github.com/Abdennacer-Badaoui/D3PMs) | D3PM 实现 |
| [cloneofsimo/d3pm](https://github.com/cloneofsimo/d3pm) | D3PM 简易实现 |

### 2.3 教程与学习资源

- **MIT 6.S184**: [Flow Matching and Diffusion Models](https://diffusion.csail.mit.edu/) (2025 & 2026 版)
- **NeurIPS 2024 Tutorial**: [Flow Matching for Generative Modeling](https://neurips.cc/virtual/2024/tutorial/99531)
- **Colab**: [Flow Matching from Scratch](https://colab.research.google.com/github/gle-bellier/flow-matching/blob/main/Flow_Matching.ipynb)
- **Blog**: [Discrete Flow Matching 详解](https://james-fleming12.github.io/stuff/dflowmatch/) — 从零开始的数学推导

---

## 3. 背景脉络

```
D3PM (ICLR 2022)          ─── 首次离散扩散
    │
    ├── SEDD (ICML 2024 Best)  ── Score Entropy 框架
    │
    └── MDLM (NeurIPS 2024)   ── 简化掩码扩散，接近AR性能
              │
              └── Discrete Flow Matching (2024.07) ─── 流匹配框架适配离散
                        │
                        ├── Gen. Discrete Paths (2024.12) ── 任意概率路径+动能优化
                        │
                        ├── FS-DFM (2025.10) ── 少步快速采样(128×加速)
                        │
                        └── Seed Diffusion (2025) ── 大规模生产级部署
```

---

## 4. 快速入门建议

1. **理解基础**: 先读 D3PM (2107.03006) → MDLM (2406.07524)
2. **核心理论**: Discrete Flow Matching (2407.15595) → Gen. Discrete Paths (2412.03487)
3. **最佳实现**: SEDD (2406.11473, ICML Best Paper)
4. **工程落地**: FS-DFM (apple/ml-fs-dfm) + facebookresearch/flow_matching
