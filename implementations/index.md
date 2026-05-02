# 工程实现索引 — Flow Matching / Diffusion Language Model

## 官方/核心库

| 仓库 | 语言 | 说明 |
|------|------|------|
| [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching) | Python/PyTorch | Meta 官方流匹配库（含离散流匹配） |
| [kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm) | Python/PyTorch | MDLM 官方实现 + 预训练权重 |
| [apple/ml-fs-dfm](https://github.com/apple/ml-fs-dfm) | Python/PyTorch | FS-DFM 官方实现 + 自定义 solver |
| [louaaron/Score-Entropy-Discrete-Diffusion](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) | Python/PyTorch | SEDD (ICML 2024 Best Paper) 官方实现 |
| [CompVis/diff2flow](https://github.com/CompVis/diff2flow) | Python/PyTorch | Diff2Flow 官方实现 |

## 社区实现

| 仓库 | 说明 |
|------|------|
| [Abdennacer-Badaoui/D3PMs](https://github.com/Abdennacer-Badaoui/D3PMs) | D3PM 实现 |
| [cloneofsimo/d3pm](https://github.com/cloneofsimo/d3pm) | D3PM 简易实现 |

## 预训练权重

| 模型 | 大小 | 链接 |
|------|------|------|
| MDLM-OWT | ~130M params | [kuleshov-group/mdlm-owt](https://huggingface.co/kuleshov-group/mdlm-owt) |
| FS-DFM | TBD | 随 [apple/ml-fs-dfm](https://github.com/apple/ml-fs-dfm) 发布 |

## 教程

- MIT 6.S184: https://diffusion.csail.mit.edu/
- Colab 从零实现: https://colab.research.google.com/github/gle-bellier/flow-matching/blob/main/Flow_Matching.ipynb
- Discrete FM 博客: https://james-fleming12.github.io/stuff/dflowmatch/
