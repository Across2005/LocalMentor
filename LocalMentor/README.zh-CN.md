# Local-Mentor (LM)

<p align="center">
  <strong>终端环境下的本地小模型训练助手 —— 从一句话的需求，到一个可对话的专属模型。</strong>
</p>

<p align="center">
  <img alt="stack" src="https://img.shields.io/badge/技术栈-Node.js%20%2B%20Python-6c8cff" />
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green" />
  <img alt="models" src="https://img.shields.io/badge/模型参数-0.5B--7B-36d6a0" />
</p>

Local-Mentor (LM) 是一个命令行工具，帮助开发者与 AI 爱好者把一句模糊的需求
（"我想要一个写代码的助手"）变成跑在自己机器上的微调小模型（0.5B–7B）。它带你走完五步：
**硬件评估 → 需求采集 → 五维方案设计 → 训练数据生成 → 训练**，并且全程产物都是人可读、
可 Git 版本控制的。

> LM 对低配硬件友好：它会事先告诉你这台机器能做什么、不能做什么，绝不会让你下载一个跑不起来的模型。

---

## 目录

- [为什么需要 Local-Mentor](#为什么需要-local-mentor)
- [功能概览](#功能概览)
- [工作原理](#工作原理)
  - [五步流水线](#五步流水线)
  - [五维训练设计框架](#五维训练设计框架)
  - [RAG：知识闭环](#rag知识闭环)
  - [双格式架构（JSON + TorchScript）](#双格式架构json--torchscript)
  - [硬件能力等级](#硬件能力等级)
- [安装](#安装)
- [快速上手](#快速上手)
- [命令参考](#命令参考)
- [配置说明](#配置说明)
- [项目结构](#项目结构)
- [开发](#开发)
- [已知限制与路线图](#已知限制与路线图)
- [许可证](#许可证)

---

## 为什么需要 Local-Mentor

- **从一句话开始，而不是从数据集开始。** LM 会追问澄清问题，再把你的需求拓展成结构化的
  *五维* 方案（逻辑 / 概念 / 知识 / 目的 / 结果）。
- **尊重你的硬件。** 第零步是硬件评估，给出能力等级（Lv0–Lv4）。一台 8GB 笔记本显卡可以聊天、
  用 RAG，但不能本地训练——LM 会明确告诉你，而不是训练到一半 OOM。
- **一切皆可读可改。** 设计方案、训练样本、配置和清单都是纯 JSON，可以阅读、编辑、提交。
- **训练是真实的。** Python 训练层使用 `transformers` + `peft` + `trl` 进行 LoRA / 全量 / DPO 微调。

---

## 功能概览

| 领域 | LM 能做什么 |
|------|--------------|
| **硬件评估** | 检测 GPU/VRAM/RAM/磁盘/CUDA，划分 Lv0–Lv4，推荐模型与量化方式。 |
| **需求采集** | 解析自然语言需求（可借助 LLM），对缺失维度执行澄清漏斗。 |
| **五维方案设计** | 把需求拓展为逻辑规则、概念术语、知识事实、意图定义与偏好对。 |
| **训练数据生成** | 把方案转成均衡的 `samples.jsonl`（sft / concept / reasoning / dpo），遵循 20/15/30/20/15 配比。 |
| **RAG** | 从知识源构建可检索索引；推理时检索上下文注入；低显存机器自动裁剪上下文。 |
| **校验** | 使用 `ajv` 对方案、训练配置、清单、硬件档案做 Schema 校验，并警告维度失衡。 |
| **训练** | 本地 LoRA / 全量 / DPO 微调（Lv2+）。云训练路径为 AutoDL 预留。 |
| **评估** | 在样本集上计算 eval loss / 困惑度。 |
| **对话** | 基于训练好的适配器推理，可选 RAG 增强。 |
| **导出** | 导出为 ONNX，并准备 GGUF（llama.cpp）转换。 |

---

## 工作原理

### 五步流水线

```mermaid
flowchart TD
    S0["Step 0 · 硬件评估<br/>GPU / VRAM / RAM / CUDA → Lv0–Lv4"]
    S1["Step 1 · 需求采集<br/>解析需求 → 五维草案"]
    S2["Step 2 · 方案确认<br/>design.json + samples.jsonl + RAG 索引"]
    S3["Step 3 · 生成训练文件<br/>JSON 配置 + 载荷"]
    S4{"硬件 ≥ Lv2?"}
    S5["Step 4a · 本地训练<br/>spawn python 训练进程"]
    S6["Step 4b · 云训练<br/>AutoDL（预留）"]
    S7["评估 + 对话 + 导出"]

    S0 --> S1 --> S2 --> S3 --> S4
    S4 -- 是 --> S5 --> S7
    S4 -- 否 --> S6 --> S7
```

### 五维训练设计框架

LM 不是把原始文本直接丢给训练器，而是把你的意图拆成五个维度，每个维度对应一类训练信号：

| 维度 | 含义 | 训练信号 |
|------|------|----------|
| **逻辑 Logic** | 因果链、决策规则 | if-then 规则、推理链样本 |
| **概念 Concept** | 领域术语、概念层级 | 术语-定义（concept）样本 |
| **知识 Knowledge** | 事实、领域知识（RAG 源） | QA / 事实（sft）样本 + RAG 索引 |
| **目的 Purpose** | 目标场景、用户意图 | 意图条件化（sft）样本 |
| **结果 Result** | 输出格式、质量偏好 | chosen/rejected（dpo）偏好对 |

默认训练配比（spec §4.1）：**逻辑 20% · 概念 15% · 知识 30% · 目的 20% · 结果 15%。**

### RAG：知识闭环

RAG 贯穿三条路径：

1. **训练时注入** —— 文档/网页被分块、向量化并建立索引；LLM 基于检索到的上下文生成更高质量的样本。
2. **推理时增强** —— 用户查询检索相关文本块，拼接进 prompt 后再由模型回答。
3. **反馈时更新** —— 错误回答回溯到知识缺口（接口已预留）。

在 **Lv1** 机器上，检索到的上下文会自动裁剪以适配显存预算（spec §6.4）。默认嵌入器是无原生依赖的
`HashEmbedder`；`Embedder` 接口允许后续替换为 `bge-m3` 等真实模型。

### 双格式架构（JSON + TorchScript）

- **JSON** *负责描述与编排*：设计方案、样本、训练配置、指标、清单。人可读、可编辑、可 Git 版本控制。
- **TorchScript** *负责计算与推理*：模型权重、由方案生成的"逻辑约束 loss"模块（`lm_trainer/codegen`）、可导出的产物。

**清单（Manifest，`manifest.json`）** 索引所有文件，让两种格式互相可追溯（spec §5）。

### 硬件能力等级

| 等级 | 条件 | 最大模型 | 聊天 | RAG | Agent | 训练 |
|------|------|----------|:----:|:---:|:-----:|:----:|
| Lv0 | 无 GPU / 内存<8G / 磁盘<10G | — | — | — | — | — |
| Lv1 | GPU 4–6G / 内存 8–16G | ≤3B (4bit) | ✅ | ✅ | ✗ | ✗ |
| Lv2 | GPU 8G / 内存 16–32G | ≤3B 全量 / ≤7B LoRA | ✅ | ✅ | ✗ | ✅ |
| Lv3 | GPU 12–16G / 内存 32–64G | ≤7B | ✅ | ✅ | ✅ | ✅ |
| Lv4 | GPU 24G+ / 内存 64G+ | ≤14B | ✅ | ✅ | ✅ | ✅ |

> 示例：RTX 5060 8GB 笔记本显卡会被识别为 **Lv1** → 只能聊天 + RAG，训练必须上云。

---

## 安装

**前置条件**

- Node.js ≥ 18
- Python ≥ 3.10（仅在实际训练 / 评估 / 对话 / 导出时需要）
- Git

```bash
git clone <repo-url> && cd local-mentor
bash scripts/install.sh            # npm install + 构建所有包 + 链接 lm 命令
bash scripts/setup_python_env.sh   # 可选：创建 .venv 并安装训练器依赖
```

安装完成后 `lm` 命令即可在终端使用。

---

## 快速上手

```bash
# 1) 硬件评估 + 项目初始化（Step 0）
lm init
# → 打印 GPU/RAM/磁盘、能力等级、推荐模型

# 2) 采集需求并生成五维方案 + 训练数据（Step 1–3）
lm design
# → 询问你的目标、澄清缺失维度，写出：
#   .lm/design.json、.lm/data/samples.jsonl、.lm/rag_index/rag.index.json

# 3) 查看 / 校验方案
lm review
lm review --dimension knowledge

# 4) 训练（本地需 Lv2+；Lv1 用户见下方云端说明）
lm train --local --method lora --epochs 3

# 5) 评估
lm eval --samples .lm/data/samples.jsonl

# 6) 与训练好的模型对话（RAG 增强）
lm chat --rag --prompt "写一个快速排序"

# 7) 导出
lm export --format gguf
```

> **Lv1 / 无法本地训练？** 云训练目前为预留骨架，尚未实现完整链路。运行 `lm train --cloud`，
> 按提示把你的 AutoDL Token 填入 `~/.lm/autodl.json`（见 [AutoDL 说明](docs/autodl.zh-CN.md)）。
> 在此之前，请使用 Lv2+ 的机器执行 `--local`。

也可以从预设模板开始：

```bash
lm design --from-file templates/code_assistant/design.json
```

---

## 命令参考

| 命令 | 用途 | 常用参数 |
|------|------|----------|
| `lm init` | 评估硬件、创建清单与 `.lmrc`。 | `--model <hf-id>`、`--name <proj>` |
| `lm design` | 采集需求 → 五维方案 → 训练数据。 | `--from-file <json>` |
| `lm review` | 查看/校验当前方案与清单。 | `--dimension <name>` |
| `lm train --local` | 本地微调（Lv2+）。 | `--method lora\|full\|dpo`、`--epochs`、`--lr` |
| `lm train --cloud` | 预留 AutoDL Token 填写位置（云链路未实现）。 | — |
| `lm eval` | 评估训练效果（loss / 困惑度）。 | `--samples <jsonl>` |
| `lm chat` | 基于训练模型推理。 | `--rag`、`--prompt <text>` |
| `lm export` | 导出模型。 | `--format onnx\|gguf` |
| `lm cloud` | 预留 AutoDL Token 填写位置。 | `--status`、`--cleanup --force` |

---

## 配置说明

### 全局配置 —— `~/.lm/config.json`

```json
{
  "default_llm_api": "openai",
  "llm_api_key": "sk-...",
  "llm_model": "gpt-4o-mini",
  "autodl": {
    "token": "",
    "default_gpu": "RTX4090",
    "default_region": "westDC2",
    "max_budget_per_train": 20.0
  },
  "preferences": { "language": "zh-CN", "auto_save": true, "log_level": "info" }
}
```

- `llm_api_key` 开启由 LLM 驱动的需求解析与方案拓展。**不填也能用**：LM 会回退到内置启发式，
  完全离线也可工作。
- AutoDL Token 见 [`docs/autodl.zh-CN.md`](docs/autodl.zh-CN.md)。

### 项目配置 —— `.lmrc`（项目目录下）

```json
{
  "name": "my-code-assistant",
  "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
  "training_method": "lora",
  "hardware_profile": ".lm/hardware_profile.json",
  "last_manifest": ".lm/manifest.json"
}
```

---

## 项目结构

```
local-mentor/
├── packages/
│   ├── cli/        终端交互层（commander + inquirer + ora + chalk）
│   ├── core/       核心编排层（parser / designer / rag / validator / orchestrator / config / llm / samples）
│   ├── autodl/     AutoDL 适配器 —— REST 客户端 + 用户 Token 填写位置（云链路未实现）
│   ├── trainer/    Python 训练层（SFT / LoRA / DPO / eval / infer / export / codegen）
│   └── shared/     共享 TypeScript 类型 + JSON Schema
├── templates/      场景预设（code_assistant / customer_service / document_writer）
├── scripts/        install.sh、setup_python_env.sh
├── docs/           REVIEW.zh-CN.md、autodl.zh-CN.md
└── README.zh-CN.md
```

---

## 开发

```bash
npm run build     # 构建所有包（shared → core → autodl → cli）
npm run lint      # tsc --noEmit 类型检查
```

Python 训练器需要 `torch`、`transformers`、`peft`、`trl`、`datasets`
（见 `packages/trainer/requirements.txt`）。

---

## 已知限制与路线图

**已实现**

- 硬件评估、五维方案设计、训练数据生成、RAG 构建/检索、Schema 校验、本地 LoRA/全量/DPO 训练、
  评估、对话（RAG 增强）、导出。

**有意推迟（仅预留骨架，未实现）**

- **AutoDL 完整云训练链路**（SSH/SCP 上传、训练编排、成本监控）。目前仅预留用户填写自己 API Key
  的位置。见 [`docs/autodl.zh-CN.md`](docs/autodl.zh-CN.md)。
- 真实嵌入模型（默认 `HashEmbedder` 为占位实现，可替换为 `bge-m3`）。
- Lv1 上的 Agent 模式（按设计交由 Node.js 承担）。

**待决策事项（spec §16）** —— 接口均已预留：D-01 嵌入模型、D-02 GGUF/ONNX 量化、D-03 Agent 降级、
D-04 场景模板（已内置 3 个）、D-05 默认 LoRA。

---

## 许可证

[MIT](LICENSE)

## 文档 (Documentation)

- 中文：本说明、[`docs/REVIEW.zh-CN.md`](docs/REVIEW.zh-CN.md)、[`docs/autodl.zh-CN.md`](docs/autodl.zh-CN.md)、[`CHANGELOG.zh-CN.md`](CHANGELOG.zh-CN.md)
- English: [`README.md`](README.md)、[`docs/REVIEW.md`](docs/REVIEW.md)、[`docs/autodl.md`](docs/autodl.md)、[`CHANGELOG.md`](CHANGELOG.md)
