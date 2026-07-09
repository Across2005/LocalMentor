# Local-Mentor (LM)

<p align="center">
  <strong>Terminal-based assistant for training your own small language models — from a vague idea to a trained, chat-ready model.</strong>
</p>

<p align="center">
  <img alt="stack" src="https://img.shields.io/badge/stack-Node.js%20%2B%20Python-6c8cff" />
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green" />
  <img alt="models" src="https://img.shields.io/badge/models-0.5B--7B-36d6a0" />
</p>

Local-Mentor (LM) is a command-line tool that helps developers and AI hobbyists turn a
one-line description of what they want ("I want a coding assistant") into a fine-tuned small
model (0.5B–7B parameters) running on their own machine. It walks you through five steps —
**hardware check → requirement capture → five-dimension design → training-data generation →
training** — and keeps everything human-readable and Git-versionable.

> Local-Mentor is intentionally small-hardware friendly: it tells you up front what your
> machine can and cannot do, and never lets you download a model that won't fit.

---

## Table of contents

- [Why Local-Mentor](#why-local-mentor)
- [Feature overview](#feature-overview)
- [How it works](#how-it-works)
  - [The five-step pipeline](#the-five-step-pipeline)
  - [Five-dimension design framework](#five-dimension-design-framework)
  - [RAG: the knowledge loop](#rag-the-knowledge-loop)
  - [Dual-format architecture (JSON + TorchScript)](#dual-format-architecture-json--torchscript)
  - [Hardware capability levels](#hardware-capability-levels)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command reference](#command-reference)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Development](#development)
- [Limitations & roadmap](#limitations--roadmap)
- [License](#license)

---

## Why Local-Mentor

- **You start from a sentence, not a dataset.** LM asks clarifying questions, then expands your
  need into a structured *five-dimension* spec (logic / concept / knowledge / purpose / result).
- **It respects your hardware.** Step 0 is a hardware evaluation that assigns a capability level
  (Lv0–Lv4). An 8 GB laptop GPU can chat and use RAG but cannot train locally — LM says so
  clearly instead of OOM-ing halfway through.
- **Everything is inspectable.** Designs, training samples, configs and the manifest are plain
  JSON you can read, edit and commit.
- **Training is real.** The Python layer fine-tunes with LoRA / full / DPO using
  `transformers` + `peft` + `trl`.

---

## Feature overview

| Area | What LM does |
|------|--------------|
| **Hardware evaluation** | Detects GPU/VRAM/RAM/disk/CUDA, assigns Lv0–Lv4, recommends a model + quantization. |
| **Requirement capture** | Parses a free-text request (optionally via an LLM), runs a clarification funnel for missing dimensions. |
| **Five-dimension design** | Expands the request into logic rules, concept terms, knowledge facts, intent definitions and preference pairs. |
| **Training-data generation** | Converts the design into a balanced `samples.jsonl` (sft / concept / reasoning / dpo) honoring the 20/15/30/20/15 mix. |
| **RAG** | Builds a retrievable index from knowledge sources; retrieves context at inference time; trims context on low-VRAM machines. |
| **Validation** | Schema-validates designs, train configs, manifests and hardware profiles with `ajv`; warns on unbalanced dimensions. |
| **Training** | Local LoRA / full / DPO fine-tuning via `transformers`/`peft`/`trl` (Lv2+). Cloud path reserved for AutoDL. |
| **Evaluation** | Computes eval loss / perplexity over a sample set. |
| **Chat** | Runs inference against the trained adapter, optionally augmented with RAG. |
| **Export** | Exports to ONNX and stages GGUF (llama.cpp) conversion. |

---

## How it works

### The five-step pipeline

```mermaid
flowchart TD
    S0["Step 0 · Hardware evaluation<br/>GPU / VRAM / RAM / CUDA → Lv0–Lv4"]
    S1["Step 1 · Requirement capture<br/>parse request → five-dimension draft"]
    S2["Step 2 · Plan confirmation<br/>design.json + samples.jsonl + RAG index"]
    S3["Step 3 · Build training files<br/>JSON config + payload"]
    S4{"Hardware ≥ Lv2?"}
    S5["Step 4a · Local training<br/>spawn python trainer"]
    S6["Step 4b · Cloud training<br/>AutoDL (reserved)"]
    S7["Evaluate + Chat + Export"]

    S0 --> S1 --> S2 --> S3 --> S4
    S4 -- yes --> S5 --> S7
    S4 -- no --> S6 --> S7
```

### Five-dimension design framework

Instead of dumping raw text into a trainer, LM structures your intent across five dimensions,
each becoming a distinct kind of training signal:

| Dimension | Meaning | Training signal |
|-----------|---------|-----------------|
| **Logic** | Causal chains, decision rules | if-then rules, reasoning-chain samples |
| **Concept** | Domain terms, concept hierarchy | term-definition (concept) samples |
| **Knowledge** | Facts, domain knowledge (RAG sources) | QA / fact (sft) samples + RAG index |
| **Purpose** | Target scenarios, user intents | intent-conditioned (sft) samples |
| **Result** | Output format, quality preferences | chosen/rejected (dpo) preference pairs |

Default training mix (spec §4.1): **logic 20% · concepts 15% · knowledge 30% · purpose 20% · result 15%.**

### RAG: the knowledge loop

RAG runs through three paths:

1. **Training-time injection** — documents/webpages are chunked, embedded and indexed; the LLM
   generates higher-quality samples grounded in retrieved context.
2. **Inference-time augmentation** — user queries retrieve relevant chunks that are concatenated
   into the prompt before the model answers.
3. **Feedback-time update** — bad answers are traced back to knowledge gaps (interface prepared).

On **Lv1** machines, retrieved context is automatically trimmed to fit the VRAM budget
(spec §6.4). The default embedder is a dependency-free `HashEmbedder`; the `Embedder` interface
lets you plug in a real model such as `bge-m3` later.

### Dual-format architecture (JSON + TorchScript)

- **JSON** *describes and orchestrates*: designs, samples, train config, metrics, manifest.
  Human-readable, editable, Git-versionable.
- **TorchScript** *computes and infers*: model weights, a logic-constraint loss module generated
  from the design (`lm_trainer/codegen`), exportable artifacts.

A **Manifest** (`manifest.json`) indexes every file so the two formats stay traceable to each
other (spec §5).

### Hardware capability levels

| Level | Condition | Max model | Chat | RAG | Agent | Training |
|-------|-----------|-----------|:----:|:---:|:-----:|:--------:|
| Lv0 | no GPU / RAM<8G / disk<10G | — | — | — | — | — |
| Lv1 | GPU 4–6G / RAM 8–16G | ≤3B (4bit) | ✅ | ✅ | ✗ | ✗ |
| Lv2 | GPU 8G / RAM 16–32G | ≤3B full / ≤7B LoRA | ✅ | ✅ | ✗ | ✅ |
| Lv3 | GPU 12–16G / RAM 32–64G | ≤7B | ✅ | ✅ | ✅ | ✅ |
| Lv4 | GPU 24G+ / RAM 64G+ | ≤14B | ✅ | ✅ | ✅ | ✅ |

> Example: an RTX 5060 8 GB laptop is detected as **Lv1** → can chat + RAG only; training must
> go to the cloud.

---

## Installation

**Prerequisites**

- Node.js ≥ 18
- Python ≥ 3.10 (only needed for actual training / eval / chat / export)
- Git

```bash
git clone <repo-url> && cd local-mentor
bash scripts/install.sh            # npm install + build all packages + link the `lm` CLI
bash scripts/setup_python_env.sh   # optional: create .venv and install trainer requirements
```

`lm` is now available on your PATH.

---

## Quick start

```bash
# 1) Hardware evaluation + project init (Step 0)
lm init
# → prints GPU/RAM/disk, capability level, recommended model

# 2) Capture requirements and generate the five-dimension design + training data (Steps 1–3)
lm design
# → asks for your goal, clarifies missing dimensions, writes:
#   .lm/design.json, .lm/data/samples.jsonl, .lm/rag_index/rag.index.json

# 3) Inspect / validate the plan
lm review
lm review --dimension knowledge

# 4) Train (requires Lv2+ for local; Lv1 users go to the cloud, see below)
lm train --local --method lora --epochs 3

# 5) Evaluate
lm eval --samples .lm/data/samples.jsonl

# 6) Chat with the trained model (RAG-augmented)
lm chat --rag --prompt "写一个快速排序"

# 7) Export
lm export --format gguf
```

> **Lv1 / no local training?** Cloud training is scaffolded but not yet implemented. Run
> `lm train --cloud` and follow the prompt to put your AutoDL token in `~/.lm/autodl.json`
> (see [AutoDL setup](docs/autodl.md)). Until then, use a machine with Lv2+ for `--local`.

You can also start from a preset:

```bash
lm design --from-file templates/code_assistant/design.json
```

---

## Command reference

| Command | Purpose | Common options |
|---------|---------|----------------|
| `lm init` | Evaluate hardware, create the manifest and `.lmrc`. | `--model <hf-id>`, `--name <proj>` |
| `lm design` | Capture requirements → five-dimension design → training data. | `--from-file <json>` |
| `lm review` | Show/validate the current design and manifest. | `--dimension <name>` |
| `lm train --local` | Fine-tune locally (Lv2+). | `--method lora\|full\|dpo`, `--epochs`, `--lr` |
| `lm train --cloud` | Reserved slot for your AutoDL token (pipeline not implemented). | — |
| `lm eval` | Evaluate the trained model (loss / perplexity). | `--samples <jsonl>` |
| `lm chat` | Inference against the trained model. | `--rag`, `--prompt <text>` |
| `lm export` | Export the model. | `--format onnx\|gguf` |
| `lm cloud` | Reserved slot for your AutoDL token. | `--status`, `--cleanup --force` |

---

## Configuration

### Global config — `~/.lm/config.json`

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

- `llm_api_key` enables the LLM-powered requirement parsing and design expansion. **Without it,
  LM falls back to a built-in heuristic** so everything still works offline.
- See [`docs/autodl.md`](docs/autodl.md) for the AutoDL token.

### Project config — `.lmrc` (in your project directory)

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

## Project structure

```
local-mentor/
├── packages/
│   ├── cli/        Terminal layer (commander + inquirer + ora + chalk)
│   ├── core/       Orchestration (parser / designer / rag / validator / orchestrator / config / llm / samples)
│   ├── autodl/     AutoDL adapter — REST client + the user's API-key slot (cloud pipeline not implemented)
│   ├── trainer/    Python training layer (SFT / LoRA / DPO / eval / infer / export / codegen)
│   └── shared/     Shared TypeScript types + JSON Schemas
├── templates/      Scenario presets (code_assistant / customer_service / document_writer)
├── scripts/        install.sh, setup_python_env.sh
├── docs/           REVIEW.md, autodl.md
└── README.md
```

---

## Development

```bash
npm run build     # build all packages (shared → core → autodl → cli)
npm run lint      # tsc --noEmit type check
```

The Python trainer needs `torch`, `transformers`, `peft`, `trl`, `datasets`
(see `packages/trainer/requirements.txt`).

---

## Limitations & roadmap

**Implemented now**

- Hardware evaluation, five-dimension design, training-data generation, RAG build/retrieve,
  schema validation, local LoRA/full/DPO training, evaluation, chat (RAG-augmented), export.

**Intentionally deferred (scaffolded, not implemented)**

- **AutoDL full cloud pipeline** (SSH/SCP upload, training orchestration, cost monitoring). Only
  a place for your own API key is prepared. See [`docs/autodl.md`](docs/autodl.md).
- Real embedding model (default `HashEmbedder` is a placeholder; swap in `bge-m3`).
- Agent mode on Lv1 (delegated to Node.js by design).

**Open decisions (spec §16)** — interfaces already prepared: D-01 embedding model, D-02 GGUF/ONNX
quantization, D-03 Agent downgrade, D-04 scenario templates (3 bundled), D-05 LoRA default.

---

## License

[MIT](LICENSE)

## Documentation

- English: this README, [`docs/REVIEW.md`](docs/REVIEW.md), [`docs/autodl.md`](docs/autodl.md), [`CHANGELOG.md`](CHANGELOG.md)
- 中文: [`README.zh-CN.md`](README.zh-CN.md), [`docs/REVIEW.zh-CN.md`](docs/REVIEW.zh-CN.md), [`docs/autodl.zh-CN.md`](docs/autodl.zh-CN.md), [`CHANGELOG.zh-CN.md`](CHANGELOG.zh-CN.md)
