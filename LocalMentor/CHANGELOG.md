# Changelog

## v1.0.0

First complete usable version (enhanced "强化版本"), closing the gaps in the initial MVP
against `local-mentor-tech-spec`:

- `core/rag`: RAG build / retrieval / Lv1 context trimming (spec §6).
- `core/validator`: ajv validation + five-dimension quality check (spec §11).
- `core/config`: global `~/.lm/config.json` and project `.lmrc` loading (spec §14).
- `core/parser` and `core/designer`: wired to an LLM (OpenAI-compatible), heuristic fallback when no key.
- `core/samples`: five-dimension → training jsonl, upsampled to the §4.1 ratios.
- `autodl`: full cloud pipeline **not implemented this pass**. Only the REST API client is kept as
  an interface placeholder, and a slot is prepared for cloned users to enter their own AutoDL token
  (`~/.lm/autodl.json`, generated as a documented template on first run) with guidance (`docs/autodl.md`).
- CLI: `train --cloud` and `cloud status/cleanup` now guide the user to configure the token;
  added `eval` / `chat` / `export` commands and the clarification funnel (spec §7, §10).
- `trainer` (Python): DPO training, evaluation, inference (with RAG), export (ONNX/GGUF), and
  TorchScript code generation.
- Engineering: README, .gitignore, LICENSE, scenario templates, and this review document.
