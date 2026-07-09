# 更新日志 (Changelog)

## v1.0.0

首个完整可用版本（强化版本），对照 `local-mentor-tech-spec` 完成初始 MVP 的缺口补齐：

- `core/rag`：RAG 构建 / 检索 / Lv1 context 裁剪（spec §6）。
- `core/validator`：ajv 校验 + 五维质量检查（spec §11）。
- `core/config`：全局 `~/.lm/config.json` 与项目 `.lmrc` 加载（spec §14）。
- `core/parser` 与 `core/designer`：接入 LLM（OpenAI 兼容），无 key 时启发式回退。
- `core/samples`：五维方案 → 训练 jsonl，按 §4.1 配比上采样。
- `autodl`：完整云链路**本次未实现**。仅保留 REST API 客户端作为接口占位，并为克隆用户准备
  填写自己 AutoDL Token 的位置（`~/.lm/autodl.json`，首次运行自动生成模板）与说明
  （`docs/autodl.zh-CN.md`）。
- CLI：`train --cloud` 与 `cloud status/cleanup` 改为指引用户配置 Token；新增 `eval` / `chat` /
  `export` 命令与澄清漏斗（spec §7, §10）。
- `trainer`(Python)：DPO 训练、评估、推理（含 RAG）、导出（ONNX/GGUF）、TorchScript 代码生成。
- 工程化：README、.gitignore、LICENSE、场景模板、本审查报告。
