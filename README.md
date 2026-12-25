# rag-mem

rag-mem 是 DeepSeek Harness 的本地 RAG 记忆插件。它保存完整对话历史，在后台蒸馏知识原子，并用本地嵌入和交叉编码器在每轮请求前召回相关内容。

记忆分三层：

- L0 原始历史：每条 turn 的原文、切块和向量，是检索的地基。
- L1 知识：后台模型从对话窗口蒸馏出的原子知识，每条正文不超过 160 字符。
- core：从 L1 中选出的常驻条目，最多 24 条，每轮作为 systemPrompt 稳定段注入。

读路径只做本地检索和重排，不调用 LLM。蒸馏、L1 维护和 core 整理在后台单 worker 中执行。完整设计见 [docs/DESIGN-v2.md](docs/DESIGN-v2.md)。

## 安装

### 环境要求

- DeepSeek Harness 0.3.0-rc.4，`package.json` 中 `engines.dsh` 为 `^0.3.0-rc.4`。
- Node.js 24.9.0 或更新版本。
- 能访问 Hugging Face 下载模型文件。
- 后台蒸馏需要一条可用的模型路由。

### 在 DSH 中安装

1. 打开 DSH Web 的“插件”页，点“添加插件”，输入下面的地址安装：

   ```text
   github:YhVgYe98/rag-mem
   ```

   也可以在命令行安装，然后在插件页启用：

   ```bash
   dsh plugin --profile web add github:YhVgYe98/rag-mem
   ```

   安装源使用 pnpm 拉取，GitHub 仓库按默认分支打包。要固定版本，可以在地址后加 `#<commit>`。

2. 如果安装时提示待批准的原生依赖安装脚本，例如 `onnxruntime-node`，按页面提示允许后重试。

   `onnxruntime-node` 的 CPU 原生库已经打包在 npm 包内，postinstall 只补充 CUDA 等可选组件。如果安装日志出现 `Failed to download build list`、HTTP 302 或超时，可在 profile 的 `pnpm-workspace.yaml` 中关闭该脚本后重试：

   ```yaml
   allowBuilds:
     onnxruntime-node: false
   ```

   命令行安装也可以在命令前加环境变量 `ONNXRUNTIME_NODE_INSTALL=skip`。
3. 下载模型文件：

   ```bash
   node ~/.dsh/profiles/web/node_modules/rag-mem/scripts/download_models.mjs
   ```

   默认缓存目录是 `~/.cache/rag-mem/models`。自定义目录用 `--models-dir`，只检查已下载文件用 `--check`。插件运行时不自动下载模型。

4. 在插件配置中启用 v2，并填写后台模型路由。可以在插件页的配置里修改，也可以在 profile 的 `cordis.patch.yml` 中覆盖：

   ```yaml
   - id: rag-mem
     config:
       designVersion: 2
       distill:
         provider: deepseek
         model: deepseek-flash
       inject:
         seedL1MaxItems: 8
         seedL0MaxItems: 8
         everyTurns: 5
         l1MaxItems: 4
         l0MaxItems: 4
   ```

   配置文件中的同名行会替换整段 `config`，未写的字段使用 schema 默认值。`distill.provider` 与 `distill.model` 必须同时设置；缺失时后台蒸馏、L1 维护和 core 整理不推进，读路径仍可用。

5. 重启 DSH，或等待插件热加载完成。新会话的左侧栏会出现“记忆”面板，模型可以调用 `memory_search` 和 `memory_forget`。

### 从源码安装

```bash
git clone https://github.com/YhVgYe98/rag-mem.git
cd rag-mem
npm install
node scripts/download_models.mjs
```

然后在“插件”页点“添加插件”，选择仓库目录。本地目录以链接方式安装，修改源码后需要重新加载或重启 DSH。

## 配置

插件配置按组组织，DSH 会用 schema 校验。`designVersion: 2` 是推荐模式；`designVersion: 1` 是早期内置的 legacy 模式，只用于兼容旧配置。

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `designVersion` | `1` | `2` 使用蒸馏、L1 维护和 core 流水线；bundle patch 默认设为 `2` |
| `autoInject` | `true` | 自动注入总开关；`false` 时只保留工具和面板 |
| `distill.provider` / `distill.model` | 空 / 空 | v2 后台 LLM 路由；两项必须同时设置 |
| `distill.everyTurns` | `5` | 每完成多少轮触发一次蒸馏 |
| `distill.windowMaxTurns` / `windowMaxChars` | `12` / `12000` | 单次蒸馏窗口上限 |
| `distill.maxFacts` / `maxChars` | `3` / `160` | 单次最多原子数 / 单条正文上限 |
| `inject.admission` | `all` | `all` 保留重排后按条数取；`threshold` 先按各层 `minScore` 过滤 |
| `inject.seedL1MaxItems` / `seedL0MaxItems` | 继承周期条数 | 本会话第一条可见 memory 块的 L1 / L0 条数 |
| `inject.everyTurns` | `1` | 首块之后每隔多少个用户轮尝试一次周期注入 |
| `inject.l1MaxItems` / `l0MaxItems` | `8` / `8` | 每次周期注入的 L1 / L0 条数；`0` 关闭对应通道 |
| `core.maxItems` | `24` | core 容量和每轮注入条数；`0` 关闭 core |
| `core.admission` | `llm-review` | `llm-review` 用 LLM 做质量门槛；`evidence` 按证据全局排序 |
| `pipeline.leaseMs` / `maxAttempts` / `retryBackoffMs` | `600000` / `3` / `30000` | 后台任务租约、单任务 LLM 调用上限和重试退避 |
| `maintenance.everyDistills` / `everyHours` | `4` / `24` | L1 维护的触发间隔 |
| `maintenance.index.storageDir` | `~/.dsh/storages/memory` | 数据库和向量文件目录 |
| `maintenance.index.modelsDir` | `~/.cache/rag-mem/models` | 本地模型缓存目录 |
| `maintenance.index.threads` | `3` | ONNX 线程数 |
| `maintenance.capture.subagents` / `redact` | `false` / `true` | 是否采集子代理会话 / 出口脱敏 |

其余字段和默认值见 [docs/DESIGN-v2.md](docs/DESIGN-v2.md) 的配置章节。

## 工具

- `memory_search(query, k?)`：显式搜索历史原文和知识原子。它不受自动注入节奏限制，也不排除当前会话。
- `memory_forget(turn_id)`：按 turn 删除历史原文、分块和引用该 turn 的派生知识。用户明确要求忘记时才使用。

自动注入由插件在每轮 pre-step 完成。core 走 systemPrompt 的 `memory:core` 段；L1 与 L0 写入一条带 `source` 的 UserMessage。L0 自动召回会跳过当前会话，L1 只跳过已注入的原子 id 和 core 成员。

## 数据

- `storageDir/memory.db`：turn、chunk、knowledge、knowledge_audit、pipeline_jobs、distill_cursor 等表。
- `storageDir/vectors-<embed_ver>.f32`：平铺的 384 维向量文件。
- 首次以 v2 打开旧库时，插件会在同目录生成 `memory.db.pre-v2-<ISO>-<pid>-<uuid>.bak`，然后原地迁移。

## 命令

```bash
# 检查或下载模型
node scripts/download_models.mjs --check
node scripts/download_models.mjs

# 查看记忆库状态
node scripts/status.mjs

# 检查知识原子
node scripts/knowledge.mjs stats
node scripts/knowledge.mjs list

# 离线检索
node scripts/query.mjs "上次怎么解决构建失败的" --k 5

# 端到端自检（临时目录，加载真实模型）
node scripts/selftest.mjs
```

脚本默认使用 `~/.cache/rag-mem/models` 和 `~/.dsh/storages/memory`。可以用环境变量 `RAG_MEM_MODELS_DIR`、`DSH_MEMORY_MODELS_DIR`、`EMBED_DIR`、`RERANK_DIR`、`MEMORY_DIR` 覆盖。旧的环境变量名 `DSH_MEMORY_MODELS_DIR` 仍然兼容。

## 开发与测试

```bash
npm test
node --check lib/index.js
```

测试使用 `node --test`，共 330 项，覆盖采集、切块、索引、检索与重排、注入准入与配额、v2 蒸馏、L1 维护、core 准入、迁移和标准插件清单。

## 已知限制

- 模型文件不随插件分发，首次使用前必须下载；插件运行时不联网，也不会自动下载模型。
- 后台蒸馏和 core 质量依赖配置的模型路由；未配置时 L0 检索、已有 L1 与 core 仍可用。
- 更换 embedding 模型后，旧向量和知识原子的 `embed_ver` 不一致，无法直接召回；当前没有自动重嵌入脚本。
- 自动注入的 L0 召回排除当前会话；L1 和显式 `memory_search` 不按来源会话过滤。
- 早期 legacy 模式的说明、操作和取舍保存在 [docs/LEGACY.md](docs/LEGACY.md)。

## 设计文档

- [docs/DESIGN-v2.md](docs/DESIGN-v2.md)：当前 v2 的读路径、写路径、core、迁移与配置。
- [docs/DESIGN.md](docs/DESIGN.md)：legacy 模式与原始 RAG 层设计。
- [docs/DESIGN-BACKLOG.md](docs/DESIGN-BACKLOG.md)：后续设计方向草案。
- [docs/MEMORY-MODEL.md](docs/MEMORY-MODEL.md)：记忆领域模型与配置分组。
- [docs/schema.sql](docs/schema.sql)：数据库 schema。
