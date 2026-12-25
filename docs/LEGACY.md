# dsh-memory（历史 README）

> 本文归档自 0.5.8 的 README，描述 legacy 模式、旧版操作和当时的部署状态。当前插件名、安装方式与推荐模式见根目录 [README.md](../README.md) 和 [DESIGN-v2.md](DESIGN-v2.md)。

本机历史对话的本地记忆插件（DSH 平台）。检索/重排推理在本进程内完成（onnxruntime-node + tokenizers），不依赖容器或检索服务；知识蒸馏与审查走 DSH 的模型路由。向量模型权重不随插件分发，首次安装时按 `models.lock.json` 从 Hugging Face 下载并校验 SHA-256。

> 当前 live profile 使用 `designVersion: 2`。v2 把 LLM 全部移到后台写路径（蒸馏 → L1 维护 → core），读路径只做本地 RAG 和 cross-encoder；完整设计、字段、迁移和配置见 [docs/DESIGN-v2.md](docs/DESIGN-v2.md)。下面“legacy 模式”及其后的蒸馏段落描述 `designVersion: 1` 的旧路径；v2 不按那些段落工作。
>
> v2 运行要点：`turn/end` 只落 L0；蒸馏、L1 维护和 core 整理在全局单 worker 后台执行；core 是 `knowledge.core_rank` 的 1..`core.maxItems` 子集，走 systemPrompt 稳定段；L1/L0 由 pre-step 追加一条带 `source` 的 UserMessage。读路径 0 次 LLM，`memory_search` 也只做本地 embedding/rerank。记忆全局共享，不按 workspace 分库；`memory_forget` 在 v2 是硬删除。旧 `scope/context/type/importance` 只做迁移兼容；超过 160 字符的旧原子会截断、审计，并让旧向量失效，下一次 L1 维护补算。
>
> 如果 openStore 在备份之后迁移失败，插件不会注册工具，日志会给出自动备份路径（`memory.db.pre-v2-<ISO>-<pid>-<uuid>.bak`）；如果备份本身失败（只读目录、磁盘满），不会产生备份。先停 dsh、保留失败库和可能的备份，再按日志恢复；不要在失败库上手工删表。

## legacy 模式（designVersion=1，已实现）

本轮把知识原子从“只在 seed/自动注入里出现”提升为统一可读记忆，详细设计见 [docs/DESIGN.md](docs/DESIGN.md)：

- **维护归插件**：知识更新/删除/点赞/排序/注入门槛/审查都由插件做；模型拿到的 knowledge 原子（起始块除外）都经过审查，raw 原文仍按现有链路返回。
- **统一读取**：`memory_search` 返回 `items`（原文）+ `knowledge`（原子，带 id/text/type/context/importance/score/created_at）；seed/自动注入共用同一套召回和去重原语。
- **审查**：seed、自动注入、手动搜索在返回/注入前同步送快模型审查，输出“不相关/相关/相关且有用”三档；蒸馏沿用自身的抽取 + 判重作为审查，不再额外加一轮。起始块不审查、不打分。
- **起始块**：会话首次注入时生成，抬头为 `[startup]`，类似 MEMORY.md 的常驻视图；只按数量 n 约束，按时间衰减点赞热度选；不算已召回，仍可被普通搜索/注入/点赞。
- **点赞只影响起始块**；带时间戳、随时间衰减；无负反馈。
- **手动搜索不避让自动注入**：agent 显式搜索应拿到当前最相关结果；反向自动注入要避让手动结果。
- **不依赖 billion-context**：按普通上下文压缩工作。

以下“当前”条目描述工作区实现；与本节冲突时以本节为准。

- 采集：每个对话型 `user/message` 开一条 turn（`turn/end` 兜底 flush），把该轮 user + assistant 文本写进 SQLite（append-only，唯一事实源）；子代理会话默认不采集。
- 索引：切块前先关掉 tokenizer 自带的 512 token 截断，再按 256 token 窗口 / stride 224 切**整段** turn（`char_start/char_end` 是 UTF-16 下标）→ `hs-embed-1` 嵌入（384 维，向量落在平铺 `.f32` 文件）。切块与嵌入都可中断续跑。
- 召回：chunk 余弦 → 按 turn 取 max → 按稠密分数逐窗口（200 个 turn 一批）取元数据、过滤（当前会话 / 已注入 / 低信息）→ top-20 的**整段 turn 原文**过 `hs-rerank-1` 交叉编码器 → top-k。注入前用 `snapToNatural` 收到段落/句末边界，绝不硬断代码围栏和表格。
- 注入位置：每次注入都**追加到本步 `messages` 末尾**（日志实测落在本步 user prompt 之后、`time-context` 之前），不是"system 之后"；这个顺序由监听器注册顺序决定，不是契约。
- seed：会话里**第一个成功注入的 turn** 先插入 `seed.startupK` 条起始块（默认 5，不走审查/预算），再检索 `seed.rawK` 条原文 + 经审查的 `seed.knowledgeK` 条知识（默认各 5；要过低信号、3 s 预热等前置，raw 命中再按 `cycle.raw.minScore` 过滤，所以可能不是会话第 1 轮）。预热未就绪时整轮不注入，下一轮重试，**不会**只用起始块把会话标成已 seed。之后每 `cycle.raw.everyTurns`（默认 1）轮检索 `cycle.raw.k` 条原文（默认 5），知识改为 seed/auto pending 重试或每 `cycle.knowledge.everyTurns`（默认 2）轮审查一次、每次最多 `cycle.knowledge.k` 条。raw 与 knowledge 的预算/审查失败回退分开。
- 预算：raw + 审查后知识块总字符 ≤ `cycle.maxChars`（默认 4000，含抬头），超出时先丢最低分的原文条目、再丢最低分的知识条目；默认配置下至少保留 1 条，但单条本身超过预算时整块放弃。起始块另有数量上限，不计入该预算。
- 门槛：注入前逐条按 rerank 分数过滤（默认 `cycle.raw.minScore: 1`；本机实测相关 2.2–9.2、无关 −4.5…−7.0）。
- 状态：seeded / 已用 turn 与知识从会话**可见**日志推导 —— 注入块信封 `source.turns`/`source.rawAt`/`source.knowledge`、工具 `presentationMeta`，以及旧块正文里的 `[turn:<id>]`；被 rewind 或 compaction 遮蔽的块不再算，必要时重新 seed。不落额外状态表，重启、续会话不重复。审查完成但 0 条通过、或全部被预算裁掉时没有消息可携带 `knowledgeAt`，插件在当前进程内记住该周期，避免同一周期反复审查；进程重启后最多重跑一次。
- rewind：dsh 的 rewind 不截断日志，而是追加一条 `source.kind='dsh-rewind'`、带 `surfaceOp={op:'replace',startSeq,endSeq}` 的 user 消息。插件识别它，把区间内对话型 user 消息对应的 turn 标 `state='rewound'`（chunk 同步，原文保留），不再召回。重发同一问题（即使文本逐字相同）会作为新的 active turn 采集，旧行保留为 rewound 历史。rewind 只处理 raw turn；由这些 turn 蒸馏出的知识原子不会自动删除——它们可能已被后续证据引用，确需删除时用 `memory_forget` 或走知识层维护。
- 遗忘：`memory_forget(turn_id)` 软删一条：`state='forgotten'` + 删除其 chunk（向量文件留洞），原文不物理删除；同时整条删除 `source_turns` 命中该 turn 的派生知识原子（审计保留旧文本，即使该原子另有其他来源），避免原文忘了但知识仍被注入。turn 行不存在时不清理知识；已 forgotten 的 turn 会重试一次知识清理（上次清理可能在 raw 提交后失败）。`updated_at` 早于该 turn 的原子会跳过，防止 SQLite rowid 复用把旧原子误算成新 turn 的证据；被蒸馏 UPDATE 合并过的新证据 `updated_at` 在 turn 之后，仍会被删除。导入数据若 `turn.ts` 为空，时间守卫会关闭（退化为不做复用保护）。只在用户明确要求"忘掉"时使用。
- 脱敏：`maintenance.capture.redact` 默认开，在**出口**（自动注入正文、`memory_search` 的返回/展示）把 Bearer、`sk-`/`ghp_`/`gho_`/`github_pat_`/`xox`、`password=`/`secret=`/`api_key=`/`access_token=` 赋值替换成 `[REDACTED]`，私钥块替换成 `[REDACTED PRIVATE KEY]`；库内保留原文。
- 子代理：`maintenance.capture.subagents=false`、`cycle.injectSubagents=false` 默认；实时采集与自动注入都跳过 `header.origin='subagent'` 的会话。
- 去重：上下文里已有的 turn、此前注入过的 turn（id 在 `source.turns` 信封里，不进 prompt）、逐字/近似重复（FNV + 3-gram Jaccard ≥ 0.9，含跨轮 `avoidTexts`）都不会进入注入。
- 低信号提示：`继续` / `ok` / `好的` / 单字这类没有检索意图的输入，自动注入整轮跳过（`memory_search` 不受影响）。
- 此外还有两道内容过滤：`继续` 却没回复的"低信息 turn"不进候选；整段 passage 就是本 prompt 回显（≤ prompt+20 字符且包含 prompt）直接丢弃。
- 锚定查询（默认开）：提示短于 8 字符时，拼上上一条 assistant 回复的末尾（600 字符）再检索。
- 建索引时就过滤无信息窗口：不足 8 字符的窗口不嵌入；整轮都这么短的 turn 标 `skipped`。
- 会话隔离：自动注入不召回当前会话；手动工具照常可用。
- 索引地基：SQLite busy timeout 5 s；向量 append 与 chunk 行 / meta 在同一个 `BEGIN IMMEDIATE` 里提交；每个嵌入批次前对账（尾部孤儿行截断、文件短于引用直接报错）；warm 失败会重试、3 s 超时只跳过该轮；`embed_ver` 与当前模型不一致时拒绝旧索引并告警。

## 知识蒸馏（0.2 新增，仅 legacy 模式）

> `designVersion: 2` 不使用这里的“抽取 + 判重”两段式，也不使用 review/likes/startup 块；v2 见 [docs/DESIGN-v2.md](docs/DESIGN-v2.md)。

原始 turn 是"说过什么"的事实地基，但整段原文注入很贵。0.2 在它之上加了一层**知识原子**：

- 触发：每个会话每完成 `distill.everyTurns`（默认 5）轮，在 `turn/end` 后启动一次后台蒸馏；窗口取游标之后**最老**的 `distill.windowTurns`（默认 5）个未蒸馏 turn（oldest-first），**完整保留每轮可见文本**，不按单轮 1500 字/批 8000 字截断。正常每 5 轮触发时取的就是最近 5 轮；积压时先补最老，不跳过旧证据。游标只推进到实际进入 prompt 的最后一个 turn（含空 turn）。后台任务不阻塞回合、不写 session。
- 抽取：用**当前会话的模型路由**（登录`request/header` 里折叠出的 provider/model，可用 `distill.provider`/`distill.model` 覆盖；推理强度用 `distill.reasoningEffort` 配置，默认不继承会话自己的推理强度）在隔离上下文里生成至多 `distill.maxFacts`（默认 3）条原子知识，每条知识（正文 + 可选 context）合计 ≤ `distill.maxChars`（默认 160）字。context 表示适用范围/条件，只在该窗口明确给出时填写，不强制项目/板卡/版本字段，也不允许编造；正文优先占用预算，剩余空间不够时 context 会被省略。context 会作为 `text\ncontext: ...` 的一部分参与知识 embedding（同正文不同 context 可区分），并参与注入 rerank。超长会带着"上次 N 字"反馈重新生成，最多 `distill.retries` 次；仍超长的条目丢弃并记 warning，不截断保存。
- 判重：候选各自用本地 embedding 检索同作用域（workspace）最近的 `distill.neighbors`（默认 5）条已有知识；**没有任何近邻时直接 ADD，不再调 LLM**。有条目接近时，把候选 + 各自邻居放进一个全新上下文，让模型输出 ADD / UPDATE / DELETE / NOOP；UPDATE 保留 id、旧文本进审计，DELETE 是硬删 + 审计旧文本。
- 状态：`distill_cursor(session_id, last_seq)` 持久化游标；成功、`no-facts`、窗口过小都会推进游标；LLM/embedding 暂时失败不推进，下一轮重试。同一时刻全局只跑一个蒸馏任务。
- 读路径（本轮）：seed 与周期注入用同一个 query embedding 取同作用域原子；`cycle.knowledge.minScore` 只做候选预筛（默认 0，不再把 0.55 当最终门槛），候选池取 3×（10–50）→ `hs-rerank-1` → 同步审查（irrelevant/relevant/relevant_useful）→ top-k。`relevant` 注入不点赞，`relevant_useful` 注入并记点赞；审查失败/超时该轮知识置空，raw 不受影响，自动注入下一轮按原通道重试（`source.knowledgePending` + `knowledgePendingSource`：seed 失败仍用 `seed.knowledgeK`，auto 失败用 `cycle.knowledge.k`）；手动搜索只返回 raw。审查路由优先 `distill.provider`/`distill.model`，否则用 pre-step 捕获的 `modelSelection`（全新会话首轮尚未写 `request/header`），再退回日志最后一条请求。`cycle.knowledge.rerank=false` 可退回纯余弦排序。`memory_search` 现在同时返回 `items` 和审查后的 `knowledge` 两段；knowledge 字段为 id/text/type/context/importance/score/created_at/updated_at。注入格式为 `[N] [type | YYYY-MM-DD | context: ...] text`，日期取 `created_at`，context 为空时省略。本会话注入过的 raw id 记在 `source.turns`、原子 id 记在 `source.knowledge`；起始块 id 记在 `source.startBlock`，不算已召回。`seed.enabled=false` 关闭整条自动注入；`cycle.knowledge.enabled=false` 只关闭周期知识刷新，seed 知识/起始块仍按 `seed.*` 执行，手动 `memory_search` 仍返回知识。
- 起始块：会话首次注入时，按衰减后的点赞热度取 top-`seed.startupK`（默认 5）原子，抬头 `[startup]`；冷启动无点赞时按 importance + 最近创建时间排序。只按原子条数约束，不计入 `cycle.maxChars`，不审查、不打分；其中的原子不算本会话已召回，仍可被普通搜索/注入/点赞。首次读取失败时 `source.startupPending` 标记，后续轮补发。
- 存储：`knowledge`（原子 + 可选 context + 向量 BLOB + scope/type/importance/source_turns/created_at）、`knowledge_audit`（每次 add/update/delete 的旧/新文本与模型）、`knowledge_like`（每次点赞的 atom/session/source/ts）、`knowledge_review`（每次审查的 atom/session/source/label/query/model/ts）、`distill_cursor`。UPDATE 可改 text/context；DELETE 只动原子，原始 turn 永远不动。
- 查看：`node scripts/knowledge.mjs stats|list|show|audit|export`。
- 成本：5 轮一批（完整可见文本）≈ 4–9k tokens（抽取 + 批量判重，含偶发重试）；1000 轮 ≈ 0.8–1.8 M tokens，与 hindsight 的后台成本不在一个量级。
- 换 embedding 模型会让旧原子不可检索（`embed_ver` 不匹配时跳过）；当前没有自动 re-embed 脚本，换模型后需要重建知识层（见已知限制）。

## 冷启动：导入 Hindsight（0.3 新增）

新装的库默认是空的。如果本机已经有 Hindsight（self-hosted HTTP API，默认 `http://127.0.0.1:9177`，bank `dsh`），可以用 `scripts/import_hindsight.mjs` 把它的**知识页**和**原始对话**分别灌进本插件：

- **知识**：`GET /mental-models` 的 5 个知识页（markdown 综合文本）→ 按标题/句子/短语切成 ≤ `--max-chars`（默认 100）字的原子，写入 `knowledge` 表，`scope=global`，类型按页名映射成 `decision`/`procedure`/`fact`；嵌入用本地 `hs-embed-1`，`embed_ver` 取模型目录名。
- **原始对话**：`GET /documents` 里 `chat/dsh`（JSONL，每行一条消息）与 Hermes platform（desktop/cli/telegram，每行一个消息数组）的会话 → 解析成 user+assistant turn 写入 `turn` 表；纯文本笔记、`MEMORY.md`/`USER.md` backfill、非对话文档跳过；重复 turn 自动跳过。
- 参数：`--api-url`/`--bank`/`--storage`/`--models-dir`/`--only all|knowledge|conversations`/`--knowledge-scope`/`--max-chars`/`--threads`/`--batch`/`--dry-run`。导入幂等：原子按规范化文本 hash 去重（hash 不再带 scope），turn 按 session/turn 去重，可重复跑。
- 导入后必须跑一次 `index_bulk.mjs`（知识原子在导入时已嵌入，turn 需要切块 + 嵌入）；不跑则 turn 不可检索。
- 读路径：自动注入时知识检索的 scope 是 **[`当前 workspace`, `global`]**，所以 `global` 的导入知识参与每个 workspace 的召回；后台蒸馏的近邻检索同样跨这两个 scope，UPDATE/DELETE 允许命中 `global` 原子。
- 实验库实测（2026-11-19，独立实验库，不是 live 库）：5 页 → 2,124 个原子；238 个 document → 164 个会话候选 → 145 会话 / 861 turn；切块 2,317 chunk / 1.48 M 字符，嵌入约 33 s（12 线程）。live 库未保留这批 `global` 原子（见“现状”）。
- 局限：知识页是综合后的 markdown，切分是启发式，可能切出半句/短语（首字母会被大写、尾部标点会去掉）；Hindsight 里另有约 9.9k 条原子 memories（world/experience/observation），本次没有导入，需要时可以先导出为文档再走 `--only knowledge` 的同类导入。

## 模型

模型权重不进仓库、不进 npm 包；`models.lock.json` 固定仓库、revision、文件 URL、大小和 SHA-256。

| 用途 | 模型 | revision | 下载 |
| --- | --- | --- | --- |
| 嵌入（384d ONNX） | `hindsight-ai/hs-embed-1` | `3164caa4db95a03faac8a327f914f7c8f42d2f98` | https://huggingface.co/hindsight-ai/hs-embed-1 |
| 交叉编码器重排 | `hindsight-ai/hs-rerank-1` | `927f5be31280298a51cf29af8a29cb111ed812c5` | https://huggingface.co/hindsight-ai/hs-rerank-1 |

```bash
# 默认缓存：~/.cache/dsh-memory/models
node scripts/download_models.mjs
# 可选：自定义目录 / 只检查缓存 / 只装一个
node scripts/download_models.mjs --models-dir ~/.cache/dsh-memory/models
node scripts/download_models.mjs --check
node scripts/download_models.mjs --only embed
```

下载脚本逐个文件校验大小和 SHA-256，校验失败不会落到目标路径；已存在且校验通过的文件会跳过。插件运行时不联网，也不会自动下载。

## 安装

```bash
# 1) 安装本插件的两个运行时依赖（onnxruntime-node / tokenizers）
npm install --omit=dev --omit=peer

# 2) 下载并校验模型
npm run download-models
```

`@deepseek-ai/*` 是 dsh 提供的 peer dependency，不应由插件重复安装；开发/试用时把 dsh 自己的 `@deepseek-ai` 目录软链到本仓库的 `node_modules/@deepseek-ai`。外部试用包（不在本仓库）的 `install.sh` 会自动做这一步。

必须在 `~/.dsh/profiles/<profile>/cordis.patch.yml` 注册才会被 dsh 加载（参考同文件 tool-ssh-remote 条目）：

```yaml
  - insert:
      - id: tool-memory
        name: "./plugins/dsh-memory/lib/index.js"
        config:
          threads: 3
          # 默认值；外部试用包的 install.sh 会写成实际绝对路径，本仓库需手工调整
          modelsDir: "/home/you/.cache/dsh-memory/models"
          embedModel: "hindsight-ai/hs-embed-1"
          embedRevision: "3164caa4db95a03faac8a327f914f7c8f42d2f98"
          rerankModel: "hindsight-ai/hs-rerank-1"
          rerankRevision: "927f5be31280298a51cf29af8a29cb111ed812c5"
```

`./plugins/dsh-memory` 是指向本仓库的软链。改配置后需要**重启 dsh**；改 `.js` 也必须重启（HMR `root: []` 只热更配置，不热更插件源码）。

### v2 配置（当前 live profile；省略项使用默认值）

```yaml
        config:
          designVersion: 2
          distillProvider: "deepseek"
          distillModel: "deepseek-flash"
          distillTimeoutMs: 120000
          autoInject: true
          core: { maxItems: 24, admission: "llm-review", candidateItems: 30, maxChanges: 3, maxTokens: 1200, timeoutMs: 120000 }
          inject: { admission: "all", seedL1MaxItems: 8, seedL0MaxItems: 8, everyTurns: 5, l1Candidates: 20, l1MaxItems: 4, l1MinScore: 0, l0Candidates: 20, l0MaxItems: 4, l0MinScore: 0, l0MaxCharsPerItem: 2000 }
          pipeline: { leaseMs: 600000, maxAttempts: 3, retryBackoffMs: 30000, startupMaxSessions: 20 }
          maintenance: { everyDistills: 4, everyHours: 24, maxCandidates: 20, maxChanges: 10, neighborK: 5, timeoutMs: 120000, maxTokens: 2000 }
```

首次以 v2 打开旧库会在同目录生成 `memory.db.pre-v2-<ISO>-<pid>-<uuid>.bak` 备份，然后原地迁移；失败会回滚。备份本身失败（只读目录、磁盘满）时不会生成备份。`core.maxItems: 0` 关闭 core，`inject.l1MaxItems: 0` / `inject.l0MaxItems: 0` 分别关闭周期 L1 / L0。

首轮计数和对话中计数可以分开配置：`inject.seedL1MaxItems` / `inject.seedL0MaxItems` 用于本会话第一条可见 memory 块；不设置时分别继承 `inject.l1MaxItems` / `inject.l0MaxItems`。首块产生后，每 `inject.everyTurns` 个用户轮尝试一次周期注入，默认 `1` 表示每轮；例如首轮在第 1 轮、`everyTurns: 5`，下一次尝试在第 6 轮。首轮计数为 0 表示该层首轮不注入；两层都为 0 时首轮不产生块，周期仍从首轮起算。core 不受这个节奏影响，仍按 `core.maxItems` 每轮进入 systemPrompt。

v2 的准入和配额分开：`inject.admission: "all"`（默认）保留原有“重排后取前 N 条”的行为；`"threshold"` 先按 `inject.l1MinScore` / `inject.l0MinScore` 过滤，再按条数取。core 的 `core.admission: "llm-review"` 是默认的质量门槛；`"evidence"` 不调用 LLM，对全部 eligible 原子按证据排序。准入阶段不接收条数上限，配额只做 `takeFirstN`。

v2 的自动召回只在 L0 排除当前会话：L0 按 `session_id` 过滤，和旧版一致；L1 知识不按来源会话过滤，只按 atom id、已注入 id 和 core 过滤；core 是跨会话稳定段，也不过滤。短于 8 字符的提示会把上一条可见 assistant 回复的末尾 600 字符拼到 query 前再检索；当前会话已注入 turn 的原文还会作为 L0 跨轮去重输入，避免不同 turn 的近似复读。显式的 `memory_search` 不受自动通道的会话过滤，仍然按调用者给的 query 查全库。

## 命令

```bash
# 全量切块 + 嵌入（可续跑；环境变量 MEMORY_DIR/EMBED_DIR/THREADS/BATCH/DIM/EMBED_VER/MIN_CHARS）
nice -n 19 node scripts/index_bulk.mjs

# 容量与进度
node scripts/status.mjs

# 一次性导入 pi / opencode / dsh 历史（幂等；建议停 dsh 后执行）
# 源目录可用 PI_SESSIONS_DIR / OPENCODE_DB / DSH_SESSIONS_DIR 覆盖，库目录用 MEMORY_DIR
node scripts/import_legacy.mjs

# 冷启动：从本机 Hindsight HTTP API 导入知识页（→ 知识原子）和原始对话（→ turn）
node scripts/import_hindsight.mjs --dry-run                    # 只统计，不写库
node scripts/import_hindsight.mjs --only knowledge             # 5 个知识页 → 原子
node scripts/import_hindsight.mjs --only conversations         # 238 个 document → turn
node scripts/import_hindsight.mjs                              # 两类一起
# 导入的 turn 还要切块 + 嵌入（导入知识原子时已当场嵌入）
MEMORY_DIR=~/.dsh/storages/memory node scripts/index_bulk.mjs

# 单测（318 项）
node --test test/

# 折叠历史库中同一文本的多条 active turn（默认 dry-run；--apply 才删除；先备份 DB）
# 只删多余 active；rewound/forgotten 历史副本保留，并建立 active-only 部分唯一索引
node scripts/dedupe_turns.mjs
node scripts/dedupe_turns.mjs --apply

# 端到端自检：临时目录里跑通 capture → chunk → embed → 注入 → 工具注册（会加载真模型）
node scripts/selftest.mjs

# 离线 raw 召回诊断：dense + rerank + 去重（不含知识审查/知识段），不脱敏，不启 dsh
node scripts/query.mjs "怎么解析 dsh 的 zstd 会话文件" --k 5

# 注入可见性审计：只读扫 ~/.dsh/sessions 下的会话日志，不碰 DB、不加载模型
node scripts/recent_injections.mjs --limit 20
```

## 配置（Config）

顶层 API 与配置分组见 [docs/MEMORY-MODEL.md](docs/MEMORY-MODEL.md)。

legacy（`designVersion: 1`）配置按四个顶层 API 分组：`seed`、`cycle`、`distill`、`maintenance`。v2 另用 `core`、`inject`、`pipeline`；`seed` / `cycle` 的轮次注入开关在 v2 不生效。旧的平铺键仍被代码兼容：cordis 用 `Config` 校验时会填入分组默认值，`normalizeConfig()` 会在最后重放显式的平铺键，所以旧 profile 不会被默认值覆盖。同一份配置同时写分组键和平铺键时，显式平铺键覆盖同名字段；但 `enabled` 开关仍按语义门控通道（例如 legacy 的 `cycle.raw.enabled=false` 会把 `perTurnK` 置 0）。新 profile 只用分组结构。

### seed

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `seed.enabled` | true | 自动注入总开关；false 时 seed 与周期通道都不注册 |
| `seed.startupK` | 5 | 起始块原子条数；0 关闭起始块 |
| `seed.rawK` | 5 | seed 轮 raw 原文条数 |
| `seed.knowledgeK` | 5 | seed 轮审查后知识条数 |

### cycle

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `cycle.enabled` | true | 是否启用 seed 之后的周期 raw/知识通道；一次性 seed 与起始块不受影响 |
| `cycle.injectSubagents` | false | 是否给子代理会话注入 |
| `cycle.maxChars` | 4000 | raw + knowledge 单块总字符上限；起始块不计入 |
| `cycle.raw.enabled` | true | 按轮 raw 通道；false 时只停周期 raw，`seed.rawK` 仍执行 |
| `cycle.raw.everyTurns` | 1 | 每多少个对话 turn 注入一次 raw |
| `cycle.raw.k` | 5 | 每次 raw 条数；0 关闭按轮 raw |
| `cycle.raw.minScore` | 1 | raw 的 rerank 分数下限 |
| `cycle.raw.pool` | 20 | 送交叉编码器的不同 turn 数 |
| `cycle.raw.maxCharsPerItem` | 2000 | 每条 raw 段落截断字符数 |
| `cycle.raw.rerankMaxChars` | 1000 | 送重排的 turn 原文截断字符数 |
| `cycle.raw.rerankQueryMaxTokens` | 96 | 重排对 query 侧 token 预算 |
| `cycle.raw.anchorQuery` / `anchorMaxChars` / `anchorBelowChars` | true / 600 / 8 | 短提示锚定 |
| `cycle.knowledge.enabled` | true | 周期知识注入；false 时只停周期刷新，seed 知识/起始块仍按 `seed.*` 执行（与 `cycle.raw.enabled` 只停按轮 raw 对称） |
| `cycle.knowledge.everyTurns` | 2 | 每多少个对话 turn 刷新一次知识 |
| `cycle.knowledge.k` | 5 | 每次知识注入条数 |
| `cycle.knowledge.minScore` | 0 | 余弦候选预筛门槛；0 表示全部交给审查 |
| `cycle.knowledge.rerank` | true | 知识候选池 cross-encoder 重排 |
| `cycle.knowledge.review.reasoningEffort` | low | 审查推理强度；空=路由默认 |
| `cycle.knowledge.review.timeoutMs` | 8000 | 审查超时；输出预算固定 10000 token，失败只影响该轮知识 |
| `cycle.knowledge.review.contextTurns` | 2 | 审查附带最近多少轮上下文 |

### distill

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `distill.enabled` | true | 后台知识蒸馏开关 |
| `distill.everyTurns` | 5 | 每完成多少轮触发一次蒸馏 |
| `distill.windowTurns` | 5 | 一次蒸馏取多少个未蒸馏 turn（oldest-first；完整文本） |
| `distill.maxFacts` / `maxChars` | 3 / 160 | 单次最多原子数 / 单条知识字数上限 |
| `distill.neighbors` / `retries` | 5 / 2 | 判重近邻数 / 重试次数 |
| `distill.extractMaxTokens` / `decideMaxTokens` | 700 / 800 | 抽取 / 判重 token 上限 |
| `distill.provider` / `model` | 空 / 空 | legacy 可选（默认用会话最后一次请求）；v2 两项必须同时设置，缺失时后台 L1 维护和蒸馏不推进；`core.admission=evidence` 的启动整理不依赖 route |
| `distill.reasoningEffort` | 空 | 蒸馏推理强度；空=路由默认 |
| `distill.timeoutMs` | 120000 | 单次蒸馏调用超时 |

### maintenance

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `maintenance.capture.subagents` | false | 采集子代理会话 |
| `maintenance.capture.redact` | true | 出口脱敏 |
| `maintenance.index.storageDir` | `~/.dsh/storages/memory` | 记忆库与向量目录 |
| `maintenance.index.modelsDir` | `~/.cache/dsh-memory/models` | 模型缓存目录 |
| `maintenance.index.embedModel` / `embedRevision` | `hindsight-ai/hs-embed-1` / 固定 | 嵌入模型来源 |
| `maintenance.index.rerankModel` / `rerankRevision` | `hindsight-ai/hs-rerank-1` / 固定 | 重排模型来源 |
| `maintenance.index.embedDir` / `rerankDir` | 空 | 可选本地模型目录覆盖 |
| `maintenance.index.threads` | 3 | ONNX intra-op 线程数 |
| `maintenance.index.minChunkChars` | 8 | 不嵌入的短窗口阈值 |
| `maintenance.index.cpuMemArena` | true | 重排 ONNX scratch 复用 |
| `maintenance.feedback.likeHalfLifeDays` | 30 | 起始块点赞热度半衰期（天）；0 不衰减 |

### inject / core / pipeline（v2）

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `inject.admission` | `all` | 注入准入策略：`all` 保留原行为；`threshold` 按每层 rerank 分数过滤；重排失败时 `threshold` 层不注入，不回退到 cosine 分数 |
| `inject.l1MinScore` / `l0MinScore` | 0 / 0 | `threshold` 策略下 L1 / L0 的准入下限；`all` 忽略 |
| `inject.seedL1MaxItems` / `seedL0MaxItems` | 继承 `l1MaxItems` / `l0MaxItems` | 本会话首块使用的 L1 / L0 配额条数；0 表示该层首轮不注入 |
| `inject.l1MaxItems` / `l0MaxItems` | 8 / 8 | 首块之后每次周期注入的 L1 / L0 配额条数；0 表示关闭对应周期通道 |
| `inject.everyTurns` | 1 | 首块之后每隔多少个用户轮尝试一次周期注入；最小 1 |
| `inject.l1Candidates` / `l0Candidates` | 20 / 20 | 每层送重排的候选数；准入看到全部重排候选 |
| `inject.l0MaxCharsPerItem` | 2000 | snap 后单条 L0 上限；不是总字符预算 |
| `core.maxItems` | 24 | core 容量、core 配额和每轮 systemPrompt 注入条数；整数，0 关闭 core |
| `core.admission` | `llm-review` | core 准入策略：`llm-review` 用 LLM 做质量门槛；`evidence` 对全部 eligible 按证据排序 |
| `core.candidateItems` / `maxChanges` | 30 / 3 | `llm-review` 的非 core 提示词候选 / 单次升、降各上限；当前 core 始终全部进 prompt，不限制配额 |
| `pipeline.leaseMs` / `maxAttempts` / `retryBackoffMs` | 600000 / 3 / 30000 | 后台 worker 租约、LLM 调用上限、退避 |
| `pipeline.startupMaxSessions` | 20 | 启动补跑最近活跃会话数 |

## 检索口径

| 阶段 | 做法 | 依据 |
| --- | --- | --- |
| 打分 | chunk 级余弦 | 窗口比整段 turn 更贴查询（长 turn 尤其） |
| 聚合 | 按 turn 取 max | 优于 top2 平均与等权稀疏融合（mem-eval 实测） |
| 重排 | 整段 turn 原文（先截 1000 字符，再按 token 分预算成对编码：query ≤ 96 token） | 优于窗口级重排（MRR 0.878，973 ms/query）；顺带修掉"长 query 把 passage 挤出窗口→所有候选同分" |
| 截断 | snapToNatural | 段落 > 句末 > 硬截；保护代码围栏/表格 |

## 资源

- 常驻：启动即预热 tokenizer ≈ 315 MB（两模型共享）+ embed 权重；加 reranker 后稳定 ≈ 606 MB RSS，跑过重排后 ≈ 850 MB（ONNX arena）。reranker 首次重排才加载，warm 失败会重试。
- 磁盘：`~/.dsh/storages/memory/{memory.db (~120 MB), vectors-hs-embed-1-onnx.f32 (~80 MB)}`（2026-11-20 全量重切后）。
- 线程：默认 3；批量建索引用 `nice -n 19`，避免抢前台。

## 现状（2026-11-30 本轮实现后）

- 历史库快照（2026-11-20 01:16 全量重切时）：9,559 turn / 21.04 M 字符 / 1,863 个会话（pi 983 / opencode 817 / dsh 63）；按状态：active 9,502、skipped 44、rewound 13。当前 live 库（2026-12-07 只读检查，v2 迁移尚未执行）为 4,074 active turn / 2,588 knowledge / 466 knowledge_audit。
- 索引快照（2026-11-20）：54,294 chunk（全部 indexed），覆盖 9,502 个 active turn；向量文件 54,294 行 / 80 MB，`vec_count` 与文件行数一致。重切验收：active turn 缺失 0、span 未到尾部 0、孤立代理 0。之后新增 turn 由后台 indexer 增量补齐。
- 实测（本机 i7-12700H，3 线程）：重切后 dense 检索（模型已加载，`scripts/query.mjs --no-rerank`）≈77 ms；重排端到端未重测（旧口径 1.0–1.6 s）。本次全量重切 chunk+embed 约 39 分钟，其中嵌入 51,174 个窗口约 33 分钟（≈26 窗口/s）。
- 接入状态：profile `~/.dsh/profiles/web/cordis.patch.yml` 已配置 v2：`designVersion:2`、`distillProvider:deepseek`、`distillModel:deepseek-flash`、`distillTimeoutMs:120000`、`autoInject:true`、`core.maxItems:24`、`inject.l1MaxItems/l0MaxItems:4`、`inject.everyTurns:5`、`pipeline.maxAttempts:3`。当前正在运行的 web 进程可能仍加载旧代码；重启后首次 `openStore` 会在事务内迁移旧库并留下 `memory.db.pre-v2-<ISO>-<pid>-<uuid>.bak`，随后后台补跑蒸馏/L1 维护/core。
- 自检：`node scripts/selftest.mjs` 通过（含 cleanup effect 幂等）；`node --test test/` 318 项全过（检索口径、snap、采集边界、去重、脱敏、会话状态、store 事务、索引对账、重排预算、注入通道、知识存储/检索、蒸馏抽取/判重/oldest-first 窗口与 coveredSeq、Hindsight 导入解析、dry-run 只读）。
- 知识层（live 库，迁移前）：2,588 行、466 条 `knowledge_audit`；来自蒸馏，不是 Hindsight 冷启动导入。冷启动的 2,124 个 `global` 原子只在独立实验库，未写入 live 库。重启后 v2 迁移会截断 10 条超过 160 字符的旧原子、写审计，并让这些旧向量失效。

## 已知限制

- 旧格式注入块（`source` 里没有 `turns`、正文也没有 `[turn:<id>]`）无法恢复用过的 id：评审快照的 33 个注入块中有 7 个是这种。升级后同一会话可能重复注入同样的段落，无法迁移。
- 入口按 `text` SHA-1 去重：同一文本最多保留一条 **active** 行，fork 副本不再增长库；rewound/forgotten 历史副本可以共存（rewind 后重发同一问题会作为新的 active 分支采集）。历史库里多余的 active 重复行用 `node scripts/dedupe_turns.mjs --apply` 清理（chunk 级联删除，保留历史副本），之后 `openStore` 建立 active-only 部分唯一索引。
- seed 仍是 `seed.rawK` 条原文 + `seed.knowledgeK` 条知识；之后每轮只有 `cycle.raw.k` 条原文，知识改由 `cycle.knowledge.everyTurns` 周期刷新。`cycle.maxChars`（默认 4000 字符）会先裁掉原文和知识，所以实际条数可能少于配置值；起始块不计入这个预算。
- 起始块只对"可见日志里还没有 memory 块"的会话生成。升级后已有会话不会补发 `[startup]`；只有 compaction/rewind 把旧 memory 块全部遮蔽后重新 seed，或开新会话才会出现。验收起始块请用新会话。
- 模型文件缺失/损坏导致预热持续失败时，自动记忆整体静默（包括不需要模型的 DB-only 起始块），只在首次失败时告警；修复模型目录后下一轮自动恢复。
- 起始块不按 `embed_ver` 过滤：换 embedding 模型后，旧原子仍可能出现在 `[startup]`（文本可能仍有效），但不会再被普通知识召回命中；需要彻底清旧原子时按知识层重建流程处理。
- 审查完成但无消息可写时，`knowledgeAt` 只记在进程内；重启后同一周期最多重跑一次审查，不会重复注入。pending 跨重启仍靠可见日志里的 `source.knowledgePending`。
- turn 召回仍是全局单库（知识原子按 workspace 作用域隔离，但 turn 段落没有）；`memory_search` 现在返回 `items` + `knowledge` 两段，知识不再只能靠自动注入。
- 历史库里已有的 dsh 子代理 turn（快照 42 个 / 32 个会话）不会自动删除，本次不做数据迁移；`import_legacy.mjs` 对新的导入默认跳过子代理会话。
- 插件用 `storageDir` 配置库目录，脚本用 `MEMORY_DIR` 环境变量；自定义 `storageDir` 后，跑脚本前要同步 `export MEMORY_DIR=<同一目录>`，否则会操作默认库。
- 知识层通常按 workspace 隔离（`project` tag）；若把冷启动导入写进当前库，`global` 原子对所有 workspace 可见，且蒸馏的 UPDATE/DELETE 允许改到 `global` 原子（跨项目共享，删改会互相影响）。换 embedding 模型后旧原子因 `embed_ver` 不匹配会被跳过，暂无自动重嵌入脚本。
- `workspaceTag()` 把 cwd 的 `/` 换成 `-`（`--home-yang-work--`），这个映射不是单射：`/home/yang-work` 与 `/home/yang/work`、`/home/a-b` 与 `/home/a/b` 会落到同一 scope。当前库只观察到前者；改成可逆编码需要迁移已有 `project`/`scope` 值，暂记录为已知限制。
- `rewind` 只遮蔽 raw turn，不删除由被回退分支蒸馏出的知识；知识是跨分支的持久摘要，删除它需要额外证据规则。需要按用户要求忘记时用 `memory_forget`（它会连带删除 `source_turns` 命中的原子）。
- `updateKnowledge()` 在 text/context 内容变化时要求调用方传入新向量，否则返回 `missingEmbedding` 并保持原行不变；只有 importance/source_turns 等元数据更新可以不带向量。这样避免“新文本 + 旧向量”继续参与检索。
- legacy 蒸馏只在 turn/end 触发，会话最后一批不足 `distill.everyTurns` 的 turn 不会蒸馏；v2 由 idle flush（默认 45 秒）和启动补跑收尾，仍没有手动"现在蒸馏"工具。
- 知识审查失败会留下 `source.knowledgePending`，下一轮同步重试；没有退避/失败审计，模型持续不可用时最坏每轮多一次最长 `review.timeoutMs` 的调用。
- legacy 后台蒸馏在 LLM await 期间若用户 `memory_forget` 了窗口内的 turn，仍可能用 await 前的计划把该 turn 写入新原子；v2 在 apply 事务内复核窗口，任一 turn 已成 tombstone 就丢弃整批结果，不再复活。
- 蒸馏窗口按 oldest-first 取 `distill.windowTurns`（默认 5）个未蒸馏 turn，完整保留每轮可见文本（不再按 1500 字/轮、8000 字/批截断）；游标只推进到实际进入 prompt 的最后一个 turn。空 turn 不占预算但会推进游标。`source_turns` 只记录实际进入 prompt 的 turn；LLM/embedding 暂时失败不推进，下一轮重试；`max-tokens` 截断视为该窗口不可用并推进游标（同预算重试必然再次截断，避免永久卡住），需要时调大 `distill.extractMaxTokens`/`distill.decideMaxTokens`。
- 判重质量依赖主模型输出：DELETE 是硬删（审计表保留旧文本），对模型误删的防线是审计 + 后续可人工恢复，不是软删。
- 切块修复与重切（2026-11-19/20）：旧库 chunk 是按修复前的 512 token 截断口径生成的；2026-11-20 01:16 已完成全量重切（54,294 chunk，约为旧索引 2.25 倍）。旧库备份在 `/home/yang-work/dsh-memory-backups/rebuild-20261120-003642/`；重切只清 chunk/向量，turn/knowledge/distill_cursor 未动。

## 设计文档

- `docs/DESIGN.md`：分层、数据模型与索引一致性、检索口径、注入契约、工具、采集与 rewind/forget、已知取舍。
- `docs/DESIGN-v2.md`：当前 v2 实现，读路径、写路径、core、迁移和配置。
- `docs/DESIGN-BACKLOG.md`：尚未定稿的 core 挑选方式和对话中自动注入方向。
- `docs/schema.sql`：turn / chunk / meta + knowledge / knowledge_audit / knowledge_like / knowledge_review / distill_cursor。
