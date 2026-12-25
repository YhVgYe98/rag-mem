# 记忆领域模型

配置和实现按四个顶层 API 组织，而不是按模块字段平铺：

| API | 时机 | 对象 | 职责 |
| --- | --- | --- | --- |
| seed | 会话第一个成功注入的 turn，一次 | 起始块、raw、knowledge | 起始块、seed raw、seed 知识 |
| cycle | 每个 turn 的 pre-step | raw、knowledge | raw / knowledge 两个同构 channel 按 everyTurns + k 注入 |
| distill | 每 N 个完成 turn，后台 | 对话 → knowledge | 抽取、判重、ADD/UPDATE/DELETE/NOOP、审计、cursor |
| maintenance | 手动 / 事件 / 后台 | raw、索引、反馈、状态 | query、forget、rewind、capture、index、feedback、ops、lifecycle |

## 对象

- **raw turn**：append-only 原文，状态 active/skipped/rewound/forgotten。
- **索引**：chunk + vector + meta，可重建。
- **knowledge atom**：蒸馏出的原子，含 scope/type/context/source_turns/embedding。
- **反馈/审计**：knowledge_like、knowledge_review、knowledge_audit。
- **调度状态**：distill_cursor、session log 里的 source envelope、tool presentationMeta。
- **起始块视图**：从知识原子实时选出的 [startup]，不单独持久化。

## 配置

~~~yaml
seed:
  enabled: true
  startupK: 5
  rawK: 5
  knowledgeK: 5

cycle:
  enabled: true
  maxChars: 4000
  raw:
    enabled: true
    everyTurns: 1
    k: 5
    minScore: 1
  knowledge:
    enabled: true
    everyTurns: 2
    k: 5
    minScore: 0
    rerank: true
    review:
      reasoningEffort: low
      timeoutMs: 8000
      contextTurns: 2

distill:
  enabled: true
  everyTurns: 5
  windowTurns: 5

maintenance:
  capture:
    subagents: false
    redact: true
  index:
    threads: 3
  feedback:
    likeHalfLifeDays: 30
~~~

raw 和 knowledge 都是 cycle 下的 channel，使用同一套 enabled / everyTurns / k / minScore 结构；raw 默认每 1 轮，knowledge 默认每 2 轮。seed 是一次性策略，不属于 cycle；起始块是 seed 的视图，不是周期 channel。`cycle.raw.enabled=false` 只关闭按轮 raw，不影响 `seed.rawK`；`cycle.knowledge.enabled=false` 同理只关闭周期知识，`seed.knowledgeK` 与起始块仍执行。`seed.enabled=false` 关闭全部自动注入；`cycle.enabled=false` 只关闭 seed 之后的周期通道，一次性 seed 与起始块仍执行。旧的 `knowledgeAutoInject=false` 仍是全局知识开关，会同时关闭起始块、seed 知识和周期知识。

旧平铺键（如 perTurnK、knowledgeEveryTurns）仍被兼容：`Config` 校验会补分组默认值，`normalizeConfig()` 最后重放显式平铺键，因此旧 profile 的显式值不会被默认值覆盖。同一配置同时写分组键和平铺键时，显式平铺键覆盖同名字段；但 `enabled` 开关仍会门控对应通道（例如 `cycle.raw.enabled=false` 会清掉 `perTurnK`）。新 profile 只用分组结构。
