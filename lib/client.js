window.__ModuleLoader__.load({
  id: 'rag-mem',
  factory(require) {
    const React = require('react');
    const h = React.createElement;
    const { useCallback, useEffect, useMemo, useRef, useState } = React;
    const NS = 'rag-mem';
    const API = '/rag-mem/panel/api';

    const ZH = {
      nav: '记忆',
      title: '记忆',
      subtitle: '本地历史与知识库',
      tabStatus: '状态',
      tabRecent: '最近新增',
      tabUsage: '会话使用',
      refresh: '刷新',
      refreshing: '刷新中…',
      retry: '重试',
      loadFailed: '加载失败：{message}',
      loading: '加载中…',
      updatedAt: '更新于 {time}',
      healthOk: '运行正常',
      healthBusy: '后台处理中',
      healthAttention: '需要注意',
      healthError: '存在失败任务',
      issueFailed: '{count} 个任务失败',
      issueMissing: '{count} 条知识缺少嵌入',
      rawTitle: '原始记忆 L0',
      rawMeta: '{turns} 条 · {sessions} 个来源会话',
      rawChars: '{chars} 字',
      rawIndex: '索引覆盖 {pct}% · 待索引 {turns} turn',
      knowledgeTitle: '知识库 L1',
      knowledgeMeta: '生效 {active} 条 · Core {core}/{max}',
      knowledgeDetail: '7 天新增 {recent} · 过期 {expired} · 替代 {superseded}',
      knowledgeMissing: '待嵌入 {count}',
      coreTitle: 'Core 常驻记忆（L2）',
      coreMeta: '{count}/{max} 条 · 每轮常驻系统提示',
      coreEmpty: '暂无 Core 条目',
      coreRank: 'Core #{rank}',
      coreUpdated: '更新于 {time}',
      pipelineTitle: '后台处理',
      pipelineMeta: '排队 {pending} · 运行 {running} · 近 24 小时失败 {failed}',
      pipelineDistill: '待蒸馏 {count} turn',
      pipelineLast: '最近成功 {time}',
      pipelineFailed: '最近失败：{error}',
      kindsTitle: '知识构成',
      sourcesTitle: '原始记忆来源',
      kindDecision: '决策',
      kindFact: '事实',
      kindProcedure: '步骤',
      kindPreference: '偏好',
      kindLesson: '经验',
      systemTitle: '系统信息',
      systemEmbed: '嵌入模型 {model} · {ver}',
      systemRerank: '重排模型 {model}',
      systemVectors: '向量 {count} · 维度 {dim}',
      systemDb: '数据库 {size}',
      systemStorage: '存储目录 {dir}',
      period24h: '24 小时',
      period7d: '7 天',
      period30d: '30 天',
      periodAll: '全部',
      typeKnowledge: '知识原子',
      typeRaw: '原始记忆',
      recentKnowledgeSummary: '新增 {added}：生效 {active} · 待嵌入 {pending} · 过期 {expired} · 已替代 {superseded} · 已删除 {deleted}',
      recentRawSummary: '新增 {added}：可检索 {ready} · 待索引 {pendingIndex} · 待蒸馏 {pendingDistill} · 跳过 {skipped} · 回退 {rewound} · 遗忘 {forgotten}',
      statusActive: '生效',
      statusPendingEmbed: '待嵌入',
      statusSuperseded: '已被替代',
      statusExpired: '已过期',
      statusDeleted: '已删除',
      statusReady: '可检索',
      statusPendingIndex: '待索引',
      statusPendingDistill: '待蒸馏',
      statusSkipped: '已跳过',
      statusRewound: '已回退',
      statusForgotten: '已遗忘',
      evidence: '{count} 轮证据',
      rawMetaLine: '{harness} · {project} · {chars} 字',
      recentEmpty: '这段时间没有新增条目',
      showing: '显示 {shown} / {total}',
      layerCore: 'Core',
      layerL1: 'L1',
      usageNote: '统计口径：DSH 会话日志里实际出现的自动召回块与 memory_search 调用；Core 常驻不计入次数。',
      usageSessions: '使用会话',
      usageSessionsMeta: '共 {count} 个会话',
      usageRecalls: '自动召回',
      usageRecallsMeta: '{blocks} 次 · {items} 条 · {chars} 字',
      usageItems: '注入构成',
      usageItemsMeta: 'L1 {l1} · L0 {l0}',
      usageSearches: '主动搜索',
      usageSearchesMeta: '{count} 次',
      usageTrend: '使用趋势',
      trendLegendL1: 'L1 知识',
      trendLegendL0: 'L0 原文',
      searchPlaceholder: '搜索会话 ID 或工作区',
      search: '搜索',
      clear: '清除',
      sort: '排序',
      sortRecent: '最近使用',
      sortRecalls: '召回次数',
      sortSearches: '搜索次数',
      sortItems: '注入条目',
      tableSession: '会话',
      tableWorkspace: '工作区',
      tableLastUsed: '最近使用',
      tableRecalls: '召回',
      tableItems: '条目',
      tableChars: '字符',
      tableSearches: '搜索',
      usageEmpty: '还没有会话使用记录',
      usageTotal: '共 {total} 个使用过记忆的会话',
      usageUnavailable: '会话目录不可用，暂时无法统计使用情况。',
      statusOk: '正常',
    };
    const EN = {
      nav: 'Memory',
      title: 'Memory',
      subtitle: 'Local history and knowledge',
      tabStatus: 'Status',
      tabRecent: 'Recent',
      tabUsage: 'Session usage',
      refresh: 'Refresh',
      refreshing: 'Refreshing…',
      retry: 'Retry',
      loadFailed: 'Failed to load: {message}',
      loading: 'Loading…',
      updatedAt: 'Updated {time}',
      healthOk: 'Running normally',
      healthBusy: 'Working in background',
      healthAttention: 'Needs attention',
      healthError: 'Failed jobs',
      issueFailed: '{count} failed jobs',
      issueMissing: '{count} atoms need embedding',
      rawTitle: 'Raw memory L0',
      rawMeta: '{turns} turns · {sessions} source sessions',
      rawChars: '{chars} chars',
      rawIndex: 'Index coverage {pct}% · {turns} turns pending',
      knowledgeTitle: 'Knowledge L1',
      knowledgeMeta: '{active} active · Core {core}/{max}',
      knowledgeDetail: 'Added in 7d {recent} · expired {expired} · superseded {superseded}',
      knowledgeMissing: '{count} need embedding',
      coreTitle: 'Core memory (L2)',
      coreMeta: '{count}/{max} atoms · always in system prompt',
      coreEmpty: 'No Core atoms',
      coreRank: 'Core #{rank}',
      coreUpdated: 'Updated {time}',
      pipelineTitle: 'Background',
      pipelineMeta: 'pending {pending} · running {running} · failed in 24h {failed}',
      pipelineDistill: '{count} turns await distillation',
      pipelineLast: 'Last success {time}',
      pipelineFailed: 'Last failure: {error}',
      kindsTitle: 'Knowledge composition',
      sourcesTitle: 'Raw memory sources',
      kindDecision: 'Decision',
      kindFact: 'Fact',
      kindProcedure: 'Procedure',
      kindPreference: 'Preference',
      kindLesson: 'Lesson',
      systemTitle: 'System',
      systemEmbed: 'Embedding {model} · {ver}',
      systemRerank: 'Reranker {model}',
      systemVectors: 'Vectors {count} · dim {dim}',
      systemDb: 'Database {size}',
      systemStorage: 'Storage {dir}',
      period24h: '24 hours',
      period7d: '7 days',
      period30d: '30 days',
      periodAll: 'All',
      typeKnowledge: 'Knowledge atoms',
      typeRaw: 'Raw memory',
      recentKnowledgeSummary: 'Added {added}: active {active} · pending {pending} · expired {expired} · superseded {superseded} · deleted {deleted}',
      recentRawSummary: 'Added {added}: ready {ready} · pending index {pendingIndex} · pending distill {pendingDistill} · skipped {skipped} · rewound {rewound} · forgotten {forgotten}',
      statusActive: 'Active',
      statusPendingEmbed: 'Pending embedding',
      statusSuperseded: 'Superseded',
      statusExpired: 'Expired',
      statusDeleted: 'Deleted',
      statusReady: 'Searchable',
      statusPendingIndex: 'Pending index',
      statusPendingDistill: 'Pending distill',
      statusSkipped: 'Skipped',
      statusRewound: 'Rewound',
      statusForgotten: 'Forgotten',
      evidence: '{count} evidence turns',
      rawMetaLine: '{harness} · {project} · {chars} chars',
      recentEmpty: 'No additions in this period',
      showing: 'Showing {shown} / {total}',
      layerCore: 'Core',
      layerL1: 'L1',
      usageNote: 'Scope: recall blocks and memory_search calls found in DSH session logs. Always-on Core is not counted.',
      usageSessions: 'Sessions using memory',
      usageSessionsMeta: '{count} sessions',
      usageRecalls: 'Automatic recalls',
      usageRecallsMeta: '{blocks} blocks · {items} items · {chars} chars',
      usageItems: 'Injected composition',
      usageItemsMeta: 'L1 {l1} · L0 {l0}',
      usageSearches: 'Explicit searches',
      usageSearchesMeta: '{count} calls',
      usageTrend: 'Usage trend',
      trendLegendL1: 'L1 knowledge',
      trendLegendL0: 'L0 passages',
      searchPlaceholder: 'Search session ID or workspace',
      search: 'Search',
      clear: 'Clear',
      sort: 'Sort',
      sortRecent: 'Recent',
      sortRecalls: 'Recalls',
      sortSearches: 'Searches',
      sortItems: 'Items',
      tableSession: 'Session',
      tableWorkspace: 'Workspace',
      tableLastUsed: 'Last used',
      tableRecalls: 'Recalls',
      tableItems: 'Items',
      tableChars: 'Chars',
      tableSearches: 'Searches',
      usageEmpty: 'No session usage yet',
      usageTotal: '{total} sessions have used memory',
      usageUnavailable: 'Sessions directory unavailable; usage cannot be counted.',
      statusOk: 'OK',
    };

    const KIND_KEYS = {
      decision: 'kindDecision',
      fact: 'kindFact',
      procedure: 'kindProcedure',
      preference: 'kindPreference',
      lesson: 'kindLesson',
    };
    const STATUS_KEYS = {
      active: 'statusActive',
      pending_embed: 'statusPendingEmbed',
      superseded: 'statusSuperseded',
      expired: 'statusExpired',
      deleted: 'statusDeleted',
      ready: 'statusReady',
      pending_index: 'statusPendingIndex',
      pending_distill: 'statusPendingDistill',
      skipped: 'statusSkipped',
      rewound: 'statusRewound',
      forgotten: 'statusForgotten',
    };
    const STATUS_TONE = {
      active: 'ok',
      ready: 'ok',
      pending_embed: 'warn',
      pending_index: 'warn',
      pending_distill: 'warn',
      superseded: 'muted',
      expired: 'muted',
      deleted: 'muted',
      skipped: 'muted',
      rewound: 'muted',
      forgotten: 'muted',
    };

    const CSS = `
.dshmem-page { height: 100%; overflow: auto; box-sizing: border-box; padding: 20px 28px 44px; color: var(--dsw-alias-label-primary); font-family: inherit; font-size: 13px; line-height: 1.5; }
.dshmem-header { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; margin-bottom: 14px; }
.dshmem-title { margin: 0; font-size: 20px; line-height: 26px; font-weight: 600; letter-spacing: 0; }
.dshmem-subtitle { margin: 2px 0 0; color: var(--dsw-alias-label-secondary); font-size: 12px; }
.dshmem-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; justify-content: flex-end; }
.dshmem-updated { color: var(--dsw-alias-label-tertiary); font-size: 12px; white-space: nowrap; }
.dshmem-tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--dsw-alias-border-l1); margin-bottom: 16px; }
.dshmem-tab { appearance: none; border: 0; border-bottom: 2px solid transparent; background: transparent; color: var(--dsw-alias-label-secondary); padding: 8px 12px; margin-bottom: -1px; font: inherit; font-size: 13px; cursor: pointer; }
.dshmem-tab:hover { color: var(--dsw-alias-label-primary); background: var(--dsw-alias-interactive-bg-hover); border-radius: 6px 6px 0 0; }
.dshmem-tab[aria-selected="true"] { color: var(--dsw-alias-label-primary); border-bottom-color: var(--dsw-alias-brand-primary); font-weight: 600; }
.dshmem-btn, .dshmem-select { appearance: none; border: 1px solid var(--dsw-alias-border-l2); border-radius: 8px; background: transparent; color: var(--dsw-alias-label-primary); font: inherit; font-size: 12px; padding: 5px 10px; cursor: pointer; }
.dshmem-btn:hover:not(:disabled), .dshmem-select:hover { background: var(--dsw-alias-interactive-bg-hover); }
.dshmem-btn:disabled { opacity: .55; cursor: default; }
.dshmem-input { box-sizing: border-box; min-width: 220px; border: 1px solid var(--dsw-alias-border-l2); border-radius: 8px; background: var(--dsw-alias-bg-layer-1); color: var(--dsw-alias-label-primary); font: inherit; font-size: 12px; padding: 6px 10px; outline: none; }
.dshmem-input:focus { border-color: var(--dsw-alias-brand-primary); }
.dshmem-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.dshmem-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.dshmem-two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }
.dshmem-card { border: 1px solid var(--dsw-alias-border-l1); border-radius: 12px; background: var(--dsw-alias-bg-layer-1); padding: 14px 16px; min-width: 0; }
.dshmem-card-label { color: var(--dsw-alias-label-secondary); font-size: 12px; }
.dshmem-card-value { margin-top: 5px; font-size: 25px; line-height: 31px; font-weight: 600; font-variant-numeric: tabular-nums; letter-spacing: 0; }
.dshmem-card-sub { margin-top: 4px; color: var(--dsw-alias-label-secondary); font-size: 12px; overflow-wrap: anywhere; }
.dshmem-card-note { margin-top: 6px; color: var(--dsw-alias-label-tertiary); font-size: 12px; }
.dshmem-health { display: flex; align-items: center; gap: 10px; border: 1px solid var(--dsw-alias-border-l1); border-radius: 12px; padding: 12px 16px; margin-bottom: 12px; background: var(--dsw-alias-bg-layer-1); }
.dshmem-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--dsw-alias-state-success-primary); flex: none; }
.dshmem-dot.attention, .dshmem-dot.busy { background: var(--dsw-alias-state-warn-primary); }
.dshmem-dot.error { background: var(--dsw-alias-state-error-primary); }
.dshmem-health-title { font-weight: 600; }
.dshmem-health-detail { color: var(--dsw-alias-label-secondary); font-size: 12px; }
.dshmem-health-right { margin-left: auto; color: var(--dsw-alias-label-tertiary); font-size: 12px; text-align: right; }
.dshmem-section { margin-top: 16px; }
.dshmem-section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin: 0 0 8px; }
.dshmem-section-title { margin: 0; font-size: 14px; font-weight: 600; }
.dshmem-section-meta { color: var(--dsw-alias-label-tertiary); font-size: 12px; }
.dshmem-core-list { display: flex; flex-direction: column; gap: 0; }
.dshmem-core-item { display: grid; grid-template-columns: auto 1fr; gap: 10px; padding: 10px 0; border-top: 1px solid var(--dsw-alias-border-l1); }
.dshmem-core-item:first-child { border-top: 0; padding-top: 0; }
.dshmem-core-item:last-child { padding-bottom: 0; }
.dshmem-rank { display: inline-flex; align-items: center; justify-content: center; min-width: 34px; height: 22px; padding: 0 6px; box-sizing: border-box; border: 1px solid currentColor; border-radius: 999px; color: var(--dsw-alias-brand-primary); font-size: 11px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.dshmem-core-text { white-space: pre-wrap; overflow-wrap: anywhere; color: var(--dsw-alias-label-primary); }
.dshmem-core-meta { margin-top: 4px; color: var(--dsw-alias-label-tertiary); font-size: 12px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.dshmem-bar-row { display: grid; grid-template-columns: 86px 1fr auto; gap: 10px; align-items: center; padding: 4px 0; }
.dshmem-bar-label { color: var(--dsw-alias-label-secondary); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dshmem-bar-track { height: 7px; border-radius: 999px; background: var(--dsw-alias-bg-skeleton, var(--dsw-alias-bg-layer-2)); overflow: hidden; }
.dshmem-bar-fill { height: 100%; border-radius: inherit; background: var(--dsw-alias-brand-primary); }
.dshmem-bar-value { font-size: 12px; color: var(--dsw-alias-label-secondary); font-variant-numeric: tabular-nums; min-width: 44px; text-align: right; }
.dshmem-issues { display: flex; flex-direction: column; gap: 6px; }
.dshmem-issue { display: flex; gap: 8px; align-items: baseline; color: var(--dsw-alias-state-warn-label, var(--dsw-alias-label-primary)); font-size: 12px; }
.dshmem-issue.error { color: var(--dsw-alias-state-error-primary); }
.dshmem-details { margin-top: 16px; border-top: 1px solid var(--dsw-alias-border-l1); padding-top: 10px; color: var(--dsw-alias-label-secondary); font-size: 12px; }
.dshmem-summary { cursor: pointer; color: var(--dsw-alias-label-secondary); user-select: none; }
.dshmem-system-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4px 18px; margin-top: 8px; overflow-wrap: anywhere; }
.dshmem-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; }
.dshmem-seg { display: inline-flex; border: 1px solid var(--dsw-alias-border-l2); border-radius: 8px; padding: 2px; gap: 2px; }
.dshmem-seg-btn { appearance: none; border: 0; border-radius: 6px; background: transparent; color: var(--dsw-alias-label-secondary); font: inherit; font-size: 12px; padding: 4px 9px; cursor: pointer; }
.dshmem-seg-btn[aria-pressed="true"] { background: var(--dsw-alias-interactive-bg-active, var(--dsw-alias-bg-layer-2)); color: var(--dsw-alias-label-primary); font-weight: 600; }
.dshmem-spacer { flex: 1; }
.dshmem-summary-line { color: var(--dsw-alias-label-secondary); font-size: 12px; margin: 0 0 10px; overflow-wrap: anywhere; }
.dshmem-day { margin-top: 14px; }
.dshmem-day-label { color: var(--dsw-alias-label-tertiary); font-size: 12px; margin-bottom: 6px; }
.dshmem-list { border: 1px solid var(--dsw-alias-border-l1); border-radius: 12px; background: var(--dsw-alias-bg-layer-1); overflow: hidden; }
.dshmem-item { padding: 10px 14px; border-top: 1px solid var(--dsw-alias-border-l1); }
.dshmem-item:first-child { border-top: 0; }
.dshmem-item-head { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 5px; }
.dshmem-time { color: var(--dsw-alias-label-tertiary); font-size: 12px; font-variant-numeric: tabular-nums; margin-right: 2px; }
.dshmem-item-text { white-space: pre-wrap; overflow-wrap: anywhere; color: var(--dsw-alias-label-primary); }
.dshmem-item-sub { margin-top: 5px; color: var(--dsw-alias-label-tertiary); font-size: 12px; overflow-wrap: anywhere; }
.dshmem-badge { display: inline-flex; align-items: center; border: 1px solid currentColor; border-radius: 999px; padding: 0 7px; font-size: 11px; line-height: 18px; white-space: nowrap; }
.dshmem-badge.ok { color: var(--dsw-alias-state-success-primary); }
.dshmem-badge.warn { color: var(--dsw-alias-state-warn-label, var(--dsw-alias-state-warn-primary)); }
.dshmem-badge.danger { color: var(--dsw-alias-state-error-primary); }
.dshmem-badge.info { color: var(--dsw-alias-brand-primary); }
.dshmem-badge.muted { color: var(--dsw-alias-label-tertiary); }
.dshmem-empty { border: 1px dashed var(--dsw-alias-border-l2); border-radius: 12px; padding: 28px 16px; text-align: center; color: var(--dsw-alias-label-tertiary); font-size: 12px; }
.dshmem-error { border: 1px solid var(--dsw-alias-state-error-primary); border-radius: 10px; padding: 10px 12px; margin-bottom: 12px; color: var(--dsw-alias-state-error-primary); display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 12px; }
.dshmem-note { margin: 0 0 12px; color: var(--dsw-alias-label-tertiary); font-size: 12px; }
.dshmem-chart { border: 1px solid var(--dsw-alias-border-l1); border-radius: 12px; background: var(--dsw-alias-bg-layer-1); padding: 14px 16px 10px; margin-top: 12px; }
.dshmem-chart-area { display: flex; align-items: flex-end; gap: 3px; height: 130px; padding-top: 4px; }
.dshmem-chart-col { flex: 1; min-width: 2px; height: 100%; display: flex; align-items: flex-end; justify-content: center; }
.dshmem-chart-bar { width: 100%; max-width: 26px; border-radius: 3px 3px 1px 1px; background: var(--dsw-alias-bg-skeleton, var(--dsw-alias-bg-layer-2)); display: flex; flex-direction: column-reverse; overflow: hidden; min-height: 1px; }
.dshmem-chart-l1 { width: 100%; background: var(--dsw-alias-brand-primary); }
.dshmem-chart-l0 { width: 100%; background: var(--dsw-alias-state-business-primary, var(--dsw-alias-label-tertiary)); opacity: .55; }
.dshmem-chart-axis { display: flex; justify-content: space-between; color: var(--dsw-alias-label-tertiary); font-size: 11px; margin-top: 6px; }
.dshmem-legend { display: flex; gap: 12px; color: var(--dsw-alias-label-secondary); font-size: 12px; margin-top: 6px; }
.dshmem-legend-item { display: inline-flex; align-items: center; gap: 5px; }
.dshmem-legend-swatch { width: 8px; height: 8px; border-radius: 2px; background: var(--dsw-alias-brand-primary); }
.dshmem-legend-swatch.l0 { background: var(--dsw-alias-label-tertiary); opacity: .55; }
.dshmem-table-wrap { border: 1px solid var(--dsw-alias-border-l1); border-radius: 12px; background: var(--dsw-alias-bg-layer-1); overflow: auto; }
.dshmem-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.dshmem-table th { text-align: left; color: var(--dsw-alias-label-secondary); font-weight: 500; padding: 9px 12px; border-bottom: 1px solid var(--dsw-alias-border-l1); white-space: nowrap; }
.dshmem-table td { padding: 9px 12px; border-top: 1px solid var(--dsw-alias-border-l1); vertical-align: top; }
.dshmem-table tr:first-child td { border-top: 0; }
.dshmem-table td.num, .dshmem-table th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.dshmem-session-id { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; overflow-wrap: anywhere; }
.dshmem-workspace { color: var(--dsw-alias-label-secondary); max-width: 280px; overflow-wrap: anywhere; }
.dshmem-table-empty { padding: 26px 14px; text-align: center; color: var(--dsw-alias-label-tertiary); }
.dshmem-footer-note { margin-top: 8px; color: var(--dsw-alias-label-tertiary); font-size: 12px; }
@media (max-width: 1120px) { .dshmem-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } .dshmem-grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 760px) { .dshmem-page { padding: 16px 14px 32px; } .dshmem-grid, .dshmem-grid-3, .dshmem-two, .dshmem-system-grid { grid-template-columns: 1fr; } .dshmem-header { flex-direction: column; } .dshmem-actions { justify-content: flex-start; } .dshmem-health { align-items: flex-start; flex-wrap: wrap; } .dshmem-health-right { width: 100%; text-align: left; margin-left: 19px; } }
@media (prefers-reduced-motion: no-preference) { .dshmem-tab, .dshmem-btn, .dshmem-seg-btn { transition: background .12s ease, color .12s ease, border-color .12s ease; } }
`;

    function tr(t, key, params) {
      let text;
      if (typeof t === 'function') {
        text = t(key, params);
      } else {
        text = ZH[key] ?? key;
      }
      if (params) {
        text = String(text).replace(/\{(\w+)\}/g, (match, name) => name in params ? String(params[name]) : match);
      }
      return text;
    }

    function fmtNum(value) {
      const n = Number(value) || 0;
      try { return new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(n); } catch { return String(n); }
    }
    function fmtCompact(value) {
      const n = Number(value) || 0;
      try { return new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 }).format(n); } catch { return fmtNum(n); }
    }
    function fmtBytes(value) {
      const n = Number(value) || 0;
      if (n >= 1024 * 1024 * 1024) return (n / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
      if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + ' MB';
      if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
      return n + ' B';
    }
    function fmtTime(ts, full) {
      const n = Number(ts);
      if (!Number.isFinite(n) || n <= 0) return '—';
      try {
        return new Date(n).toLocaleString(undefined, full
          ? { year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false }
          : { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false });
      } catch { return new Date(n).toISOString(); }
    }
    function fmtDay(ts) {
      const n = Number(ts);
      if (!Number.isFinite(n)) return '';
      try { return new Date(n).toLocaleDateString(undefined, { year: 'numeric', month: '2-digit', day: '2-digit' }); } catch { return new Date(n).toISOString().slice(0, 10); }
    }
    function pctText(value) {
      const n = Number(value);
      return Math.round((Number.isFinite(n) ? n : 0) * 100);
    }
    function statusKey(status) {
      return STATUS_KEYS[status] ?? status;
    }
    function statusBadge(t, status) {
      const tone = STATUS_TONE[status] ?? 'muted';
      return h('span', { className: 'dshmem-badge ' + tone }, tr(t, statusKey(status)));
    }
    function layerBadge(t, layer) {
      return h('span', { className: 'dshmem-badge ' + (layer === 'core' ? 'info' : 'muted') }, layer === 'core' ? tr(t, 'layerCore') : tr(t, 'layerL1'));
    }
    function kindBadge(t, kind) {
      const key = KIND_KEYS[kind];
      if (!key) return null;
      return h('span', { className: 'dshmem-badge muted' }, tr(t, key));
    }
    function badgeButton(t, label, active, onClick) {
      return h('button', { type: 'button', className: 'dshmem-seg-btn', 'aria-pressed': active ? 'true' : 'false', onClick }, label);
    }
    function card(t, label, value, sub) {
      return h('div', { className: 'dshmem-card' },
        h('div', { className: 'dshmem-card-label' }, label),
        h('div', { className: 'dshmem-card-value' }, value),
        sub ? h('div', { className: 'dshmem-card-sub' }, sub) : null);
    }
    function MemoryIcon(props) {
      const size = Number(props?.size) || 16;
      return h('svg', { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.6, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true, focusable: 'false' },
        h('path', { d: 'M9.2 4.4a3 3 0 0 0-3 3 3.2 3.2 0 0 0-1 6.1 3.4 3.4 0 0 0 3.2 4.7 2.8 2.8 0 0 0 2.8 2.2V4.9a2.8 2.8 0 0 0-2-0.5Z' }),
        h('path', { d: 'M14.8 4.4a3 3 0 0 1 3 3 3.2 3.2 0 0 1 1 6.1 3.4 3.4 0 0 1-3.2 4.7 2.8 2.8 0 0 1-2.8 2.2V4.9a2.8 2.8 0 0 1 2-0.5Z' }),
        h('path', { d: 'M7.2 9.8c1.2 0 2 .5 2 1.5M7.4 14.4c1 0 1.8.4 1.8 1.2M16.8 9.8c-1.2 0-2 .5-2 1.5M16.6 14.4c-1 0-1.8.4-1.8 1.2' }));
    }

    function HealthCard({ t, status, updatedAt }) {
      const level = status.health?.level ?? 'ok';
      const title = tr(t, level === 'error' ? 'healthError' : level === 'attention' ? 'healthAttention' : level === 'busy' ? 'healthBusy' : 'healthOk');
      const issues = (status.health?.issues ?? []).map((issue) => {
        if (issue.code === 'failed_jobs') return tr(t, 'issueFailed', { count: issue.count });
        if (issue.code === 'missing_embeddings') return tr(t, 'issueMissing', { count: issue.count });
        return issue.code;
      });
      return h('div', { className: 'dshmem-health' },
        h('span', { className: 'dshmem-dot ' + level, 'aria-hidden': true }),
        h('div', null,
          h('div', { className: 'dshmem-health-title' }, title),
          issues.length > 0 ? h('div', { className: 'dshmem-health-detail' }, issues.join(' · ')) : null),
        updatedAt ? h('div', { className: 'dshmem-health-right' }, tr(t, 'updatedAt', { time: fmtTime(updatedAt, true) })) : null);
    }

    function Bars({ rows, t }) {
      const max = Math.max(1, ...rows.map((row) => Number(row.value) || 0));
      return h('div', null, rows.map((row) => h('div', { className: 'dshmem-bar-row', key: row.key },
        h('div', { className: 'dshmem-bar-label', title: row.label }, row.label),
        h('div', { className: 'dshmem-bar-track' }, h('div', { className: 'dshmem-bar-fill', style: { width: Math.max(0, Math.min(100, ((Number(row.value) || 0) / max) * 100)) + '%' } })),
        h('div', { className: 'dshmem-bar-value' }, fmtNum(row.value)))));
    }

    function StatusView({ t, status }) {
      const raw = status.layers.raw;
      const know = status.layers.knowledge;
      const core = status.layers.core;
      const pipeline = status.pipeline;
      const index = status.index;
      const kindRows = Object.keys(know.byKind).map((key) => ({ key, label: tr(t, KIND_KEYS[key] ?? key), value: know.byKind[key] }))
        .sort((a, b) => b.value - a.value);
      const sourceRows = Object.keys(status.sources).map((key) => ({ key, label: key, value: status.sources[key].turns }));
      const system = status.system ?? {};
      return h('div', null,
        h(HealthCard, { t, status, updatedAt: status.generatedAt }),
        h('div', { className: 'dshmem-grid' },
          h('div', { className: 'dshmem-card' },
            h('div', { className: 'dshmem-card-label' }, tr(t, 'rawTitle')),
            h('div', { className: 'dshmem-card-value' }, fmtNum(raw.turns)),
            h('div', { className: 'dshmem-card-sub' }, tr(t, 'rawMeta', { turns: fmtNum(raw.turns), sessions: fmtNum(raw.sessions) })),
            h('div', { className: 'dshmem-card-note' }, tr(t, 'rawIndex', { pct: pctText(index.coverage), turns: fmtNum(index.pendingTurns) }) + ' · ' + tr(t, 'rawChars', { chars: fmtCompact(raw.chars) }))),
          h('div', { className: 'dshmem-card' },
            h('div', { className: 'dshmem-card-label' }, tr(t, 'knowledgeTitle')),
            h('div', { className: 'dshmem-card-value' }, fmtNum(know.active)),
            h('div', { className: 'dshmem-card-sub' }, tr(t, 'knowledgeMeta', { active: fmtNum(know.active), core: fmtNum(know.core), max: fmtNum(core.maxItems) })),
            h('div', { className: 'dshmem-card-note' }, tr(t, 'knowledgeDetail', { recent: fmtNum(know.recentAdded), expired: fmtNum(know.expired), superseded: fmtNum(know.superseded) }) + (know.missingEmbedding > 0 ? ' · ' + tr(t, 'knowledgeMissing', { count: fmtNum(know.missingEmbedding) }) : ''))),
          h('div', { className: 'dshmem-card' },
            h('div', { className: 'dshmem-card-label' }, tr(t, 'coreTitle')),
            h('div', { className: 'dshmem-card-value' }, fmtNum(core.count) + '/' + fmtNum(core.maxItems)),
            h('div', { className: 'dshmem-card-sub' }, tr(t, 'coreMeta', { count: fmtNum(core.count), max: fmtNum(core.maxItems) }))),
          h('div', { className: 'dshmem-card' },
            h('div', { className: 'dshmem-card-label' }, tr(t, 'pipelineTitle')),
            h('div', { className: 'dshmem-card-value' }, fmtNum(pipeline.pending + pipeline.running)),
            h('div', { className: 'dshmem-card-sub' }, tr(t, 'pipelineMeta', { pending: fmtNum(pipeline.pending), running: fmtNum(pipeline.running), failed: fmtNum(pipeline.failedRecent) })),
            h('div', { className: 'dshmem-card-note' },
              tr(t, 'pipelineDistill', { count: fmtNum(pipeline.pendingDistill) }) + (pipeline.lastSuccess ? ' · ' + tr(t, 'pipelineLast', { time: fmtTime(pipeline.lastSuccess) }) : '')))),
        h('div', { className: 'dshmem-card dshmem-section' },
          h('div', { className: 'dshmem-section-head' },
            h('h2', { className: 'dshmem-section-title' }, tr(t, 'coreTitle')),
            h('span', { className: 'dshmem-section-meta' }, tr(t, 'coreMeta', { count: fmtNum(core.count), max: fmtNum(core.maxItems) }))),
          core.items.length === 0
            ? h('div', { className: 'dshmem-empty' }, tr(t, 'coreEmpty'))
            : h('div', { className: 'dshmem-core-list' }, core.items.map((item) => h('div', { className: 'dshmem-core-item', key: item.id },
              h('span', { className: 'dshmem-rank' }, tr(t, 'coreRank', { rank: item.rank })),
              h('div', null,
                h('div', { className: 'dshmem-core-text' }, item.text),
                h('div', { className: 'dshmem-core-meta' },
                  kindBadge(t, item.kind),
                  h('span', null, tr(t, 'coreUpdated', { time: fmtTime(item.updatedAt) })))))))),
        h('div', { className: 'dshmem-two' },
          h('div', { className: 'dshmem-card' },
            h('div', { className: 'dshmem-section-title' }, tr(t, 'kindsTitle')),
            h('div', { style: { marginTop: '8px' } }, h(Bars, { rows: kindRows, t }))),
          h('div', { className: 'dshmem-card' },
            h('div', { className: 'dshmem-section-title' }, tr(t, 'sourcesTitle')),
            h('div', { style: { marginTop: '8px' } }, sourceRows.length === 0
              ? h('div', { className: 'dshmem-card-sub' }, '—')
              : h(Bars, { rows: sourceRows, t })))),
        (status.health?.issues?.length || pipeline.lastFailure) ? h('div', { className: 'dshmem-card dshmem-section' },
          h('div', { className: 'dshmem-section-title' }, tr(t, 'pipelineTitle')),
          h('div', { className: 'dshmem-issues', style: { marginTop: '8px' } },
            (status.health?.issues ?? []).map((issue) => h('div', { className: 'dshmem-issue ' + (status.health?.level === 'error' ? 'error' : ''), key: issue.code },
              '• ' + (issue.code === 'failed_jobs' ? tr(t, 'issueFailed', { count: issue.count }) : tr(t, 'issueMissing', { count: issue.count })))),
            pipeline.lastFailure ? h('div', { className: 'dshmem-issue' }, '• ' + tr(t, 'pipelineFailed', { error: String(pipeline.lastFailure.error ?? '').slice(0, 240) })) : null)) : null,
        h('details', { className: 'dshmem-details' },
          h('summary', { className: 'dshmem-summary' }, tr(t, 'systemTitle')),
          h('div', { className: 'dshmem-system-grid' },
            h('div', null, tr(t, 'systemEmbed', { model: system.embedModel ?? '—', ver: system.embedVer ?? '—' })),
            h('div', null, tr(t, 'systemRerank', { model: system.rerankModel ?? '—' })),
            h('div', null, tr(t, 'systemVectors', { count: fmtNum(system.vecCount), dim: fmtNum(system.vecDim) })),
            h('div', null, tr(t, 'systemDb', { size: fmtBytes(system.dbBytes) })),
            h('div', null, tr(t, 'systemStorage', { dir: system.storageDir ?? '—' })))));
    }

    function RecentView({ t, recent, days, type, onDays, onType }) {
      const summary = recent.summary;
      const k = summary.knowledge;
      const r = summary.raw;
      const items = recent.items ?? [];
      const groups = [];
      const byDay = new Map();
      for (const item of items) {
        const key = fmtDay(item.ts);
        let group = byDay.get(key);
        if (!group) { group = { day: key, items: [] }; byDay.set(key, group); groups.push(group); }
        group.items.push(item);
      }
      return h('div', null,
        h('div', { className: 'dshmem-toolbar' },
          h('div', { className: 'dshmem-seg', role: 'group' },
            [1, 7, 30].map((value) => badgeButton(t, value === 1 ? tr(t, 'period24h') : value === 7 ? tr(t, 'period7d') : tr(t, 'period30d'), days === value, () => onDays(value)))),
          h('div', { className: 'dshmem-seg', role: 'group' },
            badgeButton(t, tr(t, 'typeKnowledge'), type === 'knowledge', () => onType('knowledge')),
            badgeButton(t, tr(t, 'typeRaw'), type === 'raw', () => onType('raw'))),
          h('div', { className: 'dshmem-spacer' }),
          h('span', { className: 'dshmem-section-meta' }, tr(t, 'showing', { shown: items.length, total: recent.total }))),
        h('p', { className: 'dshmem-summary-line' }, type === 'knowledge'
          ? tr(t, 'recentKnowledgeSummary', { added: k.added, active: k.active, pending: k.pendingEmbed, expired: k.expired, superseded: k.superseded, deleted: k.deleted })
          : tr(t, 'recentRawSummary', { added: r.added, ready: r.ready, pendingIndex: r.pendingIndex, pendingDistill: r.pendingDistill, skipped: r.skipped, rewound: r.rewound, forgotten: r.forgotten })),
        items.length === 0 ? h('div', { className: 'dshmem-empty' }, tr(t, 'recentEmpty')) : groups.map((group) => h('div', { className: 'dshmem-day', key: group.day },
          h('div', { className: 'dshmem-day-label' }, group.day),
          h('div', { className: 'dshmem-list' }, group.items.map((item) => type === 'knowledge'
            ? h('div', { className: 'dshmem-item', key: item.id },
              h('div', { className: 'dshmem-item-head' },
                h('span', { className: 'dshmem-time' }, fmtTime(item.ts)),
                kindBadge(t, item.kind),
                layerBadge(t, item.layer),
                statusBadge(t, item.status)),
              h('div', { className: 'dshmem-item-text' }, item.text),
              item.evidenceCount ? h('div', { className: 'dshmem-item-sub' }, tr(t, 'evidence', { count: item.evidenceCount })) : null)
            : h('div', { className: 'dshmem-item', key: item.id },
              h('div', { className: 'dshmem-item-head' },
                h('span', { className: 'dshmem-time' }, fmtTime(item.ts)),
                statusBadge(t, item.status),
                h('span', { className: 'dshmem-badge muted' }, item.harness)),
              h('div', { className: 'dshmem-item-text' }, item.excerpt || '—'),
              h('div', { className: 'dshmem-item-sub' }, tr(t, 'rawMetaLine', { harness: item.harness, project: item.project || item.cwd || '—', chars: fmtNum(item.chars) }) + ' · ' + item.sessionId))))))
      );
    }

    function UsageView({ t, usage, days, search, draft, sort, onDays, onDraft, onSearch, onClear, onSort }) {
      const totals = usage.totals ?? { sessions: 0, recalls: 0, searches: 0, l1: 0, l0: 0, recallItems: 0, recallChars: 0 };
      const trend = usage.trend ?? [];
      const maxItem = Math.max(1, ...trend.map((bucket) => (bucket.l1 + bucket.l0)));
      const sessions = usage.sessions ?? [];
      const hasTrend = trend.some((bucket) => bucket.recalls > 0 || bucket.searches > 0);
      const firstKey = trend.length ? trend[0].key : '';
      const lastKey = trend.length ? trend[trend.length - 1].key : '';
      return h('div', null,
        h('p', { className: 'dshmem-note' }, tr(t, 'usageNote')),
        h('div', { className: 'dshmem-toolbar' },
          h('div', { className: 'dshmem-seg', role: 'group' },
            [7, 30, 0].map((value) => badgeButton(t, value === 7 ? tr(t, 'period7d') : value === 30 ? tr(t, 'period30d') : tr(t, 'periodAll'), days === value, () => onDays(value)))),
          h('form', { className: 'dshmem-toolbar', style: { marginBottom: 0, gap: '6px' }, onSubmit: (event) => { event.preventDefault(); onSearch(); } },
            h('input', { className: 'dshmem-input', type: 'search', value: draft, placeholder: tr(t, 'searchPlaceholder'), 'aria-label': tr(t, 'search'), onChange: (event) => onDraft(event.target.value) }),
            h('button', { className: 'dshmem-btn', type: 'submit' }, tr(t, 'search')),
            search ? h('button', { className: 'dshmem-btn', type: 'button', onClick: onClear }, tr(t, 'clear')) : null),
          h('div', { className: 'dshmem-spacer' }),
          h('label', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px', color: 'var(--dsw-alias-label-secondary)', fontSize: '12px' } },
            tr(t, 'sort'),
            h('select', { className: 'dshmem-select', value: sort, onChange: (event) => onSort(event.target.value) },
              [['recent', 'sortRecent'], ['recalls', 'sortRecalls'], ['searches', 'sortSearches'], ['items', 'sortItems']].map(([value, key]) => h('option', { key: value, value }, tr(t, key)))))),
        !usage.available ? h('div', { className: 'dshmem-empty' }, tr(t, 'usageUnavailable')) : h('div', null,
          h('div', { className: 'dshmem-grid' },
            card(t, tr(t, 'usageSessions'), fmtNum(totals.sessions), tr(t, 'usageSessionsMeta', { count: fmtNum(totals.sessions) })),
            card(t, tr(t, 'usageRecalls'), fmtNum(totals.recalls), tr(t, 'usageRecallsMeta', { blocks: fmtNum(totals.recalls), items: fmtNum(totals.recallItems), chars: fmtCompact(totals.recallChars) })),
            card(t, tr(t, 'usageItems'), fmtNum(totals.recallItems), tr(t, 'usageItemsMeta', { l1: fmtNum(totals.l1), l0: fmtNum(totals.l0) })),
            card(t, tr(t, 'usageSearches'), fmtNum(totals.searches), tr(t, 'usageSearchesMeta', { count: fmtNum(totals.searches) }))),
          h('div', { className: 'dshmem-chart' },
            h('div', { className: 'dshmem-section-head' },
              h('h2', { className: 'dshmem-section-title' }, tr(t, 'usageTrend')),
              h('div', { className: 'dshmem-legend' },
                h('span', { className: 'dshmem-legend-item' }, h('span', { className: 'dshmem-legend-swatch' }), tr(t, 'trendLegendL1')),
                h('span', { className: 'dshmem-legend-item' }, h('span', { className: 'dshmem-legend-swatch l0' }), tr(t, 'trendLegendL0')))),
            hasTrend ? h('div', null,
              h('div', { className: 'dshmem-chart-area' }, trend.map((bucket) => {
                const total = bucket.l1 + bucket.l0;
                const height = total > 0 ? Math.max(3, Math.round((total / maxItem) * 100)) : 1;
                return h('div', { className: 'dshmem-chart-col', key: bucket.key, title: bucket.key + ' · recalls ' + bucket.recalls + ' · searches ' + bucket.searches + ' · L1 ' + bucket.l1 + ' · L0 ' + bucket.l0 },
                  h('div', { className: 'dshmem-chart-bar', style: { height: height + '%' } },
                    bucket.l1 > 0 ? h('div', { className: 'dshmem-chart-l1', style: { height: (bucket.l1 / Math.max(1, total)) * 100 + '%' } }) : null,
                    bucket.l0 > 0 ? h('div', { className: 'dshmem-chart-l0', style: { height: (bucket.l0 / Math.max(1, total)) * 100 + '%' } }) : null));
              })),
              h('div', { className: 'dshmem-chart-axis' }, h('span', null, firstKey), h('span', null, lastKey)))
              : h('div', { className: 'dshmem-empty' }, tr(t, 'usageEmpty'))),
          h('div', { className: 'dshmem-section' },
            h('div', { className: 'dshmem-section-head' },
              h('h2', { className: 'dshmem-section-title' }, tr(t, 'usageSessions')),
              h('span', { className: 'dshmem-section-meta' }, tr(t, 'usageTotal', { total: fmtNum(usage.sessionsTotal) }))),
            h('div', { className: 'dshmem-table-wrap' }, h('table', { className: 'dshmem-table' },
              h('thead', null, h('tr', null,
                h('th', null, tr(t, 'tableSession')),
                h('th', null, tr(t, 'tableWorkspace')),
                h('th', null, tr(t, 'tableLastUsed')),
                h('th', { className: 'num' }, tr(t, 'tableRecalls')),
                h('th', { className: 'num' }, tr(t, 'tableItems')),
                h('th', { className: 'num' }, tr(t, 'tableChars')),
                h('th', { className: 'num' }, tr(t, 'tableSearches')))),
              h('tbody', null, sessions.length === 0
                ? h('tr', null, h('td', { colSpan: 7, className: 'dshmem-table-empty' }, tr(t, 'usageEmpty')))
                : sessions.map((row) => h('tr', { key: row.sessionId },
                  h('td', null, h('div', { className: 'dshmem-session-id', title: row.sessionId }, row.sessionId)),
                  h('td', { className: 'dshmem-workspace', title: row.cwd || '' }, row.cwd || row.project || '—'),
                  h('td', { style: { whiteSpace: 'nowrap' } }, fmtTime(row.lastUsed)),
                  h('td', { className: 'num' }, fmtNum(row.recalls)),
                  h('td', { className: 'num' }, fmtNum(row.l1) + ' / ' + fmtNum(row.l0)),
                  h('td', { className: 'num' }, fmtCompact(row.chars)),
                  h('td', { className: 'num' }, fmtNum(row.searches)))))))),
          sessions.length > 0 && usage.sessionsTotal > sessions.length
            ? h('div', { className: 'dshmem-footer-note' }, tr(t, 'showing', { shown: sessions.length, total: usage.sessionsTotal }))
            : null));
    }

    function MemoryPanel(props) {
      const t = props?.t;
      const [tab, setTab] = useState('status');
      const [recentDays, setRecentDays] = useState(7);
      const [recentType, setRecentType] = useState('knowledge');
      const [usageDays, setUsageDays] = useState(30);
      const [usageSearch, setUsageSearch] = useState('');
      const [searchDraft, setSearchDraft] = useState('');
      const [usageSort, setUsageSort] = useState('recent');
      const [data, setData] = useState({});
      const [loading, setLoading] = useState(true);
      const [error, setError] = useState(null);
      const [reload, setReload] = useState(0);
      const requestKey = [tab, recentDays, recentType, usageDays, usageSearch, usageSort, reload].join('|');

      useEffect(() => {
        const controller = new AbortController();
        let cancelled = false;
        const query = new URLSearchParams();
        query.set('view', tab);
        if (tab === 'recent') {
          query.set('days', String(recentDays));
          query.set('type', recentType);
          query.set('limit', '100');
        } else if (tab === 'usage') {
          query.set('days', String(usageDays));
          query.set('search', usageSearch);
          query.set('sort', usageSort);
          query.set('limit', '100');
        }
        setLoading(true);
        setError(null);
        fetch(API + '?' + query.toString(), { credentials: 'same-origin', headers: { accept: 'application/json' }, signal: controller.signal })
          .then(async (response) => {
            if (!response.ok) {
              let message = 'HTTP ' + response.status;
              try { const body = await response.json(); if (body?.message) message = body.message; } catch {}
              throw new Error(message);
            }
            return response.json();
          })
          .then((payload) => {
            if (cancelled) return;
            const view = payload.view || tab;
            setData((previous) => ({ ...previous, [view]: { value: payload[view], generatedAt: payload.generatedAt } }));
            setLoading(false);
          })
          .catch((reason) => {
            if (cancelled || reason?.name === 'AbortError') return;
            setError(String(reason?.message ?? reason));
            setLoading(false);
          });
        return () => { cancelled = true; controller.abort(); };
      }, [requestKey]);

      useEffect(() => {
        const timer = setInterval(() => {
          if (typeof document === 'undefined' || document.visibilityState === 'visible') setReload((value) => value + 1);
        }, 20000);
        return () => clearInterval(timer);
      }, []);

      const current = data[tab];
      const value = current?.value;
      const updatedAt = current?.generatedAt;
      const tabs = [['status', 'tabStatus'], ['recent', 'tabRecent'], ['usage', 'tabUsage']];
      return h('div', { className: 'dshmem-page' },
        h('style', { dangerouslySetInnerHTML: { __html: CSS } }),
        h('div', { className: 'dshmem-header' },
          h('div', null,
            h('h1', { className: 'dshmem-title' }, tr(t, 'title')),
            h('p', { className: 'dshmem-subtitle' }, tr(t, 'subtitle'))),
          h('div', { className: 'dshmem-actions' },
            updatedAt ? h('span', { className: 'dshmem-updated' }, tr(t, 'updatedAt', { time: fmtTime(updatedAt, true) })) : null,
            h('button', { className: 'dshmem-btn', type: 'button', disabled: loading, onClick: () => setReload((n) => n + 1) }, loading ? tr(t, 'refreshing') : tr(t, 'refresh')))),
        h('div', { className: 'dshmem-tabs', role: 'tablist' }, tabs.map(([key, label]) => h('button', {
          key, type: 'button', role: 'tab', className: 'dshmem-tab', 'aria-selected': tab === key ? 'true' : 'false',
          onClick: () => setTab(key),
        }, tr(t, label)))),
        error ? h('div', { className: 'dshmem-error', role: 'alert' },
          h('span', null, tr(t, 'loadFailed', { message: error })),
          h('button', { className: 'dshmem-btn', type: 'button', onClick: () => setReload((n) => n + 1) }, tr(t, 'retry'))) : null,
        !value && loading ? h('div', { className: 'dshmem-empty' }, tr(t, 'loading')) : null,
        !value && !loading && !error ? h('div', { className: 'dshmem-empty' }, tr(t, 'recentEmpty')) : null,
        tab === 'status' && value ? h(StatusView, { t, status: value }) : null,
        tab === 'recent' && value ? h(RecentView, {
          t, recent: value, days: recentDays, type: recentType,
          onDays: setRecentDays, onType: setRecentType,
        }) : null,
        tab === 'usage' && value ? h(UsageView, {
          t, usage: value, days: usageDays, search: usageSearch, draft: searchDraft, sort: usageSort,
          onDays: setUsageDays, onDraft: setSearchDraft,
          onSearch: () => setUsageSearch(searchDraft.trim()),
          onClear: () => { setSearchDraft(''); setUsageSearch(''); },
          onSort: setUsageSort,
        }) : null);
    }

    function fallbackT(key, params) {
      let text = ZH[key] ?? EN[key] ?? key;
      if (params) text = String(text).replace(/\{(\w+)\}/g, (match, name) => name in params ? String(params[name]) : match);
      return text;
    }

    return {
      inject: ['slots', 'locale'],
      apply(ctx) {
        const register = () => ctx.locale.register(NS, { zh: ZH, en: EN });
        if (ctx.locale && typeof ctx.locale.register === 'function') {
          if (typeof ctx.effect === 'function') ctx.effect(register, 'rag-mem: locale dictionaries');
          else register();
        }
        const boundT = ctx.locale && typeof ctx.locale.bind === 'function' ? ctx.locale.bind(NS) : fallbackT;
        ctx.slots.inject('main', () => ctx.slots.register({
          name: 'main',
          key: 'rag-mem',
          locale: NS,
          inject: () => ({}),
        }, MemoryPanel));
        ctx.slots.inject('sidebar.panellist', () => ctx.slots.register({
          name: 'sidebar.panellist',
          id: 'rag-mem',
          order: 2,
          label: () => boundT('nav'),
          locale: NS,
        }, MemoryIcon));
      },
    };
  },
});
