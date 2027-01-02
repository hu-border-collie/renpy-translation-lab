"""Shared Chinese labels and copy helpers for GUI summaries.

用户可见文案术语规则（#299、#584）：
- 概念优先使用中文：术语表（glossary）、分块（chunk）、词条（unit）、写回（apply）。
- 文件名、配置键、CLI 标识符保留原文：``glossary.json``、``manifest.json``、``chunk_size``、``unit``。
- 通用技术词允许保留：token、API Key、Provider、model、LiteLLM、Ren'Py。

规范术语对照表（用户可见名 ↔ 内部名 / CLI）：
- **执行方式**
  - **批量翻译**（``batch`` / ``Gemini Batch``）：提交至云端批量队列，完成后下载、检查并写回；切换标签中可简称「批量」；仅说明特定云端服务能力时标注 ``Gemini Batch``。
  - **同步翻译**（``sync`` / ``sync-*`` 耐久命令）：本机即时调用模型并持久化进度、支持中断恢复；切换标签中可简称「同步」；界面与用户提示统一写「同步翻译」或「同步任务」，不混用「耐久 Sync」「耐久同步翻译」「耐久同步运行」（仅技术文档或对比旧版 ``gemini_translate.py`` 时注明“耐久”）。
- **核心产物与页面入口**
  - **翻译包**（batch package 目录）：单次批量任务的目录产物。
  - **任务记录**（``manifest.json``）：记录任务状态、检查与写回门禁的元数据文件；路径行统一写「任务记录：…」；文件名与 CLI 参数保留 ``manifest.json``。
  - **复用结果新建任务**（``sync-derive``）：从已有同步运行中复用已通过校验的成功结果创建新任务，不修改原运行记录；禁止向用户直出「派生新运行」。
  - **诊断与运行日志**（``diagnostics`` 页）：现行入口名称，禁止再写旧名「诊断与工具」。
- **四个近义修改概念（严格区分边界，不得混用）**
  - **订正**（``revision``）：对已有译文执行整体审校与改写，生成订正预览后独立写回（支持批量与同步两种执行方式）。
  - **润色提案**（``revision_proposal``）：订正流程中导出语料供外部或模型审阅后导入的候选修改清单；由用户逐条勾选确认后再进入预览与写回。
  - **修补**（``repair``）：针对已有译文或检查报告中的结构、占位符、语法等局部问题执行定点修复（CLI ``repair``，当前仅支持 Ren'Py）。
  - **补译**（``retry``）：针对批量翻译包中失败或缺失的词条生成子翻译包（补译包）重译，检查通过后合并回父翻译包（``build-retry`` → ``merge-retry``）。
- **禁止向用户直出内部实现术语**：``schema 1``、``typed JSON path``、``approved 行``、``派生新运行``、``outcome_unknown``（用户提示统一写「结果未知」，仅 CLI/技术文档保留英文标识）。
"""
from __future__ import annotations

from typing import Any

from foundation import doctor_recommendations as doctor_rec
from providers.sync_model_backend import MAX_SYNC_TIMEOUT_SECONDS, MIN_SYNC_TIMEOUT_SECONDS

APP_BRAND_COPY = {
    "name": "Ren'Py Translation Lab",
    "window_title": "Ren'Py Translation Lab - 图形工作台",
    "subtitle": "翻译工作台",
    "icon_accessible_name": "Ren'Py Translation Lab 应用图标",
}

SYNC_KEYWORD_SCAN_MESSAGE = '正在提取关键词与段落概要；每个请求返回后保存响应，可停止后继续提取。'
SYNC_KEYWORD_COPY = {
    'scanning': '正在扫描关键词原文…',
    'processed': '本轮已处理 {current}/{total} 个请求块',
    'pending_processed': '本轮待补已处理 {current}/{total} 个请求块（{percent:.1f}%）',
    'task_total': '任务总量：{count} 个请求块',
    'restored_valid': '已复用有效结果：{count} 个请求块（不计入本轮待补进度）',
    'queue_composition': '本轮任务组成：失败待重试 {failed} 个；响应不完整 {incomplete} 个；尚无结果 {missing} 个',
    'exporting_restored': '有效结果已恢复，正在生成报告…',
    'resumed': '载入历史处理记录：{count}',
    'current_request': '当前请求块：{key}',
    'validating': '正在核对原文与项目材料',
    'waiting': '正在等待关键词服务响应',
    'unknown_title': '确认恢复未收到结果的请求',
    'unknown_message': '上次中断时有 {count} 个请求尚无已保存的响应，服务可能已经处理。'
                       '已保存响应会直接复用；继续会重新发送这些结果未知的请求，可能重复计费。',
    'resume': '确认继续提取',
    'resume_tooltip': '继续当前项目最近的同步关键词任务，直接复用完整有效结果；'
                      '只处理缺失、失败和不完整块，不完整块每次续跑最多新增一轮修复；'
                      '结果未知时会先提示确认。',
    'partial_heading': '同步关键词提取部分完成',
    'partial_message': '部分请求失败或结果不完整；继续提取会复用有效成果，只补缺失、失败和不完整块。',
    'completed_heading': '同步关键词提取完成',
    'completed_message': '已加载提取结果，可审核术语候选。',
    'ready_heading': '同步关键词提取可继续',
    'ready_message': '已加载保存进度，点击「继续提取」继续；已保存响应会直接复用。',
    'saved_records': '已保存处理记录：{current}/{total}',
    'concurrency': '请求并发上限：{max_in_flight}',
    'peak_concurrency': '峰值在途请求：{peak_in_flight}',
    'rate_limit_events': '限流触发：{count} 次',
    'response_counts': '服务响应：成功 {successful} 个；失败 {failed} 个',
    'valid_progress': '完整有效请求块：{current}/{total}（{percent:.1f}%）',
    'incomplete_responses': '响应不完整：{count} 个请求块',
    'candidates': '关键词候选：{count:,} 个',
    'quarantined_candidates': '待复核隔离候选：{count:,} 个',
    'processed_chunks': '已处理请求块：{parsed}/{expected}',
    'whole_chunk_retries': '整块重试：{count} 次',
    'summaries': '剧情概要：{count:,} 条',
}
SYNC_REVISION_COPY = {
    'resume': '继续订正',
    'resume_tooltip': '复用当前项目最近的同步订正响应，继续生成预览。',
    'resume_heading': '正在继续同步订正',
    'resume_message': '正在复用已保存的响应并生成订正预览。',
    'ready_heading': '同步订正可继续',
    'ready_message': '点击「继续订正」生成预览，已保存的响应会直接复用。',
    'preview_heading': '已生成同步订正预览',
    'preview_message': '请核对订正预览，写回条件以预览检查为准。',
    'unknown_confirm': '确认继续订正',
    'resume_error': '无法继续同步订正',
    'legacy': '该任务没有同步订正检查点，未保存的响应无法恢复。',
    'applied': '该任务已写回，请新建同步订正任务。',
    'saved': '已保存首轮响应 {current}/{total}',
    'resumed': '本轮开始前已保存 {count} 个首轮响应',
    'command': '继续同步订正并重建预览',
    'retry_command': '确认重试结果未知的订正请求',
}
MV_PREPARATION_COPY = {
    'ready': '当前范围的库已准备，可用于对应执行方式的检索；这不表示真实游戏验收完成。',
    'empty': '当前范围已准备为 0 条记录；本次检索将为空。',
    'missing': '尚无有效语料或已准备的库，请核对输入并重新预建。',
    'disabled': '请先启用对应执行方式的上下文开关并保存。',
    'scope': '上下文范围：{strategy}（跟随模型设置中的默认执行方式）',
    'reviewed_history_not_configured': '请先配置独立审阅的双语历史文件。',
    'reviewed_history_missing': '找不到独立审阅的历史文件，请核对路径。',
    'no_reviewed_history': '输入尚无已批准的历史记录，请完成独立审阅。',
    'failed': '预建未成功完成，请查看诊断与运行日志。',
    'failed_resumable': '预建未完成，已保存部分向量进度。排除错误后再次预建，将核对输入并续建；完整校验前不会用于翻译。',
    'saved_response_invalid': '已保存的服务响应未通过校验。再次预建会读取本地回执，请查看下方的回执文件名。',
    'outstanding_dispatch_scope_changed': '有一批请求待确认。请使用原来的输入、执行方式和向量设置恢复该批。',
}

BOOTSTRAP_FAILURE_STAGES = {
    'store_load': '读取索引库', 'store_identity': '校验索引身份',
    'checkpoint_load': '读取向量进度', 'checkpoint_selection': '核对可复用向量',
    'checkpoint_save': '保存向量进度', 'metadata_write': '保存索引状态',
    'material_validation': '校验输入材料', 'embedding_request': '请求向量',
    'receipt_save': '保存服务回执',
    'embedding_response_validation': '校验向量返回值', 'store_write': '写入完整索引',
}
BOOTSTRAP_FAILURE_REASONS = {
    'authentication': '向量服务身份验证失败。',
    'permission': '向量服务拒绝访问。',
    'rate_limit': '向量服务限流或配额不足。',
    'timeout': '向量请求超时。',
    'unavailable': '向量服务或连接暂时不可用。',
    'cancelled': '向量请求已取消。',
    'invalid_request': '向量请求或配置无效。',
    'invalid_response': '向量返回值未通过校验。',
    'local_error': '本地文件或系统操作失败。',
    'internal_error': '本地处理发生异常。',
    'provider_error': '向量请求失败，具体原因未知。',
}
BOOTSTRAP_FAILURE_COPY = {
    'unknown': '失败原因未知，现有诊断不足以确定根因。',
    'unknown_value': '未知',
    'http_unknown': 'HTTP 状态：未提供',
    'batch': '失败批次：{start}-{end}/{total}（本轮待生成）',
    'retryable_true': '自动重试策略：适用（有次数上限）',
    'retryable_false': '自动重试策略：不适用（不代表再次预建必然失败）',
    'diagnostic_persistence_failed': '失败诊断未能写入索引目录；请保留本次运行日志。',
}

SAFETY_LEVEL_LABELS = {
    "safe": "可写回",
    "warn": "需处理",
    "block": "禁止写回",
}

SHELL_WRITEBACK_STATUS_COPY = {
    "idle": "写回门禁 · 尚未检查",
    "safe": "写回门禁 · 可安全写回",
    "no_apply": "写回门禁 · 安全完成，无需写回",
    "applied": "写回门禁 · 已完成写回",
    "running": "写回门禁 · 检查中",
    "warning": "写回门禁 · 需要处理或重查",
    "blocked": "写回门禁 · 禁止写回",
}

MV_PROJECT_COPY = {
    'setup_title': '准备 MV 项目',
    'setup_heading': '已识别 RPG Maker MV，接下来准备项目',
    'setup_message': '已自动识别引擎并定位游戏内容目录。补齐下面的材料后，继续检查文本范围。',
    'setup_target': '目标游戏内容目录',
    'setup_source': '原版游戏目录',
    'setup_window': '已核对的兼容性清单',
    'setup_window_hint': '选择已经核对的 MV 核心／插件清单（支持窗口 JSON）。此清单用于兼容性核对，文本范围沿用当前项目；保存后继续检查文件身份和覆盖审阅。',
    'setup_source_hint': '选择可信原版副本，可选择游戏外壳目录或 www；须与目标副本分离。',
    'setup_full_scope': '检查范围：完整游戏，按当前启用的文本字段检查；覆盖审阅通过后才能开始翻译。',
    'setup_selected_scope': '检查范围：沿用已保存的文件／精确位置选择。',
    'setup_source_missing': '需要选择可信原版游戏目录。',
    'setup_window_missing': '需要选择已核对的兼容性清单。',
    'setup_save': '保存并检查文本范围',
    'setup_tip': '补齐原版目录与兼容性清单，再检查游戏文本范围。',
    'engine_mismatch_heading': '游戏引擎与项目目录不匹配',
    'engine_mismatch': '当前按 Ren\'Py 配置，但所选目录包含 RPG Maker {engine} 游戏材料。',
    'engine_mismatch_mv_action': '点击「准备 MV 项目」，使用检测结果并选择原版目录与已核对的兼容性清单。游戏内容目录：{content_root}。',
    'engine_mismatch_mz_action': '当前不支持 RPG Maker MZ；请切换到受支持的项目。',
    'prepare_unsupported': '当前引擎不使用 Ren\'Py 准备流程；请配置可信原始源与独立目标副本。',
    'coverage_export': '导出覆盖材料',
    'coverage_export_tip': '导出当前候选清单、独立覆盖报告和待填写审阅模板；不会批准范围或写入游戏。',
    'engine_label': '游戏引擎',
    'engine_description': '缺省配置可识别 MV。SugarCube 项目需显式选择 sugarcube，并填写原始 HTML 和译版输出路径。',
    'source_label': 'MV 原始源目录',
    'source_description': '可信原始内容根目录（含 data / js）；须与项目列表中的目标副本分离且不互相嵌套。',
    'window_label': 'MV 支持窗口文件',
    'window_description': '已审计的核心／插件兼容性摘要文件（兼容版本）；另需导入当前覆盖审阅，原生验收仍单列。',
    'reuse_checked': '有效代表 {valid_items}/{dispatch_items}，有效位置 {valid_positions}/{expected_positions}，'
                     '其中复用 {reused_positions}，缺失 {missing_positions}',
    'reuse_label': 'MV 复用同地图重复点击事件',
    'reuse_description': '仅派发代表位置。检查时展开到选中成员并逐项校验，存在目标冲突时停止。',
    'concurrency_label': 'MV 同步请求并发上限',
    'concurrency_description': '控制单次 MV 耐久同步翻译的最大在途请求数（1–32，默认 1 串行）。仅对新任务生效，恢复任务始终沿用启动时冻结的并发策略；与 SugarCube 并发独立。',
    'occurrence_scope_label': 'MV 精确位置范围文件（可选）',
    'occurrence_scope_description': '独立位置清单文件（兼容版本），绑定原始文件与原文字串摘要；只缩小请求范围，仍审计完整材料。留空沿用文件筛选。',
    'context_metadata_label': 'MV 章节／说话者证据文件（可选）',
    'context_metadata_description': '绑定已核实的 act／segment／route／speaker 证据及剧透守卫的 JSON（schema_version=1）；缺失字段保持 unknown，禁止仅凭地图编号或头像／气泡 ID 推断；私有游戏映射须保留在仓库外。',
    'display_fields_label': 'MV 附加显示字段（可选）',
    'display_fields_description': '留空仅处理叙事。逐行填写 system_terms（System.json 固定术语白名单）、map_display_name（地图顶层 displayName）；精确位置文件可进一步缩小。改动后须重新审阅与建计划。',
    'display_fields_invalid': 'MV 附加显示字段只能填写不重复的 system_terms、map_display_name。',
    'history_label': 'MV 已审阅双语历史文件（可选）',
    'history_description': '包含精确 JSON 路径、源文件／支持窗口摘要及真实审阅者的 MV JSONL 文件；仅已批准的记录可入库。目标中文和 UI／图片初稿不会自动成为历史语料。',
    'unsupported': 'MV 支持批量翻译（Gemini Batch）、同步翻译、同步关键词与原文／已审阅历史预建；外部工作包、订正、Story Memory 和项目分析暂未支持。',
    'scope_ready': 'MV 当前已审阅文本范围可使用批量翻译（Gemini Batch）或同步翻译；真实游戏原生验收仍待完成。',
    'export_unsupported': 'MV Batch 写入已绑定的独立目标副本；另目录导出仅支持 Ren\'Py。',
    'repair_unsupported': 'MV Batch 请使用「生成补译包 → 合并补译 → 重新检查」处理失败项。同步修补仅支持 Ren\'Py。',
    'scope_empty': 'MV 当前已审阅文本范围没有待译条目；全游戏覆盖与原生验收仍单列。',
    'checked_heading': 'MV 文本范围检查完成',
    'review_required_heading': 'MV 文本已扫描，待覆盖核对',
    'review_required_steps': '下一步：导出覆盖材料 → 独立核对原文与候选清单 → 导入核对结果。',
    'unsupported_count': '另有 {count} 个未支持候选，详情与导出材料中保留定位；不计入待译条数。',
    'compat_inspect': '调查游戏兼容性（只读）',
    'compat_inspect_tip': '静态读取 MV 六个核心脚本、插件注册表与全部已注册插件（含禁用项），不执行游戏脚本、不修改游戏文件。',
    'compat_export': '导出待审阅清单…',
    'compat_export_tip': '将兼容性报告、待审阅支持窗口草稿与核对说明导出到游戏目录外的独立目录；草稿不可直接充当已批准文件。',
    'compat_draft_notice': '调查报告与待审阅草稿不可直接充当已批准的支持窗口文件，也不会覆盖已有决定。',
    'compat_status_labels': {
        'verified': '已核对',
        'unknown': '未知（待人工核对）',
        'material_changed': '材料已变更（需重新审阅）',
        'unsupported': '不支持或存在阻断',
    },
    'compat_empty_hint': '可点击「调查游戏兼容性（只读）」检查核心脚本、插件注册表与版本冲突；结果不会自动填入批准文件。',
    'compat_dialog_section': '兼容性调查（只读）',
    'compat_export_title': '选择待审阅清单导出目录',
    'compat_export_done': '已导出只读调查材料（不会自动填入批准文件）：{export_dir}',
}


def mv_compatibility_status_label(status: str) -> str:
    """Map MV compatibility investigation status to user-facing Chinese text."""
    return MV_PROJECT_COPY['compat_status_labels'].get(
        str(status or '').strip(),
        MV_PROJECT_COPY['compat_status_labels']['unknown'],
    )

PROJECT_SETTINGS_COPY = {
    'root_labels': {
        'renpy': '游戏 work 目录：',
        'rpgmaker_mv': '目标游戏内容目录：',
        'sugarcube': '项目根目录：',
        'default': '当前项目目录：',
    },
    'engine_hints': {
        'renpy': "配置当前 Ren'Py 项目的 translator_config.json 参数与准备流程。切换项目目录请前往「项目列表」。",
        'rpgmaker_mv': (
            '配置 RPG Maker MV 项目的原始源目录、已核对支持窗口与可选文本范围；'
            '目标内容副本请在「项目列表」切换。'
            + MV_PROJECT_COPY['unsupported']
        ),
        'sugarcube': '配置 Twine SugarCube 项目的原始 HTML、独立译版输出路径及运行预算。切换项目目录请前往「项目列表」。',
        'unknown': '当前配置的引擎不受支持，请先在「游戏引擎」中选择 renpy、rpgmaker_mv 或 sugarcube。',
    },
    'section_titles': {
        'common': '项目与资源',
        'renpy_prepare': "准备流程（Ren'Py）",
        'rpgmaker_mv': 'RPG Maker MV 配置',
        'sugarcube': 'Twine SugarCube 配置',
    },
}


def mv_reuse_label(info):
    """Show the CLI's physical and representative counts without inferring completion."""
    if not info:
        return ''
    if info.get('conflict_groups'):
        return f"重复事件存在 {info['conflict_groups']} 组目标冲突，已阻止派发"
    return ('重复事件复用 · 选中 {selected_positions} 个位置，待译 {pending_positions}，'
            '派发 {dispatch_items}，复用 {reused_positions}').format_map(info)


def mv_context_status_label(status):
    """Display enablement and verified preparation separately, preserving unknown counts."""
    status = status or {}
    labels = {'disabled': '未启用（尚未准备）', 'missing': '尚未准备（缺少有效库或语料）', 'stale': '材料或审阅输入已变化，需重新预建',
              'incompatible': '向量身份不兼容，需重建', 'failed': '准备失败', 'ready': '已准备'}
    text = labels.get(status.get('status'), '准备状态：未知')
    if status.get('record_count') is not None:
        text += f" · 当前记录 {status['record_count']}"
    return text

EXTERNAL_WORK_COPY = {
    'work-export': '外部初译：导出工作包（实验）',
    'work-read': '外部初译：读取材料',
    'work-submit': '外部初译：接收成果',
    'work-status': '外部初译：包内剩余、原生范围与恢复状态',
    'check': '外部初译：结构与质量检查',
    'work-preview': '外部初译：生成绑定预览',
    'work-apply': '外部初译：写回或恢复',
}

EXTERNAL_WORK_PRESERVED_COPY = '外部初译：含原生音效/符号空槽（须显式提交译文或原文）'

CHECK_STATUS_LABELS = {
    "ready": "可写回（无质量报警）",
    "ready_with_warnings": "可写回，有质量报警",
    "blocked": "禁止写回",
}

QUALITY_GATE_LABELS = {
    "pass": "无质量报警",
    "needs_review": "需人工复核",
    "acknowledged": "质量报警已确认",
}

QUALITY_DELIVERY_NOTICE = "可写回 ≠ 可交付：写回门禁只证明结构安全，质量报警处理完前不建议交付。"
QUALITY_POLICY_JSON_PLACEHOLDER = "JSON 对象，留空或填 {} 使用默认规则"
QUALITY_POLICY_INVALID_COPY = "质量检查策略必须是 JSON 对象。"
QUALITY_POLICY_SETTING_COPY = (
    "填写 JSON 对象。留空或填 {} 使用默认规则。"
    "检查阶段的确定性质量规则。规则 disposition 可设为 warning / blocker / off。"
    "language_allowed_latin_tokens 仅豁免英文残留、英文后缀和说话人标签；"
    "typography_exempt_latin_tokens 仅豁免中英文间距；"
    "旧 allowed_latin_tokens 仍同时豁免两类规则。"
    "choice_label_paragraph 检查 SugarCube 短选项是否疑似填入段落正文。"
    "garbled_phrases 是错乱词黑名单；修改后需重新运行 check。"
)
QUALITY_REPORT_EXPORT_LABEL = "导出 HTML 报告"
QUALITY_REPORT_EXPORT_TITLE = "导出质量体检报告"
QUALITY_REPORT_EXPORT_SUCCESS = "质量体检报告已导出。"

DIAGNOSTICS_LOG_COPY = {
    "tab_title": "诊断与运行日志",
    "manifest_read_failed": "无法读取任务记录，请先在诊断与运行日志刷新上下文。",
    "show_action": "显示运行日志",
    "hide_action": "隐藏运行日志",
    "section_label": "原始命令输出",
    "empty_state": "当前没有运行日志。任务输出出现后会显示在这里。",
    "empty_accessible_name": "运行日志为空",
    "toggle_hint": "显示或收起原始命令输出。",
    "command_field_hint": "可用方向键横向查看完整命令；点击右侧按钮复制全部内容。",
}

DOCTOR_MODE_LABELS = {
    'mv_setup_required': 'MV 项目准备',
    'engine_mismatch': '引擎与项目目录不匹配',
    'mv_narrative': 'MV 叙事模式',
    "can_generate_template": "可生成翻译模板",
    "existing_tl_only": "已有翻译模板",
    "blocked_missing_template": "缺少模板且无法生成",
}

JOB_STATE_LABELS = {
    "JOB_STATE_SUCCEEDED": "已完成",
    "JOB_STATE_FAILED": "失败",
    "JOB_STATE_CANCELLED": "已取消",
    "JOB_STATE_EXPIRED": "已过期",
    "JOB_STATE_PENDING": "排队中",
    "JOB_STATE_RUNNING": "处理中",
}

REVIEW_RETRY_COPY = {
    "title": "上次模型请求的结果未知",
    "question": "请求已派发，本地没有保存到回执。供应商可能已计费，重试可能再次收费。确认只重试这一次请求吗？",
    "confirm": "确认重试该请求",
    "paused": "已暂停，未自动重发。核对供应商用量后，可再次继续并确认重试。",
    "refused": "重试确认已失效或检查点与当前材料不匹配。请核对原任务和输入，再普通续跑。",
    "retrying": "正在重试已确认的请求",
    "analysis_saved": "已保存本次响应。请再次运行「生成摘要」以继续剩余请求。",
    "review_saved": "已处理本次请求。请点击「继续审查」执行剩余单元。",
    "analysis_command": "项目分析·确认重试未知请求（可能重复计费）",
    "review_command": "最终审校·确认重试未知请求（可能重复计费）",
}

FINAL_REVIEW_RECOVERY_MESSAGE = "已有审校响应保存到本地。点击「继续审查」可恢复结果并更新报告。"
FINAL_REVIEW_SYNC_COMMAND_LABEL = "执行或恢复同步最终审校"

# Stable final-review unit error classifications (#486). Unknown codes stay as
# the raw identifier so machine detail is not hidden.
FINAL_REVIEW_FAILURE_REASON_LABELS = {
    "failed_to_parse_model_json": "模型 JSON 解析失败",
    "missing_findings": "结果缺少 findings 数组",
    "schema": "结果 schema 不符",
    "duplicate_item": "同一词条重复 finding",
    "missing_response_text": "响应缺少文本",
    "missing_result_row": "缺少结果行",
    "row_error": "结果行返回错误",
    "input_digest_mismatch": "审校输入已变化",
    "review_unit_failed": "未分类失败",
}

APP_SHUTDOWN_COPY = {
    "active_title": "任务仍在运行",
    "active_heading": "关闭前需要停止本机正在运行的任务。",
    "active_detail": (
        "停止只影响本机进程、下载和状态轮询；已经提交到云端的任务会继续运行，"
        "不会被远程取消。"
    ),
    "confirm": "停止任务并退出",
    "cancel": "取消",
    "stopping": "正在安全停止后台任务，完成后将自动退出…",
    "stalled": "部分后台任务仍在停止；窗口会保持打开，直到线程真实结束。",
}

# Workspace setup dialog: cooperative stop of the SDK download worker.
WORKSPACE_SETUP_STOP_COPY = {
    "cancelling": "正在取消 SDK 下载…任务真正结束后可重试或跳过。",
    "waiting_close": "正在等待 SDK 任务结束，窗口将在任务完成后自动关闭。",
    "still_stopping": "SDK 任务仍在结束，请稍候再试。",
    "cancelled": "SDK 安装已取消。",
}

MANIFEST_MODE_LABELS = {
    "translation": "普通翻译",
    "revision": "订正",
    "keyword_extraction": "关键词提取",
}

VERSION_ASSET_COPY = {
    "export_snapshot": "版本资产·导出项目快照",
    "export_snapshot_diagnostics": "版本资产·快照错误详情（JSON）",
    "reconcile_snapshots": "版本资产·比较两个快照",
    "build_translation_records": "版本资产·冻结译文记录",
    "build_reuse_candidates": "版本资产·生成复用候选",
    "import_reuse_decisions": "版本资产·导入复用决策",
    "export_reuse_results": "版本资产·导出复用结果",
}

DURABLE_SYNC_COPY = {
    "start": "同步翻译·开始",
    "resume": "同步翻译·继续",
    "resume_frozen": "同步翻译·从已保存的计划继续",
    "status": "同步翻译·状态",
    "cancel": "同步翻译·取消",
    "derive": "同步翻译·复用结果新建任务",
    "check": "同步翻译·检查并生成差异预览",
    "apply": "同步翻译·写回已检查预览",
}

TRANSLATION_PLAN_COPY = {
    "current": "翻译计划：已绑定共享翻译计划",
    "legacy": (
        "翻译计划：旧版兼容模式；仍执行原有源文件与检查安全校验，"
        "但不包含请求级时效绑定，建议重新生成任务。"
    ),
    "fingerprint": "翻译计划指纹",
    "requests": "规范化请求数",
    "context_truncated": "上下文裁剪请求数",
    "context_dropped": "上下文舍弃记录数",
    "context_provider_downgrade": "上下文供给降级数",
}

CONTEXT_LIBRARY_COPY = {
    "empty_title": "尚未启用上下文库",
    "empty_body": (
        "请先在设置 · 上下文启用记忆库、原文索引或项目剧情分析并保存，"
        "然后回到这里开始准备。"
    ),
    "project_gate_body": "选择项目并运行环境检查后，才能预建记忆库、原文索引或开始项目分析。",
    "status_process_start_failed": "无法启动上下文库状态读取进程。",
    "status_process_failed": "上下文库状态读取进程异常退出（code={code}）。",
    "status_timeout": "上下文库状态读取超时，请稍后重试。",
    "engine_unsupported": "当前引擎暂不支持此项上下文能力。",
    "sugarcube_analysis_unsupported": "SugarCube 项目分析当前未支持",
}

CONTEXT_SETTINGS_ENGINE_COPY = {
    "mv_title": "RPG Maker MV 上下文支持范围",
    "mv_body": (
        "MV 项目支持历史译文检索（RAG）与原文索引；剧情记忆与项目剧情分析暂未适配，"
        "未适配开关已锁定（已开启项可取消勾选后保存）。"
    ),
    "sugarcube_title": "SugarCube 上下文支持范围",
    "sugarcube_body": (
        "SugarCube 项目仅使用术语表与全局宏设定，本页的 RAG、原文索引、剧情记忆与"
        "项目剧情分析均暂未适配（已开启项可取消勾选后保存）。"
    ),
    "unsupported_tip": "当前引擎暂不支持此项上下文能力。",
    "unsupported_checked_tip": "当前引擎暂不支持此项；请取消勾选并保存以关闭。",
}

TASK_PROJECT_GATE_COPY = {
    "title": "先完成环境检查",
    "action": "去环境检查",
    "status_section_title": "任务状态",
    "project_hint": "请先选择项目",
    "batch_body": "选择项目并运行环境检查后，才能开始翻译。",
    "sync_translation_body": (
        "选择项目并运行环境检查后，才能开始同步翻译。"
        "默认先生成差异预览，确认后才写回。"
    ),
    "keywords_body": (
        "选择项目并运行环境检查后，才能提取关键词，或打开已有的候选文件审核。"
        "生成的候选报告附带历史首次译法与保留提示，人工审核后可合并到 glossary.json。"
    ),
    "revision_body": (
        "选择项目并运行环境检查后，才能生成订正预览；确认预览后才可写回。"
    ),
}

# Standalone keyword candidate entry (#539). The primary action is named after
# the user's goal (审核并合并到术语表); the on-disk format name (JSONL) stays in
# file information, tooltips and the file picker instead of the button label.
KEYWORD_CANDIDATE_COPY = {
    "sugarcube_start": "离线预筛术语",
    "sugarcube_done": "已预筛 {count} 条候选，可打开审定并填写译名。",
    "sugarcube_empty": "未找到满足跨 passage 条件的候选。",
    "sugarcube_failed": "离线术语预筛失败，请查看诊断日志。",
    "sugarcube_codex_start": "导出图鉴/词典术语",
    "sugarcube_codex_tooltip": "仅读取项目设置的图鉴/词典索引与条目范围，离线导出单次词头、独立条目位置与明示别名证据；不写入术语表。",
    "sugarcube_codex_done": "已从图鉴/词典范围导出 {count} 条待审候选，可打开审定并核对条目与别名证据。",
    "sugarcube_codex_empty": "选定的图鉴/词典范围内未找到可定位的结构化术语候选。",
    "codex_entry_evidence": "图鉴条目：{passage}",
    "codex_alias_evidence": "图鉴别名：{passage}（{related}）",
    "codex_index_evidence": "索引标签：{passage}",
    "decision_title": "审定决策",
    "decision_labels": {"pending": "待定", "translate": "填写译名", "preserve": "保留原文", "skip": "跳过"},
    "passage_evidence": "{count} 个 passage",
    "editable_review_hint": "可直接编辑译名或选择保留原文。待定和跳过的候选不会写入术语表。",
    'running_hint': '关键词任务正在运行；结束后可审核并合并候选。',
    "open_action": "打开候选文件",
    "open_tooltip": (
        "打开已有的关键词候选 JSONL（外部生成或此前导出的报告），"
        "查看来源、条数与术语表目标后再审核合并；打开和预览都不会写入术语表。"
    ),
    "review_action": "离线复核结果",
    "review_tooltip": (
        "对已保存的关键词 manifest / 检查点执行只读离线证据复核（零模型调用），"
        "区分去重前后计数与定位证据，不修改原始任务包或词表。"
    ),
    "review_dialog_title": "选择已保存的关键词 manifest.json",
    "review_dialog_filter": "关键词任务记录 (manifest.json);;JSON 文件 (*.json);;所有文件 (*)",
    "review_running": "当前有任务正在运行；请先停止或等待完成，再执行离线复核。",
    "review_no_project": "请先在「项目与环境」选择 Ren'Py 或 RPG Maker MV 项目，再执行离线复核。",
    "review_unsupported": "当前项目引擎不支持 review-keywords 离线复核。",
    "review_unavailable_title": "暂时无法离线复核",
    "review_running_heading": "正在离线复核关键词证据",
    "review_running_message": "正在只读核对已保存的关键词响应与定位证据（零模型调用）。",
    "review_done_heading": "关键词离线复核完成",
    "review_warning_heading": "关键词离线复核完成（存在待复核或需重试项）",
    "review_failed_heading": "关键词离线复核失败",
    "review_failed_message": "未能完成只读离线复核，请查看下方诊断信息。",
    "open_dialog_title": "选择关键词候选 JSONL 文件",
    "open_dialog_filter": "关键词候选 JSONL (*.jsonl);;所有文件 (*)",
    "open_running": "关键词任务正在运行；请先停止或等待完成，再打开候选文件。",
    "open_no_project": "请先在「项目与环境」选择项目并完成环境检查，再打开候选文件。",
    "open_project_not_ready": (
        "项目尚未通过环境检查；请先在「项目与环境」完成检查，再打开候选文件。"
    ),
    "unavailable_title": "暂时无法打开候选文件",
    "invalid_title": "无法读取候选",
    "empty_title": "没有可审核的候选",
    "empty_body": "候选文件中没有可审核的术语条目；未修改术语表。",
    "source_external": "外部候选文件",
    "source_extraction": "批量提取结果",
    "source_sync": "同步提取结果",
    "format_name": "关键词候选 JSONL",
    "info_hint": "打开与预览只做读取和审核；只有明确勾选并确认后才会写入术语表。",
    "merge_action": "审核并合并到术语表",
    "merge_tooltip": (
        "审核并勾选关键词候选，确认后写入当前项目的 glossary.json；不会修改 .rpy 脚本。"
    ),
    "merge_dialog_title": "审核并合并到术语表",
    "merge_unavailable_title": "无法合并关键词",
    "merge_no_candidates": (
        "没有已解析的关键词候选；请先完成关键词提取，"
        "或用「打开候选文件」加载已有候选后再审核合并。"
    ),
    "stale_title": "审核上下文已过期",
    "stale_project": "项目已切换，本次审核上下文已过期；请重新打开候选文件。",
    "stale_selection": "当前候选已切换，本次审核上下文已过期；请重新打开候选文件。",
    "stale_candidates": "候选文件已不存在或内容已被替换；请重新打开候选文件。",
    "stale_glossary": "术语表目标已变化，本次审核上下文已过期；请重新打开候选文件。",
}

KEYWORD_MERGE_TABLE_HEADERS = (
    "写入", "原文术语", "建议译法", "类别", "置信度", "术语分区", "历史首次译法", "提示",
)
KEYWORD_CATEGORY_LABELS = {
    "character": "人物", "place": "地点", "item": "物品", "ability": "能力",
    "concept": "概念", "term": "术语", "relationship": "关系", "other": "其他",
}
KEYWORD_GLOSSARY_SECTION_LABELS = {
    "preserve_terms": "保留原文", "normalize_map": "统一译法",
    "non_translatable_exact": "精确保留原文",
}

REVISION_PROPOSAL_COPY = {
    "action": "导入润色提案",
    "tooltip": "导入结构化 JSONL 提案，校验并准备待选候选；明确选择后才生成预览。不会修改 .rpy。",
    "dialog_title": "选择润色提案 JSONL",
    "corpus_dialog_title": "选择配套语料 manifest",
    "corpus_choice_title": "配套语料",
    "corpus_choice_body": "未找到同目录的语料 manifest。可选择配套语料，或明确继续按提案中的身份与快照校验。取消不会启动导入。",
    "corpus_choose": "选择配套语料",
    "corpus_without": "无配套语料，继续校验",
    "corpus_cancel": "取消导入",
    "running": "正在校验提案并准备候选会话。",
    "result_title": "润色提案候选",
    "select_action": "筛选并生成订正预览",
    "selection_hint": "只会把明确勾选的有效候选交给订正预览；无效、过期、冲突和无需修改项不能写回。",
    "selection_dialog_title": "筛选并选择润色候选",
    "selection_valid_only": "只看有效候选",
    "selection_select_all": "全选筛选中有效",
    "selection_clear": "清空选择",
    "selection_confirm": "生成订正预览",
    "selection_running": "正在确认润色候选并生成订正预览。",
    "selection_stale": "项目或提案文件已变化，候选会话已过期；请重新导入当前项目。",
}

REVISION_GUIDANCE_COPY = {
    "model_title": "模型订正与写回",
    "external_title": "外部提案与人工审校",
    "empty": ("尚无订正结果", "模型订正请点击「生成订正预览」；人工或外部润色可先导出语料，再「导入润色提案」或「逐条审校」。"),
    "running": ("任务运行中", "查看「任务状态」和「运行日志」；需要中断本机执行时点击「停止」。停止本机执行不会取消已提交的云端任务。"),
    "stopping": ("正在停止本机执行", "等待进程退出后，再按当前任务记录继续或重新生成。"),
    "stopped": ("本机执行已停止", "查看「任务状态」确认中断步骤。「继续订正」可用时可恢复任务。"),
    "waiting": ("等待任务结果 / 恢复", "点击「继续订正」恢复当前任务，完成后查看订正预览。"),
    "waiting_unavailable": "查看「任务状态」确认当前任务记录；「继续订正」尚不可用，请先核对当前项目与任务。",
    "preview": ("预览已完成，尚未允许写回", "查看「任务状态」中的预览报告和检查详情；没有可写回项时，处理问题后重新生成预览。"),
    "ready": ("预览允许写回，等待确认", "请先阅读预览报告并确认修改；点击「写回订正」通过快照与门禁校验后写入项目文件。"),
    "applied": ("写回操作已完成", "查看「任务状态」中的实际写回数量及失败项；部分写回需处理剩余问题。"),
    "select": ("提案已导入，等待选择", "点击「筛选并生成订正预览」，明确勾选有效候选以生成预览报告。"),
    "invalid": ("提案没有当前有效候选", "查看候选摘要中的过期、无效或冲突项，修正后重新导入当前语料。"),
    "review": ("逐条审校中", "填写建议译文和修改原因，保存草稿；用真实审校者名称确认审校决定。选中草稿生成提案后仍须选择候选、预览、确认和写回。"),
    "corpus": ("语料已导出，等待提案", "可「逐条审校」当前语料，或交给人工 / Agent 起草提案后再「导入润色提案」。"),
    "failed": ("当前步骤失败或被阻止", "查看「任务状态」和「运行日志」；处理失败项后继续任务或重新生成预览，不能跳过检查直接写回。"),
    "stale": ("结果已过期", "项目、任务或文件已变化；请重新检查当前项目并生成预览或导入提案，旧结果不能作为当前写回依据。"),
    "sync_empty": ("尚无同步订正预览", "点击「生成订正预览」；生成后先阅读报告，再按检查结论确认写回。"),
    "final_empty": ("尚无最终审校结果", "点击「开始最终审校」；完成后明确选择问题并生成订正预览，再确认写回。"),
    "final_select": ("最终审校完成，等待选择问题", "点击「选择问题并生成预览」，明确勾选要处理的问题以生成订正预览。"),
}

REVIEW_WORKSPACE_COPY = {
    "open": "逐条审校",
    "tooltip": "加载当前项目语料或已有审校索引；草稿、审校决定和提案不会直接修改游戏文件。",
    "dialog_title": "选择当前项目的润色语料或审校索引 manifest",
    "title": "普通译文逐条审校（当前语料快照）",
    "empty": "选择当前项目的润色语料后加载。审校决定和草稿不会修改游戏文件。",
    "loading": "正在后台构建并加载审校索引…",
    "loaded": "当前筛选范围共 {total} 条；勾选仅作用于本页。",
    "load_error": "审校索引加载失败：",
    "draft_error": "草稿保存或读取失败：",
    "unsaved_warning": "草稿保存失败。请从详细信息复制当前编辑内容，再继续切换项目或任务。",
    "draft_saved": "草稿已保存；游戏文件尚未修改。",
    "stale_draft": "草稿绑定的证据已变化；请重新核对并保存。",
    "decision_saved": "审校决定已保存；游戏文件尚未修改。",
    "decision_error": "决定保存失败：",
    "proposal_saved": "已生成 {count} 条提案并交给现有导入校验；游戏文件尚未修改。",
    "proposal_error": "提案未生成：",
    "reviewer_required": "请填写审校者名称。",
    "selection_required": "请明确选中本页至少一条草稿。",
    "missing": "未附着证据",
    "all_files": "全部文件",
    "file_filter": "文件路径筛选",
    "lifecycles": (("全部状态", ""), ("待审", "open"), ("忽略", "ignored"),
                   ("已处理", "resolved"), ("需复核", "needs_recheck")),
    "finding_options": (("全部问题", ""), ("有问题", "yes"), ("无问题", "no")),
    "severities": (("全部严重度", ""), ("高", "high"), ("中", "medium"),
                   ("低", "low"), ("提示", "info")),
    "speaker_filter": "角色筛选",
    "query_filter": "搜索原文或译文",
    "columns": ("文件/行", "角色", "原文摘要", "当前译文摘要", "状态/问题数"),
    "previous": "上一页", "next": "下一页", "next_open": "下一待审条目",
    "page": "第 {page} 页 · 匹配 {total} 条",
    "source": "原文", "current": "当前译文", "speaker": "角色",
    "context": "前后文", "findings": "问题与建议", "provenance": "来源记录",
    "glossary": "术语证据", "decision": "审校状态与历史",
    "proposed": "建议译文", "reason": "修改原因", "reviewer": "审校者",
    "note": "审校备注", "save_draft": "保存草稿", "ignored": "标记忽略",
    "resolved": "标记已处理", "reopen": "重新打开",
    "select_page": "选择本页", "export": "选中草稿生成提案",
    "export_tooltip": "仅使用当前页明确选中的完整草稿；之后仍须经过导入校验、选择和订正预览。",
}

REVISION_CORPUS_COPY = {
    "action": "导出润色语料",
    "tooltip": (
        "只读导出原文与当前译文的稳定 identity 语料；不会修改 .rpy。"
        "需要当前项目已通过环境检查且存在可导出的译文。"
    ),
    "running": "正在导出润色语料；扫描期间不会修改游戏脚本。",
    "gate_no_project": "请先选择项目。",
    "gate_doctor": "请先完成并通过当前项目的环境检查。",
    "gate_doctor_stale": "翻译文件最近发生过变化，请重新运行环境检查后再导出润色语料。",
    "gate_no_translations": "当前没有可导出的已有译文；请先准备或确认 TL 翻译文件。",
    "gate_running": "已有任务正在运行，请等待任务结束后再导出。",
    "gate_wrong_mode": "请在订正页的批量模式中导出润色语料。",
    "result_title": "润色语料导出结果",
    "open_output_dir": "打开输出目录",
    "copy_paths": "复制路径",
    "empty_result": "没有可导出的润色译文。",
    "success_message": "语料已生成；可交给人工或 Agent 通读和起草提案。",
    "source_changed_message": "语料已生成，但扫描期间源文件发生变化；请重新导出以获得一致快照。",
    "missing_artifact_message": "CLI 返回的导出 artifact 不完整；请查看运行日志并重试。",
    "invalid_result_message": "导出没有返回可识别的机器结果；请查看运行日志并重试。",
    "stale_message": "项目已切换，刚才的导出结果已丢弃；请在当前项目重新导出。",
}

USAGE_LEDGER_COPY = {
    "empty": "模型用量：当前项目暂无实际响应记录",
    "load_error": "模型用量账本读取失败，统计暂不可用",
    "total": "模型用量",
    "recent": "最近一次运行",
    "estimated_cost": "估算成本（非 provider 账单）",
    "actual_cost": "Provider 报告成本",
}

BATCH_MAX_OUTPUT_TOKENS_COPY = {
    "label": "批量输出 token 上限",
    "description": (
        "Batch 请求传给模型的 max_output_tokens，默认 12288。"
        "这是生成上限，实际费用按返回用量计算；截断时应检查失败块并缩小补译范围。"
    ),
}

BATCH_THINKING_COPY = {
    "default_label": "（模型默认）",
    "description": "留空表示不发送思考档，由模型使用默认行为；不等于关闭思考。已保存的明确档位会保留。",
}

CONTEXT_DEFAULTS_COPY = (
    "新项目的历史译文 RAG 默认关闭，Macro 和词法词表仍会注入。"
    "有可靠历史译文时可启用 RAG；跨场景需要原文参考时可启用原文索引。"
    "原文索引为独立开关，关闭 RAG 不会关闭它。"
)

SYNC_TIMEOUT_COPY = {
    "label": "同步单请求超时",
    "description": (
        "普通翻译、项目分析、关键词、订正、补译与 A/B 对比中，每次模型请求的等待上限；"
        "不是整次任务的总时限。允许范围 "
        f"{MIN_SYNC_TIMEOUT_SECONDS}–{MAX_SYNC_TIMEOUT_SECONDS} 秒。"
    ),
}

SYNC_RUN_ATTEMPT_LIMIT_COPY = {
    "label": "同步整轮尝试上限",
    "description": (
        "耐久同步单次运行允许的最大总请求尝试次数（含初次、重试和拆分）。"
        "0 表示使用默认值 100；低于待派发最少请求数时预检会阻断并给出建议值。"
    ),
}

SYNC_RUN_TIME_LIMIT_COPY = {
    "label": "同步整轮运行时限（秒）",
    "description": (
        "耐久同步单次运行从首次派发开始的墙钟总时限，与「同步单请求超时」独立。"
        "0 表示使用默认值 3600 秒；不会自动扩大用户设定上限。"
    ),
}

SYNC_CONTEXT_BEFORE_COPY = {
    "label": "同步前文条目数",
    "description": (
        "同步请求附带的局部前文条目数量；上下文取当前文件的对白顺序，"
        "包含已译邻句，并在可识别的多行翻译块或路线/场景边界处截断。"
        "逐句独立的 translate 块不会被当成场景边界。超过预算会被截断并记录诊断。"
        "0 表示关闭局部前文。"
    ),
}

SYNC_CONTEXT_AFTER_COPY = {
    "label": "同步后文条目数",
    "description": (
        "同步请求附带的局部后文条目数量；上下文取当前文件的对白顺序，"
        "包含已译邻句，并在可识别的多行翻译块或路线/场景边界处截断。"
        "逐句独立的 translate 块不会被当成场景边界。超过预算会被截断并记录诊断。"
        "0 表示关闭局部后文。"
    ),
}

PREPARE_SOURCE_GAME_DIR_COPY = {
    "label": "源 game 目录",
    "description": (
        "留空时自动选择，优先使用含脚本或 RPA 的 work/game。"
        "相对路径以当前 work 为基准，可填 ../original/game 优先使用原始副本。"
    ),
}

SYNC_MACRO_SETTING_FILE_COPY = {
    "label": "同步风格设定文件",
    "description": (
        "注入同步提示词的 macro_setting.md 路径。相对路径相对当前 work；"
        "切换项目时会同步到当前 work。留空则使用当前 work 下的 macro_setting.md。"
    ),
}

BATCH_MACRO_SETTING_FILE_COPY = {
    "label": "批量风格设定文件",
    "description": (
        "注入批量翻译提示词的风格文件。相对路径以当前 work 为基准。"
        "未配置路径且当前 work 有 macro_setting.md 时会预填该文件。"
        "留空保存会停用风格文件。"
    ),
}

MODEL_CONTRACT_COPY = {
    "partial_translation": (
        "部分模型结果未通过完整性合同，其余安全预览已生成。"
    ),
    "partial_keyword": (
        "部分模型结果缺失或无效；已保留通过合同的关键词候选，"
        "请查看请求块完整率和不完整请求。"
    ),
    "partial_revision": (
        "部分模型结果缺失或无效；已保留通过合同的订正项，请查看完整率和未解决项。"
    ),
    "completeness": "结果完整率",
    "chunk_completeness": "请求块完整率",
    "targeted_retries": "定点重试",
    "unresolved_items": "未解决结果",
    "partial_requests": "不完整请求",
}

PROMPT_CONTEXT_COPY = {
    "local_context": "局部上下文",
    "macro_setting": "风格设定",
}

PROBE_COPY = {
    "failed": (
        "试跑样本请求没有正常完成，请查看诊断日志中的 API、格式或任务记录错误；"
        "若 request row 与 chunk 不再匹配，请重建翻译包。"
    ),
}

PROJECT_ANALYSIS_COPY = {
    "start": "开始分析",
    "generate": "生成项目摘要",
    "resume_generation": "再次运行生成摘要可继续。输入匹配的已保存响应会自动复用。",
    "resumed_responses": "已复用本地响应：{count} 条",
    "generate_command": "项目分析·生成或续跑摘要",
    "refresh": "更新项目摘要",
    "rebuild": "重新分析",
    "review": "审查内容",
    "publish": "启用到翻译",
    "unpublish": "停止用于翻译",
    "review_title": "项目剧情分析 · 审查与启用",
    "review_heading": "先核对摘要变化与来源，再决定是否用于翻译",
    "review_confirm": "确认已审查",
    "review_publish": "审查并启用到翻译",
    "publish_tip": (
        "将待启用的项目摘要保存为翻译使用版本；启用前会核对游戏脚本是否变化。"
    ),
    "unpublish_tip": "停止在翻译中使用当前项目摘要；待审查内容和游戏脚本都会保留。",
    "rebuild_tip": "重新读取剧情节点、跳转与路线，并生成新的待审查项目摘要。",
    "publish_confirm_title": "确认启用项目摘要",
    "publish_confirm_body": (
        "将把当前待审查摘要设为翻译使用版本。只有设置中的“用于翻译”已开启，"
        "且游戏脚本自分析后没有变化时才会实际使用；不会修改游戏脚本。"
    ),
    "unpublish_confirm_title": "确认停止使用项目摘要",
    "unpublish_confirm_body": (
        "将立即停止在翻译中使用当前项目摘要；待审查内容和游戏脚本都会保留。"
    ),
}

PROJECT_ANALYSIS_ARTIFACT_LABELS = {
    "chunk": "剧情概要",
    "chunk_summary": "剧情概要",
    "scene": "剧情场景",
    "label": "场景节点",
    "label_summary": "场景节点",
    "route": "剧情路线",
    "route_summary": "剧情路线",
    "project_brief": "项目摘要",
}

PROJECT_ANALYSIS_RECORD_STATUS_LABELS = {
    "missing": "未生成",
    "draft": "待审查",
    "review_required": "待确认",
    "published": "已启用",
    "stale": "已过期",
    "failed": "失败",
}


def project_analysis_artifact_label(kind: str) -> str:
    """Return a user-facing Project Analysis artifact name."""
    return PROJECT_ANALYSIS_ARTIFACT_LABELS.get(str(kind or ""), "分析条目")


def project_analysis_record_status_label(status: str) -> str:
    """Return a user-facing Project Analysis lifecycle label."""
    return PROJECT_ANALYSIS_RECORD_STATUS_LABELS.get(str(status or ""), "未知")


# Engine / project-snapshot / reuse-candidate copy (#424 P6, #512).
AB_EXPERIMENT_COPY = {
    "engine_unsupported": "当前引擎或任务记录不支持翻译 A/B 对比。RPG Maker MV 尚未开放此功能。",
}

# The GUI calls existing P3/P4 services; it must not re-derive matching,
# candidate decisions, or Batch result export semantics.
ENGINE_SNAPSHOT_COPY = {
    "section_title": "引擎与快照",
    "open_dialog": "引擎与快照…",
    "open_dialog_tip": (
        "只读查看当前 engine / adapter 能力、已导出的项目快照、"
        "版本差异与跨版本复用候选；不会修改游戏文件。"
    ),
    "reuse_entry": "复用候选…",
    "reuse_entry_tip": "查看复用候选并提交人工 accept / reject；可导出到 Batch 结果，仍须经 check → apply 写回。",
    "dialog_title": "引擎与快照 / 复用候选",
    "dialog_intro": (
        "展示当前 adapter 能力边界、logs/project_snapshots 下的项目快照，"
        "并调用现有 reconciliation / reuse API 展示版本差异与复用候选。"
        "候选审校、决策导入和 Batch 结果导出均复用现有核心服务；不会直接修改游戏文件。"
    ),
    "overview_only_intro": "查看当前引擎的 Adapter 能力和覆盖核对路径。",
    "tab_overview": "引擎与能力",
    "tab_diff": "版本对比",
    "tab_reuse": "复用候选",
    "refresh": "刷新概览",
    "snapshot_root": "快照目录",
    "snapshot_count": "快照数量",
    "coverage_review_path": "coverage review",
    "behavior_digest": "adapter behavior digest",
    "no_snapshots": "尚未导出任何项目快照；可先运行 export-project-snapshot。",
    "snapshot_unsupported": "当前引擎尚未开放项目快照和版本对比。",
    "reuse_unsupported": "当前引擎尚未开放跨版本旧译复用。",
    "snapshot_columns": (
        "版本",
        "生成时间",
        "engine / adapter",
        "覆盖状态",
        "独立核对",
        "snapshot digest",
        "路径",
    ),
    "diff_base": "旧版本 base",
    "diff_target": "新版本 target",
    "diff_choose": "选择快照目录…",
    "diff_run": "开始对比",
    "diff_running": "正在读取两个快照并生成只读对账报告…",
    "diff_empty": "请先选择 base 与 target 快照。",
    "diff_summary": "对账摘要",
    "diff_items": "逐项匹配证据（最多显示 500 条）",
    "diff_columns": (
        "结果",
        "匹配依据",
        "置信度",
        "base 定位",
        "target 定位",
        "候选 / 证据",
    ),
    "reuse_path": "复用候选包",
    "reuse_choose": "选择目录…",
    "reuse_load": "加载复用候选",
    "reuse_running": "正在读取复用候选包…",
    "reuse_summary": "候选摘要",
    "reuse_scope_note": "本页只支持复用候选 accept / reject；override_translation、split_lineage、merge_lineage 请使用 CLI。本决定与 #427 普通条目审校及 quality acknowledgement 独立。",
    "reuse_display_limited": "候选按每页最多 {count} 条分页；决定与导出由核心服务读取完整候选包。",
    "reuse_previous_page": "上一页",
    "reuse_next_page": "下一页",
    "reuse_page_summary": "当前显示第 {start}–{end} 条，共 {total} 条。",
    "reuse_page_label": "第 {start}–{end} 条 / 共 {total} 条",
    "reuse_columns": (
        "候选",
        "类别",
        "状态",
        "置信度",
        "译文来源",
        "目标 occurrence",
        "证据",
    ),
    "reuse_detail": "选中候选的完整译文、证据、决定与审计记录",
    "reuse_manifest": "目标 Batch manifest",
    "reuse_manifest_placeholder": "请选择目标翻译模式 manifest.json",
    "reuse_manifest_choose": "选择 manifest…",
    "reuse_manifest_filter": "Batch manifest (manifest.json);;JSON 文件 (*.json)",
    "reuse_reviewer": "人类审阅者",
    "reuse_reviewer_placeholder": "请填写真实审阅者姓名",
    "reuse_reviewer_required": "请填写真实的人类审阅者姓名；不会代填 Agent 或虚构身份。",
    "reuse_note": "备注（可选）",
    "reuse_note_placeholder": "记录审校理由或上下文",
    "reuse_ambiguous_target": "歧义目标 occurrence",
    "reuse_target_placeholder": "请显式选择一个合法目标 occurrence…",
    "reuse_select_candidate": "请先选择一条候选。",
    "reuse_ambiguous_target_required": "接受歧义候选前必须显式选择一个合法目标 occurrence。",
    "reuse_accept": "接受此候选",
    "reuse_reject": "拒绝此候选",
    "reuse_cancel_decision": "取消本次填写",
    "reuse_export": "导出到 Batch 结果",
    "reuse_decision_running": "正在通过共用复用导入服务生成新候选包…",
    "reuse_decision_saved": "已生成新候选包（状态：{status}）：\n{output}\n原输入包保留不变。",
    "reuse_decision_cancelled": "已清除未提交的审阅者、备注、目标选择和候选选择；没有提交决定。",
    "reuse_candidate_changed": "已切换候选；上一条尚未提交的审阅者、备注和目标选择已清空。",
    "reuse_wait_to_close": "已提交的后台操作仍在运行；请等状态更新后再关闭窗口。取消填写只适用于尚未提交的审校。",
    "reuse_export_running": "正在通过 export-reuse-results 核心合同导出…",
    "reuse_export_saved": "已导出 {reused} 条复用结果：\n结果：{result}\nManifest：{manifest}",
    "reuse_check_required": "下一步请对该 manifest 运行 check；只有 writeback_gate=allow 后才能按既有流程 apply。此 GUI 导出没有修改游戏文件。",
    "reuse_failed": "操作失败；候选 freshness、目标竞争、reference-only 和覆盖错误遵循 CLI 核心服务。",
    "reuse_package_changed": "候选包路径已更改；旧候选和未提交编辑已清除，请重新加载。",
    "reuse_manifest_changed": "目标 manifest 已更改；未提交审阅编辑已清除。",
    "reuse_stale_result_ignored": "项目、候选包或目标 manifest 已切换；已忽略迟到的旧上下文结果，请重新加载或重试。",
    "reuse_open_review": "打开审核表",
    "reuse_review_missing": "未找到 reuse_review.md。",
    "close": "关闭",
    "loading": "正在读取…",
    "error_title": "引擎 / 复用操作失败",
    "disposition_labels": {
        "matched": "已匹配",
        "ambiguous": "base 歧义",
        "ambiguous_target": "target 歧义",
        "deleted": "已删除",
        "added": "新增",
    },
    "match_kind_labels": {
        "confirmed_lineage": "已确认 lineage",
        "locator_exact": "locator 完全一致",
        "content_exact": "内容指纹一致",
        "moved_exact": "移动但原文一致",
        "context_high_confidence": "上下文高置信",
        "source_modified": "原文小改",
        "ambiguous": "歧义，无唯一候选",
    },
    "reuse_class_labels": {
        "exact_reuse": "精确复用",
        "moved_reuse": "移动复用",
        "context_match": "上下文匹配",
        "source_modified_reference": "原文已改（仅参考）",
        "ambiguous": "歧义，需人工指定目标",
    },
    "reuse_status_labels": {
        "pending": "待决策",
        "accepted": "已接受",
        "rejected": "已拒绝",
    },
    "snapshot_status_labels": {
        "ready": "ready",
        "attention": "attention",
        "block": "block",
        "stale": "stale",
    },
    "evidence_labels": {
        "source_equal": "原文相同",
        "speaker_equal": "speaker 相同",
        "context_before_equal": "前文相同",
        "context_after_equal": "后文相同",
        "file_moved": "文件移动",
        "line_changed": "行号变化",
        "source_similarity": "原文相似度",
        "score": "匹配分",
        "reference_only": "仅参考",
        "has_translation_record": "有译文记录",
    },
}


def engine_snapshot_label(mapping_name: str, value: str) -> str:
    """Return a user-facing label from one ENGINE_SNAPSHOT_COPY table."""
    table = ENGINE_SNAPSHOT_COPY.get(mapping_name)
    if not isinstance(table, dict):
        return str(value or "")
    return str(table.get(str(value or ""), str(value or "")))


# Coverage / independent review copy shared by the doctor summary and the
# coverage review import action (#424 P6). Reason codes mirror
# engine_adapters.coverage; keep this table in lockstep with the CLI contract.
COVERAGE_REVIEW_COPY = {
    "export_wiki_literals_tip": "SugarCube 覆盖材料包含按显示文本分组的 Wiki 标签待审位置。",
    "wiki_literals_exported": "Wiki 标签待审材料已导出至 {path}",
    "rescan": "重新扫描文本覆盖",
    "rescan_tip": "重新运行环境检查，刷新 coverage 分类、未解决候选与核对门禁状态。",
    "import_review": "导入核对结果",
    "import_review_tip": (
        "选择已完成的 coverage_review.json；按与 CLI `coverage-review-import` "
        "相同的 schema / freshness / policy 合同校验后写入 game_root。"
    ),
    "import_dialog_title": "选择已完成的覆盖核对 JSON",
    "import_confirm_title": "导入覆盖核对结果",
    "import_confirm_body": (
        "将校验该 JSON 是否与当前 source / coverage digest 一致，并安装为：\n"
        "{target}\n\n"
        "pending、stale 或未满足 policy 的核对会被拒绝；不会修改 .rpy 脚本。"
    ),
    "import_running": "正在导入覆盖核对结果…",
    "import_failed_title": "导入覆盖核对结果失败",
    "import_done_title": "覆盖核对结果已导入",
    "import_done_body": (
        "已安装到：{path}\n"
        "核对状态：{review_status}；策略：{review_policy}；"
        "未解决 findings：{unresolved_findings}"
    ),
    "project_changed": "导入期间项目已切换或关闭；结果未刷新，请对当前项目重新运行环境检查。",
    "status_labels": {
        "ready": "已识别，可继续",
        "attention": "已识别，但有注意项",
        "block": "存在阻断项",
        "stale": "已过期",
        "unknown": "未知",
    },
    "completion_labels": {
        "confirmed": "覆盖已确认",
        "unconfirmed": "覆盖未确认",
    },
    "gate_status_labels": {
        "confirmed": "核对门禁已确认",
        "coverage_unconfirmed": "文本覆盖未确认",
        "review_missing": "缺少独立核对",
        "review_invalid": "核对记录无效",
        "review_stale": "核对记录已过期",
        "review_pending": "核对尚未完成",
        "review_unresolved_findings": "仍有未解决 finding",
        "review_policy_unsatisfied": "核对策略未满足",
    },
    "review_status_labels": {
        "missing": "缺失",
        "pending": "待核对",
        "agent_reviewed": "Agent 已核对",
        "human_reviewed": "人工已核对",
        "changes_requested": "要求修改",
        "stale": "已过期",
        "invalid": "无效",
        "unknown": "未知",
    },
    "review_policy_labels": {
        "agent_or_human": "Agent 或人工",
        "human_required": "必须人工",
    },
    "reason_labels": {
        "coverage.status.unknown": "coverage 状态未知",
        "coverage.status.block": "coverage 存在阻断项",
        "coverage.status.stale": "coverage 已过期",
        "coverage.unknown_candidates": "存在未识别候选",
        "coverage.parse_error_candidates": "存在解析失败候选",
        "coverage.invariant_errors": "coverage invariant 失败",
        "coverage.source_changed_during_scan": "扫描期间源码发生变化",
        "coverage.review_missing": "缺少独立核对",
        "coverage.review_invalid": "核对记录无效",
        "coverage.review_stale": "核对记录已过期",
        "coverage.review_pending": "核对尚未完成",
        "coverage.review_unresolved_findings": "仍有未解决 finding",
        "coverage.review_policy_unsatisfied": "核对策略未满足",
    },
    "classification_labels": {
        "translatable": "可译",
        "already_translated": "已译",
        "explicitly_excluded": "显式排除",
        "unknown": "未知",
        "parse_error": "解析失败",
        "unsupported": "不支持",
    },
}


def coverage_status_label(status: str) -> str:
    """Return a user-facing live coverage status label."""
    return COVERAGE_REVIEW_COPY["status_labels"].get(str(status or ""), "未知")


def coverage_gate_status_label(status: str) -> str:
    """Return a user-facing coverage + review gate status label."""
    return COVERAGE_REVIEW_COPY["gate_status_labels"].get(str(status or ""), "未知")


def coverage_review_status_label(status: str) -> str:
    """Return a user-facing independent-review status label."""
    return COVERAGE_REVIEW_COPY["review_status_labels"].get(str(status or ""), "未知")


def coverage_review_policy_label(policy: str) -> str:
    """Return a user-facing review policy label."""
    return COVERAGE_REVIEW_COPY["review_policy_labels"].get(
        str(policy or ""),
        str(policy or "未指定"),
    )


SETTINGS_WORKSPACE_IMMEDIATE_SAVE = (
    "项目列表操作即时保存，不受设置保存按钮影响。"
)

SETTINGS_MODEL_ENTRY_COPY = {
    "category_navigation": "设置分类",
    "category_tooltip": "横向滚动查看全部设置分类；切换分类会保留未保存的编辑。",
    "profiles": "打开统一模型编辑器",
    "models": "旧 Gemini 模型设置",
    "litellm": "旧 LiteLLM 设置",
    "legacy_models_hint": (
        "此处只配置旧 Gemini 同步/批量模型。自定义模型 ID 可在「高级 → 模型目录」添加；"
        "新模型配置请使用「模型与供应商」统一编辑器。"
    ),
    "litellm_hint": (
        "此页维护旧 LiteLLM 后端配置与工具。新任务使用 model_routing 时，"
        "请在「模型与供应商」统一编辑器调整供应商、默认主模型和执行方式。"
    ),
}
SETTINGS_WORKSPACE_UNSAVED_CHANGES = (
    "其他设置有未保存的更改；可保存、重新加载放弃，或切换项目时再处理。"
)

# Shared copy for the custom OpenAI-compatible LiteLLM provider management UI.
# Keep GUI wording in one place per the repo convention (AGENTS.md).
CUSTOM_LITELLM_PROVIDER_COPY = {
    "dialog_intro": (
        "自定义 OpenAI 兼容 Provider（如 OpenCode Go、各类中转站、本地 vLLM）。"
        "请求会改写为 openai/<模型> 并逐请求透传 API Base；"
        "模型显示名保持 <id>/<模型>。id 同时用作密钥存储用户名。"
    ),
    "id_tooltip": (
        "创建后不可修改；只能包含小写字母、数字、- 和 _，"
        "且不能与 LiteLLM 已知 provider 前缀冲突。"
    ),
    "env_tooltip": (
        "仅当系统凭据管理器中未保存该 Provider 的密钥时，"
        "后端才会读取此环境变量并显式传给请求。"
    ),
    "requires_key_tooltip": (
        "关闭后适用于无需鉴权的本地 vLLM / LocalAI 网关："
        "模型列表与请求都不会要求或携带密钥。"
    ),
    "table_empty": "尚未注册自定义 Provider。",
    "table_count": "已注册 {count} 个自定义 Provider。",
    "missing_key_title": "请先保存 API Key",
    "missing_key_body": (
        "{label} 的模型列表需要 API Key。\n\n"
        "请先在下方「Provider 凭据」中粘贴并保存密钥，再加载模型列表。"
    ),
    "missing_key_env_hint": "\n也可设置环境变量 {env} 作为回退。",
    "worker_missing_key": "请先保存 {label} API Key，再刷新官方模型列表",
    "missing_connection_key": (
        "自定义 Provider「{label}」还没有可用的密钥。\n\n"
        "请先在下方「Provider 凭据」中保存 API Key"
    ),
    "missing_connection_env_hint": "，或设置环境变量 {env}。",
    "missing_connection_env_suffix": "。",
    "delete_title": "删除自定义 Provider",
    "delete_confirm": (
        "确定删除自定义 Provider「{label}」（{id}）？\n\n"
        "删除只移除注册信息，不会删除系统凭据管理器中的密钥或用户目录缓存；"
        "如需清理密钥请到「管理密钥…」中删除。"
    ),
    "delete_current_note": (
        "\n\n该 Provider 当前正在使用：删除后当前模型选择会被清除，"
        "请重新选择 Provider 与模型。"
    ),
    "load_error_status": "已忽略无效的 custom_litellm_providers 配置：{error}",
    "load_error_title": "自定义 Provider 配置无效",
    "load_error_save_blocked": (
        "translator_config.json 中的 sync.custom_litellm_providers 存在无效条目，"
        "当前仅加载了部分内容。\n\n"
        "直接保存会用当前内存列表覆盖磁盘配置，可能丢失原本有效的条目；"
        "已阻止保存。请先手工修正配置文件，或删除无效条目后重试。\n\n"
        "错误详情：{error}"
    ),
    "keyless_status": (
        "该自定义 Provider 无需 API Key（requires_key=false），"
        "可直接加载模型列表与测试连接。"
    ),
}


LITELLM_CONNECTION_TEST_COPY = {
    "progress": "正在发起最小 JSON 连接测试请求…",
    "success": "连接成功。已通过最小 JSON 响应校验。",
    "errors": {
        "authentication": "身份验证失败，请检查供应商密钥。",
        "rate_limit": "供应商限流或配额不足，请稍后重试。",
        "service_unavailable": "供应商服务暂时不可用，请稍后重试。",
        "timeout": "连接测试已达到单请求超时上限。",
        "missing_dependency": "LiteLLM 尚未正确安装。",
        "invalid_response": (
            "模型未返回预期的 JSON 结果；请检查模型兼容性或 reasoning 输出预算。"
        ),
        "unsupported_capability": "当前 Provider 不支持连接测试所需的 JSON 能力。",
        "provider_error": "请求失败，请检查模型、API Base 和网络。",
    },
    "routing_errors": {
        "MODEL_PROFILE_INVALID": (
            "连接失败 [{code}]: 模型或 Provider 配置无效。{message}"
        ),
        "MODEL_ROUTE_CAPABILITY_MISSING": (
            "连接失败 [{code}]: 当前执行方式不支持该模型。{message}"
        ),
        "MODEL_PROFILE_CREDENTIAL_REF_MISSING": (
            "连接失败 [{code}]: 缺少可用凭据引用。{message}"
        ),
        "default": "连接失败 [{code}]: {message}",
    },
    "stale_result": "连接参数已修改，本次测试结果已忽略；请用当前设置重新测试。",
}


# Shared copy for the user-level LiteLLM catalog cache fallback (#360/#361).
# Keep GUI wording in one place per the repo convention (AGENTS.md).
LITELLM_CACHE_COPY = {
    "fallback_reason": (
        "默认 LiteLLM 用户目录缓存不可写，已回退到临时目录：{directory}"
    ),
    "save_status": "LiteLLM 选择已保存到临时目录；重启后可能不会保留。",
    "save_failed_status": "LiteLLM 选择已更新，但用户目录缓存写入失败。",
    "save_failed_log": "保存 LiteLLM 用户目录缓存失败：{error}",
}


GAMES_REGISTRY_SOURCE_URL_COPY = {
    "field_label": "发布地址",
    "placeholder": "https://…（可留空）",
    "tooltip": "游戏发布来源，仅接受 http:// 或 https://；不会自动访问网络。",
    "open_action": "打开发布页",
    "invalid_title": "发布地址无效",
    "open_failed_title": "无法打开发布页",
    "open_failed_body": (
        "系统浏览器未能打开该地址；请检查默认浏览器设置，"
        "或复制发布地址后手动打开。"
    ),
    "save_tooltip": "保存当前选中项目的名称、发布地址、游玩/翻译状态及备注。",
}

BOOTSTRAP_PROGRESS_COPY = {
    "batch_history_command": "预建或继续预建 Ren’Py 记忆库",
    "batch_history_resume_hint": "已保存可恢复的向量。再次预建可复用仍匹配的向量。",
    "batch_history_pending": "记忆库预建待继续",
    "batch_history_unknown": "有一批已派发但未保存响应。确认可能重复计费后才会重试该批。",
    "batch_history_retry_command": "确认重试结果未知的 Ren’Py 记忆库批次",
    "batch_history_retry_title": "确认重试记忆库批次",
    "batch_history_retry_message": "供应商可能已经处理该批次。仅重试这一批也可能重复计费。是否继续？",
    "source_command": "MV 预建原文索引（分批保存、续建与失败诊断）",
    "history_command": "MV 预建已审阅历史（分批保存、续建与失败诊断）",
    "mv_history_retry_command": "确认重试结果未知的 MV 已审阅历史批次",
    "mv_source_index_retry_command": "确认重试结果未知的 MV 原文索引批次",
    "source_index_retry_title": "确认重试原文索引批次",
    "source_index_pending": "原文索引预建待继续",
    "source_index_retry_command": "确认重试结果未知的 Ren’Py 原文索引批次",
    "source_index_material_changed": "预建期间原文或范围发生变化。请核对输入后重新预建。",
    "saved_receipt": "已保存的回执：{name}",
    "scanning": "正在扫描原文…",
    "mv_embedding": "正在处理向量：{done}/{total}",
    "mv_history_embedding": "正在处理历史向量：{done}/{total}",
    "vector_progress": "本轮向量生成：{done}/{total}",
    "mv_vector_progress": "本轮向量处理：{done}/{total}",
    "mv_validating": "正在校验原文与索引输入…",
    "mv_persisting": "正在保存索引…",
    "mv_total": "原文片段：{total}（完整校验后用于翻译）",
    "mv_history_total": "历史语料：{total}（完整校验后用于翻译）",
    "mv_checkpointed": "已保存向量进度：{saved} 片段（可续建）",
    "mv_resumed": "本次恢复向量：{resumed} 片段",
    "empty_done": "已完成（0 片段）",
}


BOOTSTRAP_FIELD_LABELS = {
    'failure_stage': '失败阶段',
    'exception_type': '异常类型',
    'exception_chain': '异常原因链',
    'error_category': '错误分类',
    'http_status': 'HTTP 状态',
    'provider_status': '服务状态',
    'traceback_location': '调用位置',
    'os_errno': '系统错误号',
    'os_winerror': 'Windows 错误号',
    'attempt_count': '已尝试请求次数',
    'phase_elapsed_seconds': '失败阶段耗时（秒）',
    'elapsed_seconds': '本轮累计耗时（秒）',
    "store_dir": "存储目录",
    "scan_scope": "扫描范围",
    "files_scanned": "扫描文件数",
    "scanned": "扫描条目",
    "embedded": "生成向量数",
    "upserted": "写入记录数",
    "reused_embeddings": "复用向量数",
    "resumed_embeddings": "恢复向量数",
    "checkpointed_embeddings": "已保存向量进度",
    "stale_count": "过期记录数",
    "pruned": "清理记录数",
    "history_records_before": "更新前记录数",
    "history_records_after": "更新后记录数",
    "external_seed_records": "外部种子记录数",
}

DOCTOR_RECOMMENDATION_CODE_TRANSLATIONS: dict[str, str] = {
    doctor_rec.SWITCH_TO_WORK: "建议：将项目路径切换到",
    doctor_rec.BOOTSTRAP_WORK: "建议：点击「准备工作目录」",
    doctor_rec.GENERATE_TEMPLATE: "建议：点击「生成翻译模板」",
    doctor_rec.INSTALL_SDK_GENERATE_TEMPLATE: "建议：配置 Ren'Py SDK 后点击「开始翻译」",
    doctor_rec.ENABLE_PREPARE: "建议：在「设置 · 项目」启用 prepare 后，再点「开始翻译」生成模板",
    doctor_rec.BOOTSTRAP_SOURCE_INDEX: "建议：先到左侧「上下文库」运行「预建原文索引」",
    doctor_rec.BOOTSTRAP_SOURCE_INDEX_INCOMPLETE: "建议：继续在「上下文库」运行「预建原文索引」补全索引",
    doctor_rec.BUILD_PROJECT_ANALYSIS: "建议：到「上下文库」开始项目分析并生成待审查摘要",
    doctor_rec.REFRESH_PROJECT_ANALYSIS: "建议：到「上下文库」重新分析；只会重建受影响的摘要",
    doctor_rec.CONFIGURE_PROJECT_ANALYSIS_MODEL: "建议：在「设置 · 上下文」配置项目分析模型",
    doctor_rec.CONFIGURE_PROJECT_ANALYSIS_API: "建议：配置 Gemini API Key 后再生成项目分析摘要",
    doctor_rec.BOOTSTRAP_RAG: "建议：先到左侧「上下文库」运行「预建记忆库」，再开始批量翻译",
    doctor_rec.REBUILD_RAG_STORE: "建议：到「上下文库」重新预建记忆库（当前向量后端不兼容）",
    doctor_rec.REBUILD_SOURCE_INDEX_STORE: "建议：到「上下文库」重新预建原文索引（当前向量后端不兼容）",
    doctor_rec.BOOTSTRAP_RAG_OR_WARM_ON_BUILD: (
        "可选准备：记忆库为空；可先到「上下文库」预建记忆库，也可直接「开始翻译」并自动暖库"
    ),
    doctor_rec.ENABLE_RAG_FOR_CONSISTENCY: (
        "可选优化：补译量较大且记忆库未启用；可在「设置 · 上下文」启用并保存，"
        "再到「上下文库」预建记忆库以提高一致性"
    ),
    doctor_rec.SUBSTANTIALLY_COMPLETE: (
        "建议：项目已基本译完；剩余待译行很少（可能含专名/标点），可忽略或按需补译，不必预建记忆库"
    ),
    doctor_rec.ENABLE_SOURCE_INDEX_FOR_NEW_PROJECT: (
        "可选优化：全新初译项目可在「设置 · 上下文」启用原文索引并保存，"
        "再到「上下文库」预建，以获得更多剧情上下文"
    ),
    doctor_rec.START_INCREMENTAL_BATCH: (
        "建议：补译环境已就绪；在左侧「批量翻译」点击「开始翻译」打包并提交"
    ),
    doctor_rec.NO_PENDING_LINES: (
        "建议：当前没有待译条目。空目标只有在带有注释原文或 old 原文时才会进入待译；"
        "如需创建新批次，请先刷新带原文的翻译模板"
    ),
    doctor_rec.START_PENDING_BATCH: (
        "建议：在左侧「批量翻译」点击「开始翻译」打包并提交云端任务"
    ),
}

DOCTOR_RECOMMENDATION_UNKNOWN_FACT = "建议：收到未识别的诊断建议，请查看诊断日志了解详情。"
DOCTOR_RECOMMENDATION_UNKNOWN_SUMMARY = "收到未识别的诊断建议，请查看诊断日志。"

# Shared status copy for no-pending (legacy rec path and workflow_state path).
_NO_PENDING_STATUS_MESSAGE = (
    "当前没有待译条目。空目标只有在带有注释原文或 old 原文时才会进入待译；"
    "如需创建新批次，请先刷新带原文的翻译模板。"
)

DOCTOR_RECOMMENDATION_PRIMARY_MESSAGES: dict[str, str] = {
    doctor_rec.START_PENDING_SYNC: MV_PROJECT_COPY['scope_ready'],
    doctor_rec.MV_SCOPE_NO_PENDING: MV_PROJECT_COPY['scope_empty'],
    doctor_rec.SUBSTANTIALLY_COMPLETE: "项目已基本译完；剩余待译行很少，可忽略或按需补译。",
    doctor_rec.ENABLE_RAG_FOR_CONSISTENCY: (
        "可选优化：补译量较大，可在「设置 · 上下文」启用记忆库，再到「上下文库」预建。"
    ),
    doctor_rec.BOOTSTRAP_RAG: "记忆库尚未建立，请先到左侧「上下文库」预建记忆库再开始翻译。",
    doctor_rec.REBUILD_RAG_STORE: "记忆库向量后端不兼容，请到「上下文库」重新预建记忆库。",
    doctor_rec.REBUILD_SOURCE_INDEX_STORE: "原文索引向量后端不兼容，请到「上下文库」重新预建原文索引。",
    doctor_rec.BOOTSTRAP_RAG_OR_WARM_ON_BUILD: (
        "可选准备：记忆库尚未建立；可直接开始翻译自动暖库，也可先到「上下文库」手动预建。"
    ),
    doctor_rec.BOOTSTRAP_SOURCE_INDEX: "原文索引尚未就绪，请先到左侧「上下文库」预建原文索引。",
    doctor_rec.BOOTSTRAP_SOURCE_INDEX_INCOMPLETE: "原文索引尚未就绪，请先到左侧「上下文库」继续预建。",
    doctor_rec.BUILD_PROJECT_ANALYSIS: "项目分析已启用但尚未生成；可到「上下文库」开始分析。",
    doctor_rec.REFRESH_PROJECT_ANALYSIS: "项目分析已过期；请到「上下文库」增量更新。",
    doctor_rec.CONFIGURE_PROJECT_ANALYSIS_MODEL: "项目分析缺少生成模型；请先在设置中配置。",
    doctor_rec.CONFIGURE_PROJECT_ANALYSIS_API: "项目分析生成缺少 API Key；请先完成配置。",
    doctor_rec.BOOTSTRAP_WORK: "请先准备工作目录，再开始翻译流程。",
    doctor_rec.ENABLE_SOURCE_INDEX_FOR_NEW_PROJECT: (
        "可选优化：全新项目可在「设置 · 上下文」启用原文索引，再到「上下文库」预建。"
    ),
    doctor_rec.START_INCREMENTAL_BATCH: "补译环境已就绪，可以开始批量翻译。",
    doctor_rec.NO_PENDING_LINES: _NO_PENDING_STATUS_MESSAGE,
    doctor_rec.COVERAGE_UNCONFIRMED: (
        "当前没有待译条目，但文本覆盖未确认（存在未识别或解析失败的结构），不能视为翻译完成；"
        "请先查看环境检查中的 coverage 分类与排除理由，修复后再重试。"
    ),
    doctor_rec.START_PENDING_BATCH: "翻译环境已就绪，可以开始批量翻译。",
    doctor_rec.UNKNOWN: DOCTOR_RECOMMENDATION_UNKNOWN_SUMMARY,
}

# Keep workflow-state copy in lockstep with primary recommendation messages.
_SHARED_WORKFLOW_STATE_CODES = (
    doctor_rec.START_PENDING_SYNC,
    doctor_rec.MV_SCOPE_NO_PENDING,
    doctor_rec.SUBSTANTIALLY_COMPLETE,
    doctor_rec.START_INCREMENTAL_BATCH,
    doctor_rec.NO_PENDING_LINES,
    doctor_rec.COVERAGE_UNCONFIRMED,
    doctor_rec.START_PENDING_BATCH,
)
DOCTOR_WORKFLOW_STATE_MESSAGES: dict[str, str] = {
    code: DOCTOR_RECOMMENDATION_PRIMARY_MESSAGES[code]
    for code in _SHARED_WORKFLOW_STATE_CODES
}

# Legacy recommendation codes that mean "ready / no action required" (do not elevate status).
READY_DOCTOR_RECOMMENDATION_CODES = frozenset(
    {
        doctor_rec.START_INCREMENTAL_BATCH,
        doctor_rec.START_PENDING_BATCH,
        doctor_rec.SUBSTANTIALLY_COMPLETE,
        doctor_rec.NO_PENDING_LINES,
    }
)

OPTIONAL_DOCTOR_RECOMMENDATION_CODES = doctor_rec.OPTIONAL_RECOMMENDATION_CODES

DOCTOR_WARNING_TRANSLATIONS: tuple[tuple[str, str], ...] = (
    (
        "old/new line counts differ; string translation blocks may be malformed.",
        "界面字符串块的原文/译文行数不一致，格式可能异常。",
    ),
    (
        "Dialogue translation blocks do not include source comments; revision/RAG source pairing may be limited.",
        "部分对话块缺少原文注释，订正与记忆库配对可能受限。",
    ),
    (
        "No TL files and no Ren'Py SDK/game launcher found; template generation is required.",
        "没有翻译文件，也未找到 Ren'Py SDK；需要先生成翻译模板。",
    ),
    (
        "Ren'Py SDK/game launcher not found; existing TL files can still be processed.",
        "未找到 Ren'Py SDK，但仍可处理已有翻译文件。",
    ),
    (
        "No TL files and custom template command is unavailable; template generation is required.",
        "没有翻译文件，且自定义模板命令不可用；需要先生成翻译模板。",
    ),
    (
        "Custom template command is unavailable; existing TL files can still be processed.",
        "自定义模板命令不可用，但仍可处理已有翻译文件。",
    ),
)


BATCH_CHECK_WORKFLOW_COPY = {
    "local_status_command": "查看批量任务的本地状态与下一步",
    "retry_parent_mismatch": (
        "补译包与当前父任务不匹配",
        "请在当前父任务中重新选择补译包，再继续。",
    ),
    "missing_resume_action": (
        "无法确认批量任务的下一步",
        "CLI 没有返回批量任务的下一步。请查看诊断与运行日志。",
    ),
    "missing_retry_action": (
        "补译尚未获准合并",
        "检查结果未确认可以合并补译包。请查看诊断与运行日志后重新检查补译包。",
    ),
    "missing_writeback_decision": (
        "检查结果缺少写回结论",
        "请查看诊断与运行日志，再重新检查结果。",
    ),
    "stale_writeback_gate": (
        "需要重新检查结果",
        "当前状态未确认最近一次检查仍允许写回。请点击「重新检查」后再写回。",
    ),
    "blocked_label": "未通过写回检查",
    "check_retry_command": "检查补译结果",
}


def safety_level_label(level: str) -> str:
    text = str(level or "").strip().lower()
    return SAFETY_LEVEL_LABELS.get(text, level or "未知")


def check_status_label(status: str) -> str:
    text = str(status or "").strip().lower()
    return CHECK_STATUS_LABELS.get(text, status or "未知")


def quality_gate_label(decision: str) -> str:
    text = str(decision or "").strip().lower()
    return QUALITY_GATE_LABELS.get(text, decision or "未知")


def doctor_mode_label(mode: str) -> str:
    text = str(mode or "").strip()
    return DOCTOR_MODE_LABELS.get(text, text or "未知")


def job_state_label(state: str) -> str:
    text = str(state or "").strip()
    return JOB_STATE_LABELS.get(text, text or "未知")


def manifest_mode_label(mode: str) -> str:
    text = str(mode or "").strip()
    return MANIFEST_MODE_LABELS.get(text, text or "未知")


def format_manifest_path_fact(path: str) -> str:
    return f"任务记录：{path}"


def format_package_dir_fact(path: str) -> str:
    return f"翻译包：{path}"


def format_job_fact(job_name: str) -> str:
    return f"云端任务：{job_name}"


def format_job_state_fact(state: str) -> str:
    return f"任务状态：{job_state_label(state)}"


def format_final_review_failure_reasons(counts: Any) -> str:
    """Render stable final-review failure counts as Chinese status copy."""
    if not isinstance(counts, dict):
        return ""
    parts: list[str] = []
    for code, count in sorted(counts.items()):
        try:
            value = int(count)
        except (TypeError, ValueError):
            continue
        if value <= 0:
            continue
        key = str(code or "").strip() or "review_unit_failed"
        label = FINAL_REVIEW_FAILURE_REASON_LABELS.get(key, key)
        parts.append(f"{label}×{value}")
    return "、".join(parts)


def format_safety_fact(level: str, *, prefix: str = "检查结果") -> str:
    return f"{prefix}：{safety_level_label(level)}"


def format_quality_gate_fact(gate: Any, *, prefix: str = "质量检查") -> str:
    if not isinstance(gate, dict):
        return f"{prefix}：未知"
    warning_count = int(gate.get("warning_count") or 0)
    blocker_count = int(gate.get("blocker_count") or 0)
    acknowledged_count = int(gate.get("acknowledged_count") or 0)
    decision = quality_gate_label(str(gate.get("decision") or ""))
    if warning_count > 0:
        unacknowledged_count = max(0, warning_count - acknowledged_count)
        return (
            f"{prefix}：{decision}（报警 {warning_count}，"
            f"未确认 {unacknowledged_count}，阻断 {blocker_count}）"
        )
    return f"{prefix}：{decision}（报警 0，阻断 {blocker_count}）"


def _format_usage_cost_values(metric: Any) -> str:
    if not isinstance(metric, dict):
        return ""
    values = metric.get("values")
    if not isinstance(values, dict) or not values:
        return ""
    return "、".join(
        f"{float(value):.6f} {currency}"
        for currency, value in sorted(values.items())
    )


def format_usage_ledger_facts(report: Any) -> list[str]:
    """Render the shared usage report for the diagnostics facts list."""
    if not isinstance(report, dict):
        return []
    totals = report.get("totals")
    if not isinstance(totals, dict):
        return []
    records = int(totals.get("records") or 0)
    if records <= 0:
        return [USAGE_LEDGER_COPY["empty"]]

    calls = int(totals.get("calls") or 0)
    total_tokens = totals.get("total_tokens")
    unknown_tokens = int(totals.get("total_tokens_unknown_records") or 0)
    if total_tokens is None:
        token_text = "token 数未知"
    else:
        token_text = f"{int(total_tokens):,} token"
        if unknown_tokens:
            token_text += f"；另有 {unknown_tokens} 条记录未知"
    facts = [
        f"{USAGE_LEDGER_COPY['total']}：累计 {calls} 次调用；{token_text}",
    ]

    def token_metric(field: str) -> str:
        value = totals.get(field)
        unknown = int(totals.get(f"{field}_unknown_records") or 0)
        text = "unknown" if value is None else f"{int(value):,}"
        if unknown:
            text += f"（{unknown} 条未知）"
        return text

    facts.append(
        "输出 Token："
        f"completion {token_metric('completion_tokens')} / "
        f"reasoning {token_metric('reasoning_tokens')} / "
        f"正文 {token_metric('text_output_tokens')}"
    )
    reasoning_share = totals.get("reasoning_share")
    if reasoning_share is not None:
        facts.append(f"Reasoning 占已知输出：{float(reasoning_share):.1%}")
    diagnostics = totals.get("output_diagnostics")
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    reasoning_warnings = int(
        diagnostics.get("reasoning_budget_pressure_records") or 0
    )
    truncated = int(diagnostics.get("truncated_records") or 0)
    if reasoning_warnings:
        facts.append(f"Reasoning 预算告警：{reasoning_warnings} 条响应")
    if truncated:
        facts.append(f"输出截断：{truncated} 条响应")

    recent = report.get("recent_run")
    if isinstance(recent, dict):
        recent_totals = recent.get("totals")
        recent_totals = recent_totals if isinstance(recent_totals, dict) else {}
        recent_tokens = recent_totals.get("total_tokens")
        recent_token_text = (
            "token 数未知" if recent_tokens is None else f"{int(recent_tokens):,} token"
        )
        dimensions = " / ".join(
            ", ".join(str(value) for value in recent.get(key) or [])
            for key in ("task_modes", "stages", "providers", "models")
        )
        facts.append(
            f"{USAGE_LEDGER_COPY['recent']}：{dimensions or '未知'}；{recent_token_text}"
        )

    estimated = _format_usage_cost_values(totals.get("estimated_cost"))
    if estimated:
        facts.append(f"{USAGE_LEDGER_COPY['estimated_cost']}：{estimated}")
    actual = _format_usage_cost_values(totals.get("actual_cost"))
    if actual:
        facts.append(f"{USAGE_LEDGER_COPY['actual_cost']}：{actual}")
    return facts


def format_notice_fact(text: str) -> str:
    """Render advisory lines in the same `标签：值` style as other facts."""
    normalized = text.strip()
    if normalized.startswith("注意："):
        return normalized
    return f"注意：{normalized}"


def format_doctor_warning_fact(warning: str) -> str:
    """Render doctor warnings in the same `标签：值` style as other facts."""
    return format_notice_fact(translate_doctor_warning(warning))


INFORMATIONAL_DOCTOR_FINDING_MARKERS: tuple[str, ...] = (
    "记忆库含有旧版键格式",
    "检测到旧版任务记录",
    "目录语言只表示 Ren'Py 的 TL 目录名",
)


def findings_require_attention(findings: list[str]) -> bool:
    """Return True only when warnings should elevate the doctor status to warning."""
    for finding in findings:
        text = finding.strip()
        if not text:
            continue
        if any(marker in text for marker in INFORMATIONAL_DOCTOR_FINDING_MARKERS):
            continue
        return True
    return False


def recommendation_requires_attention(recommendation_codes: list[str]) -> bool:
    """Return True when the primary recommendation is a prep step, not ready-to-translate."""
    if not recommendation_codes:
        return False
    code = recommendation_codes[0]
    return (
        code not in READY_DOCTOR_RECOMMENDATION_CODES
        and code not in OPTIONAL_DOCTOR_RECOMMENDATION_CODES
    )


def workflow_state_message(workflow_state: str) -> str:
    return DOCTOR_WORKFLOW_STATE_MESSAGES.get(str(workflow_state or "").strip(), "")


def primary_recommendation_message(recommendation_codes: list[str]) -> str:
    """Map the first recommendation code to a short summary message."""
    if not recommendation_codes:
        return ""
    return DOCTOR_RECOMMENDATION_PRIMARY_MESSAGES.get(recommendation_codes[0], "")


def format_doctor_recommendation_fact(recommendation: Any) -> str:
    """Render doctor recommendations in the same `标签：值` style as other facts."""
    rec = doctor_rec.normalize_doctor_recommendation(recommendation)
    code = str(rec.get("code") or "")
    params = rec.get("params") if isinstance(rec.get("params"), dict) else {}
    if code == doctor_rec.UNKNOWN:
        return DOCTOR_RECOMMENDATION_UNKNOWN_FACT
    rendered = DOCTOR_RECOMMENDATION_CODE_TRANSLATIONS.get(code)
    if rendered is not None:
        if code == doctor_rec.SWITCH_TO_WORK:
            work_dir = str(params.get("work_dir") or "").strip()
            return f"{rendered}{work_dir}" if work_dir else rendered
        return rendered
    detail = doctor_rec.doctor_recommendation_detail(rec)
    if detail:
        return DOCTOR_RECOMMENDATION_UNKNOWN_FACT
    return DOCTOR_RECOMMENDATION_UNKNOWN_FACT


def translate_doctor_warning(warning: str) -> str:
    text = warning.strip()
    for source, translated in DOCTOR_WARNING_TRANSLATIONS:
        if text == source:
            return translated
    if text.startswith("Found ") and "legacy manifest" in text:
        return "检测到旧版任务记录，将使用兼容模式继续处理。"
    if text.startswith("Catalog language only names the Ren'Py TL directory"):
        return (
            "目录语言只表示 Ren'Py 的 TL 目录名，模型生成目标仍是简体中文。"
        )
    if text.startswith("ERROR: [generation_target.unsupported]"):
        return (
            "当前版本只支持生成简体中文。generation.target_language 不能设为其他语言。"
            "tl_subdir / prepare.language 只选择目录，不会改模型目标。"
        )
    if text.startswith("Custom template command cannot be rendered:"):
        return "自定义模板命令无法解析，请检查配置。"
    if text.startswith("RAG store contains legacy ID format keys."):
        return "记忆库含有旧版键格式，下次写回时会自动迁移。"
    if text.startswith("Model routing preflight ["):
        rest = text[len("Model routing preflight ["):]
        code, _sep, rest = rest.partition("]")
        rest = rest.strip()
        if rest.startswith("(") and "): " in rest:
            location, _sep, message = rest[1:].partition("): ")
            strategy, _slash, stage = location.partition("/")
            return (
                f"模型路由启动前检查失败 [{code.strip()}]"
                f"（{strategy}/{stage}）：{message}"
            )
        return "模型路由启动前检查失败；请检查 Provider、模型、执行方式和凭据引用。"
    if text.startswith("glossary_file does not match current project;"):
        return (
            "术语表路径仍指向其他位置，与当前 work 不一致。"
            "请用「切换项目」同步到当前项目，或在设置中改为当前 work 下的 glossary.json。"
        )
    if text.startswith("glossary.json not found for current project"):
        return "当前项目缺少 glossary.json，批量翻译将使用默认保留词。"
    if text.startswith("macro_setting_file does not match current project;"):
        return (
            "风格设定路径仍指向其他位置，与当前 work 不一致。"
            "请用「切换项目」同步到当前项目，或在设置中改为当前 work 下的 macro_setting.md。"
        )
    if text.startswith("macro_setting.md not found for current project"):
        return "当前项目缺少 macro_setting.md，批量翻译将缺少项目口吻与风格指引。"
    if text.startswith("Translation conflict for "):
        return (
            "术语表与剧情记忆库对同一词条给出了不同译法，可能导致提示上下文互相冲突；"
            "请人工确认后统一 glossary.json 与 story_graph.json。"
        )
    return text


def format_bootstrap_fact(key: str, value: str) -> str:
    label = BOOTSTRAP_FIELD_LABELS.get(key, key)
    return f"{label}：{value}"
MODEL_CONFIG_MIGRATION_COPY = {
    "idle_hint": "无需加载任务即可查看配置迁移命令；开始任务后，这里还会显示任务记录、翻译包和云端任务。",
    "preview": "模型配置迁移预览（离线副本）",
    "migrate": "迁移配置副本（生产配置下次加载生效）",
    "rollback": "回滚模型配置迁移（校验指纹）",
}


STRUCTURE_PROTECTION_COPY = {
    "protection.missing_token": "结构占位符缺失，需重新翻译",
    "protection.duplicate_token": "结构占位符重复，需重新翻译",
    "protection.extra_token": "出现不属于此条目的结构占位符",
    "protection.modified_token": "结构占位符被修改",
    "protection.mapping_mismatch": "保护映射与当前请求或源文本不匹配",
    "protection.stale_mapping": "保护规则版本不兼容，请新建任务",
    "protection.invalid_structure": "标签嵌套或结构语法不合法",
    "protection.structure_changed": "恢复后的结构符与原文不一致",
    "protection.structure_order": "标签、格式符或控制符顺序被破坏",
    "protection.unsupported_engine": "此引擎未声明结构保护规则",
}


MODEL_ROUTING_RUNTIME_COPY = {
    "settings_hint": "若配置包含 model_routing，新任务使用其中的模型与阶段路由；已有任务优先使用冻结路由，后续设置修改不会改写它们。本页及 LiteLLM 页的旧模型字段仅供回滚兼容。请通过下方入口打开「模型与供应商」统一编辑器。",
    "invalid_title": "模型路由配置无效",
    "invalid_message": "model_routing 校验失败，未保存配置。请修正新配置或按迁移文档回滚；运行时不会退回旧模型。",
}


DOCTOR_RUN_COPY = {
    "command": "环境检查（结构化报告）",
    "select_title": "请先选择项目",
    "select_message": "请先选择游戏的 work 目录。环境检查会读取已保存的项目配置。",
    "starting": "正在通过命令行运行环境检查…",
    "finished": "[环境检查已结束]",
    "completed": "项目检查完成。",
    "cancelled": "环境检查已取消。",
    "timeout": "环境检查超过 5 分钟，已停止。请查看运行日志后重试。",
    "invalid_result": "环境检查没有返回可用的结构化报告，请查看运行日志。",
    "failure_heading": "项目检查失败",
    "failure_message": "环境检查没有正常完成，请查看诊断日志。",
    "registry_stale": "项目检查完成。总表记录需刷新。",
    "registry_missing": "项目检查完成。当前项目未在总表中登记。",
}

DISCLOSURE_COPY = {"issues": "问题处理", "maintenance": "维护"}


# Unified translation entry copy (#348 P3): choose a ModelProfile first, then
# the ExecutionStrategy that profile supports.
READINESS_COPY = {
    "counts": "待译：{pending} 条 · 待译文件：{pending_files} 个 · 翻译文件：{files} 个",
    "unknown": "未知",
    "empty": "未选择项目；请先到「项目与环境」选择项目。",
    "idle": "环境检查未完成；请先运行环境检查。",
    "running": "环境检查中；当前没有有效结论。",
    "stale": "检查结果已过期；请针对当前项目与设置重新检查。",
    "failed": "环境检查失败；请展开完整详情查看错误后重试。",
    "ready": "项目检查通过；启动时仍需当前任务预检。",
    "warning": "项目检查完成，有注意事项；启动时仍需当前任务预检。",
    "blocked": "项目检查有阻塞项；请先处理环境检查中的事项。",
    "preflight_idle": "当前任务：启动预检未运行。",
    "preflight_running": "当前任务：正在启动预检；尚无有效结论。",
    "preflight_ready": "当前任务：启动预检通过。",
    "preflight_warning": "当前任务：启动预检完成，有注意事项。",
    "preflight_blocked": "当前任务：启动预检阻断。",
    "preflight_failed": "当前任务：启动预检失败，请查看运行日志。",
    "preflight_stale": "当前任务：预检结果已过期，请重新启动预检。",
    "writeback": "启动预检不代表可写回；写回仍需当前结果通过 check。",
    "busy": "当前已有任务运行；请等待结束或停止后再启动。",
    "unsupported": "当前模型不支持所选执行方式；请选择支持的执行方式。",
    "project_unavailable": "当前项目尚未满足此执行方式的条件；请先在「项目与环境」完成准备与检查。",
    "required": "需要处理：",
    "attention": "注意事项：",
    "details": "完整检查详情与次要建议",
    "settings": {"api_keys": "设置 · 密钥", "project": "设置 · 项目", "mv_project": "准备 MV 项目", "context": "设置 · 上下文", "profiles": "设置 · 模型与供应商"},
}

TRANSLATION_PREPROCESSING_COPY = {
    "title": "预处理与上下文（已保存设置）",
    "settings": "上下文设置",
    "no_project": "选择项目后显示预处理与上下文设置。",
    "unavailable": "无法读取当前预处理设置；请检查配置。",
    "enabled": "已开启：{items}",
    "disabled": "未开启：{items}",
    "unsupported": "MV 暂不支持：{items}",
    "unsupported_sugarcube": "SugarCube 暂不支持：{items}",
    "unsupported_enabled": "（配置已开启，需关闭）",
    "none": "无可选增强",
    "features": {
        "rag": "历史译文检索（RAG）",
        "source_index": "原文索引",
        "story_memory": "剧情记忆",
        "project_analysis_brief": "项目摘要注入",
    },
    "assets": "术语表：{glossary}（按命中使用） · 风格设定：{macro}",
    "asset_found": "已找到文件",
    "asset_missing": "未找到文件",
    "asset_unknown": "文件状态未知",
    "inline_macro": "已配置文本",
    "not_configured": "未配置",
    "glossary_path": "术语表：{path}",
    "macro_path": "风格设定文件：{path}",
    "analysis_build": "项目分析预建：{state}；是否用于翻译取决于「项目摘要注入」。",
    "on": "已开启",
    "off": "未开启",
    "note": (
        "显示当前执行方式的已保存设置（含项目覆盖）。开启不代表已完成预建或本次已命中；"
        "可到「上下文库」查看材料状态，实际使用以启动预检和运行结果为准。"
    ),
}

TRANSLATION_TARGET_COPY = {
    "section_title": "模型与执行方式",
    "profile_label": "主模型",
    "profile_tooltip": "模型方案名称用于识别模型与连接；实际执行方式由右侧选择。",
    "strategy_label": "执行方式",
    "open_settings": "模型设置",
    "legacy_profile": "旧配置",
    "unresolved_model": "无法解析当前模型",
    "strategy_labels": {
        "sync": "同步",
        "gemini_batch": "Gemini Batch",
    },
    "resolved": "当前选择：{model} · {strategy}",
    "resolved_stage_prefix": "本阶段模型：",
    "resolved_stage": "本阶段模型：{label}{model} · {strategy} · {origin}",
    "resolved_stage_model_suffix": "（{model}）",
    "resolved_stage_origin_explicit": "显式覆盖",
    "resolved_stage_origin_inherited": "继承默认",
    "resolved_stage_unavailable": "本阶段模型：无法解析（请检查模型路由配置）",
    "resolved_stage_error": "本阶段模型：无法解析。{error}",
    "resolved_stage_invalid_section": "model_routing 必须是 JSON 对象。",
    "legacy_hint": (
        "当前使用旧模型配置，可按现有设置运行。点开「模型设置」可预览迁移或查看旧设置。"
    ),
    "legacy_unresolved_hint": "无法解析旧模型配置，请点击「模型设置」检查；启动时仍会执行预检。",
    "invalid_hint": "model_routing 配置无效，已禁用模型选择：{reason}",
    "unsupported_hint": "该模型不支持{strategy}：{reason}",
    "unsupported_reasons": {
        "missing_sync_generation": "缺少同步生成能力",
        "missing_gemini_adapter": "不是 Gemini 直连模型，无法提交 Gemini Batch",
        "missing_remote_batch": "未声明远程 Batch 能力",
    },
    "empty_profiles": "model_routing 中没有可用的生成 ModelProfile。",
}


# Pre-start preflight dialog copy (#348 P3 increment A). Counts come from the
# shared TranslationPlan scan; no provider/embedding call is made.
# Cost / coverage / quality lines are filled by preflight_display so CLI and
# GUI share one unknown / stale renderer.
SUGARCUBE_BATCH_COPY = {
    "title": "SugarCube Batch 分包管理",
    "work_mode": "SugarCube Batch 从本地离线预检和封包开始；提交、恢复、检查与导出在「分包管理」中操作。",
    "profile_title": "选择 SugarCube Batch 模型",
    "profile_label": "Gemini Batch ModelProfile",
    "profile_configured": "使用项目的 Batch 路由",
    "profile_unavailable": "当前项目没有支持 Gemini Batch 的 ModelProfile。请先在「模型与供应商」中配置。",
    "manifest": "选择分包清单 manifest.json",
    "invalid_manifest": "请选择可读取的 SugarCube Batch 父任务清单。",
    "create_directory": "输入要新建的分包目录路径",
    "action": "选择操作",
    "part": "分包编号（从 1 开始）",
    "confirm_submit": "确定向 Gemini 提交第 {part} 包？这会产生模型费用。",
    "confirm_apply": "确定按最近一次通过的检查生成项目配置中的独立译版 HTML？",
    "confirm_collect_skips": "确定回收已提交分包，并关闭从未建单的分包？这些目标会留给补译。",
    "confirm_sync": "确定对父任务当前缺口启动或继续 Sync 补译？可能产生模型费用。",
    "confirm_sync_unknown": "确定重试结果未知的 Sync 请求？这些请求可能已经计费，再次发送可能重复扣费。",
    "collection_pending": "还有分包待提交或待回收。回收完成后才能补译。",
    "collection_complete": "分包已回收，可以为当前缺口创建小 Batch 或用 Sync 补齐。",
    "retry_group": "小 Batch 第 {retry} 轮",
    "retry_created": "已创建第 {retry_number} 轮小 Batch：{retry_manifest_path}",
    "sync_run": "补译运行 {sync_run_id} · {sync_run_status}",
    "sync_unknown": "{count} 条 Sync 结果未知，需要确认可能重复计费后才可重试。",
    "failure": "操作未完成，请查看诊断日志。",
    "coverage": "父任务有效译文 {valid_items}/{expected_items}，待解决 {unresolved_items} 条。",
    "part_status": "第 {part} 包 · {file} · {job_state} · {request_count} 个请求",
    "part_recover": " · 需恢复提交回执",
    "part_resume": " · 已上传，可续提",
    "part_results": " · 有效 {accepted_items} 条，待解决 {unresolved_items} 条",
    "preview": "预览文件：{path}",
    "open_preview": "在浏览器打开绑定预览",
    "preview_unavailable": "绑定预览已移动、更改或无法打开。请重新检查父任务。",
    "output": "译版 HTML：{path}",
    "created": "已封装 {part_count} 包，清单：{manifest_path}",
    "gate_allow": "父任务写回检查通过。",
    "gate_deny": "父任务写回检查未通过。",
    "actions": (
        ("创建本地分包", "sugarcube-batch-build", ()),
        ("查看本地状态", "status", ("--local",)),
        ("刷新远端分包状态", "status", ()),
        ("提交分包", "submit", ()),
        ("从现有上传续提", "submit", ("--resume",)),
        ("恢复提交回执", "recover-submit", ()),
        ("下载并校验入库", "download", ()),
        ("回收已提交分包", "sugarcube-batch-collect", ()),
        ("回收并关闭未提交分包", "sugarcube-batch-collect", ("--skip-unsubmitted",)),
        ("为缺口创建小 Batch", "sugarcube-batch-retry", ()),
        ("启动或继续 Sync 补译", "sugarcube-batch-sync", ()),
        ("重试结果未知的 Sync 请求", "sugarcube-batch-sync", ("--retry-unknown",)),
        ("检查父任务并生成预览", "check", ()),
        ("生成独立译版 HTML", "apply", ()),
    ),
}

TRANSLATION_PREFLIGHT_COPY = {
    "sugarcube_batch_title": "SugarCube Batch 离线预检",
    "offline_batch": "离线包共 {request_count} 个请求，{part_count} 包，{jsonl_bytes} 字节。\n",
    "offline_batch_part": "{file}：{request_count} 请求，{jsonl_bytes} 字节，预计排队 {estimated_enqueued_tokens} token。\n",
    "title": "开始前确认",
    "blocked_title": "预检未通过",
    "command_label": "翻译预检",
    "body": (
        "模型：{model}（{profile}）\n"
        "执行方式：{strategy}\n"
        "项目：{root}\n"
        "待处理：{files} 个文件 / {items} 个条目 / {chunks} 个 chunk（{max_items} 条 / {max_chars} 字符）\n"
        "{run_budget}上下文来源：{contexts}\n"
        "{cost}\n"
        "{coverage}\n"
        "{quality}\n"
        "风险与提示：\n{risks}"
    ),
    "run_budget": (
        "运行预算：{initial_requests} 个初始请求 / 上限 {max_total_attempts_per_run} 次 / "
        "重试余量 {retry_headroom} 次 / 时限 {max_elapsed_seconds} 秒\n"
    ),
    "run_concurrency": "请求并发上限：{max_in_flight}\n",
    "glossary_budget": "术语命中 {matched} 次，注入 {included} 次，共占用 {estimated_units} 估算单位（每批上限 {budget_per_request}）。"
                       "术语预算截断 {truncated_by_budget} 次，窗口截断 {truncated_by_input} 次，让出跨页只读行 {cross_passage_rows_evicted} 条。\n",
    "glossary_omitted": "截断术语（最多显示 8 项）：{terms}\n",
    "macro_statuses": {
        "unconfigured": "未配置", "missing": "文件不存在", "empty": "文件为空",
        "outside_project": "文件在项目目录外", "unreadable": "文件不可读",
        "disabled": "已关闭", "over_budget": "超出宏设定预算，整段跳过",
        "input_limited": "部分请求受输入窗口限制", "included": "已注入",
    },
    "macro_budget": "宏设定 {status}，每请求需要 {required_units_per_request} / 上限 {budget_per_request}，"
                    "注入 {included_requests} 个请求，共占用 {estimated_units} 估算单位。\n",
    "priority_context_budget": "术语和宏设定共占用 {estimated_units} 估算单位，"
                               "让出跨页行 {cross_passage_rows_evicted} 条、同页行 {same_passage_rows_evicted} 条。\n",
    "no_risks": "无",
    "context_labels": {
        "rag": "RAG 记忆库",
        "source_index": "原文索引",
        "story_memory": "剧情记忆",
        "project_analysis_brief": "项目摘要",
        "local_context": "局部前后文",
        "macro_setting": "风格设定",
    },
    "context_on": "启用",
    "context_off": "关闭",
    "context_local_window": "前 {before} / 后 {after}",
    "severity_labels": {
        "error": "错误",
        "warning": "警告",
        "info": "提示",
    },
    "risk_line": "- [{severity}] {message}（{code}）",
    "strategy_labels": {
        "sync": "同步",
        "gemini_batch": "Gemini Batch",
    },
    "blocked_message": "预检发现阻塞项，已取消启动：\n\n{facts}",
    "segmented_title": "运行预算不足，是否分段执行？",
    "segmented_message": (
        "当前配置不足以在单次运行内完成全部待派发请求（不会自动扩大上限）：\n\n{facts}\n\n"
        "你可以选择「取消并调整预算」，或明确选择「按当前上限分段执行」。"
        "分段执行耗尽上限后会保留已验收结果，后续可使用「复用结果新建任务」续译。"
    ),
    "segmented_confirm_yes": "分段执行",
    "segmented_confirm_no": "取消并调整预算",
    "failed_message": "预检命令没有返回可用的机器结果，已取消启动。请查看诊断与运行日志。",
    "confirm_question": "确认开始任务？",
    "confirm_yes": "开始任务",
    "confirm_no": "取消",
    "cancel_hint": "已取消启动。",
    "start_failed_title": "无法开始预检",
    "start_failed_message": "预检命令未能启动。请检查工具路径与当前任务状态后重试。",
}


# Durable Sync run GUI copy (#348 P3). The GUI only shows public snapshot
# fields; it never reads the run's SQLite state or invents retry/freshness
# semantics. Command-reference labels stay in ``DURABLE_SYNC_COPY`` above.
REPAIR_RECOVERY_COPY = {
    "command": "同步修补·继续已保存的任务",
    "resume_hint": "可从命令参考复制恢复命令。填写原报告及运行目录，并沿用原有参数。",
}

SUGARCUBE_MACRO_COPY = {
    'entry': '宏设定草拟与发布',
    'entry_tip': '用已审阅的可见文本和术语表离线生成草稿，预览差异和预算后发布。',
    'title': 'SugarCube 宏设定草稿',
    'generate_failed': '离线草拟失败。请在诊断日志中查看覆盖审阅或草稿路径的提示。',
    'options_title': '打开或新建宏设定草稿',
    'options_open': '打开或草拟',
    'draft_path': '项目内 Markdown 草稿',
    'passage': 'Passage {number}（ID 或名称）',
    'sample_hint': '留空时自动选择代表性 passage。指定 passage 时请选择尚未创建的草稿文件。',
    'existing_draft': '草稿已存在。清空 passage 以打开它，或指定新的草稿路径。',
    'editor': '可编辑草稿',
    'diff': '与已发布版本的差异',
    'no_diff': '草稿与已发布版本一致。',
    'budget': '每请求 {required_units_per_request} / {budget_per_request} 估算单位',
    'over_budget': '超出 {over_budget_units} 单位。请精简后发布，避免翻译时整段跳过。',
    'disabled': '当前项目的宏设定预算为 0，无法发布。',
    'empty': '请先填写草稿。',
    'unsaved': '请先保存当前编辑，再确认发布。',
    'save': '保存草稿',
    'publish': '确认发布',
    'confirm': '将这份已审阅的草稿发布到以下文件？\n{target}\n已有文件会先备份。',
    'published': '已发布到 {target}',
    'backup': '旧版本备份在 {backup}',
    'discard': '放弃尚未保存的草稿编辑？',
    'stale': '项目路径或宏设定预算已改变，请关闭窗口后重新审阅。',
}

SUGARCUBE_PROJECT_COPY = {
    "unsupported_work_mode": "当前 SugarCube 项目不支持此任务。可在「翻译」执行 Sync 或 Gemini Batch，在「关键词／术语」和「上下文库」准备项目资料。",
    "source_label": "SugarCube 原始 HTML",
    "source_description": "填写项目内的 Twine 导出 HTML。相对路径以游戏根目录为基准。",
    "output_label": "SugarCube 译版 HTML",
    "output_description": "填写项目内独立的输出路径，例如 build/zh.html。",
    "builtin_ui_label": "SugarCube 内置界面简体中文",
    "builtin_ui_description": "启用后，检查和独立译版会使用简体中文的存读档、重启等系统界面。需要标准 SugarCube 2.37.3 运行时。修改此设置后，重新检查并打开新预览。",
    "wiki_literals_label": "SugarCube Wiki 标签确认清单",
    "wiki_literals_description": "填写项目内的 JSON 路径。可从覆盖材料复制已核实的具体链接位置。留空表示没有项目确认。",
    "wiki_literals_export_command": "导出覆盖材料及 Wiki 标签待审位置",
    "scope_label": "SugarCube 候选 ID",
    "scope_description": "逐行填写已审阅的候选 ID。留空时使用覆盖审阅确认的可译候选。",
    "codex_index_label": "SugarCube 图鉴/词典索引 passage",
    "codex_index_description": "逐行填写图鉴或词典索引 passage 的 ID 或名称。离线结构化导出只读取这些索引及其静态指向的条目。",
    "codex_entry_label": "SugarCube 图鉴/词典条目 passage",
    "codex_entry_description": "逐行填写直接选定的图鉴或词典条目 passage ID 或名称。留空表示未指定直接条目。",
    "grouping_label": "SugarCube 请求分组",
    "grouping_description": "新任务默认按导出 HTML 顺序切块。可切换为场景分组。续跑沿用已保存的请求。",
    "attempt_limit_label": "SugarCube 单次运行尝试上限",
    "attempt_limit_description": "包括首次请求、重试和拆分后的请求。预检会按当前计划提示建议值。",
    "time_limit_label": "SugarCube 单次运行时限（秒）",
    "time_limit_description": "从首次发送请求计时。新建或派生任务使用当前值，续跑沿用已保存的时限。",
    "concurrency_label": "SugarCube 请求并发上限",
    "concurrency_description": "同一时间可发出的请求数，默认 1。新建或派生任务保存当前值，续跑沿用已保存的上限。",
    "glossary_budget_label": "SugarCube 每批术语预算",
    "glossary_budget_description": "按输入估算单位限制命中的术语。默认 512，设为 0 时关闭注入。",
    "macro_budget_label": "SugarCube 每批宏设定预算",
    "macro_budget_description": "默认 512 个输入估算单位，设为 0 时关闭注入。装不下时跳过整段并在预检提示。",
    "batch_max_requests_label": "SugarCube Batch 每包请求数",
    "batch_max_requests_description": "离线分包的请求数上限。默认 600。",
    "batch_token_limit_label": "SugarCube Batch 每包排队 token",
    "batch_token_limit_description": "离线分包的估算上限。默认 10,000,000；实际配额以项目为准。",
    "batch_preflight_command": "SugarCube Batch 离线预检",
    "batch_check_command": "检查 Batch 并生成 HTML 预览（含内置界面设置），提示疑似正文错配",
    "sync_check_command": "检查 Sync 并生成 HTML 预览（含内置界面设置），提示疑似正文错配",
    "batch_build_command": "生成 SugarCube Batch 本地包",
    "batch_verify_command": "验证 SugarCube Batch 本地包",
    "preflight_command": "SugarCube 启动预检（含运行预算、术语与宏设定）",
    "resume_command": "续跑 SugarCube 同步任务",
    "derive_command": "复用已有译文并派生 SugarCube 任务",
    "sync_message": "SugarCube 使用耐久 Sync。新任务默认按文件顺序分组，可在项目设置切换。检查通过后可以打开 HTML 预览，再写出独立译版。",
    "ready_heading": "SugarCube 项目可同步翻译",
    "blocked_heading": "SugarCube 项目需要检查",
    "ready_message": "可以在同步翻译页启动任务，并在检查通过后打开 HTML 预览。",
    "review_required": "请导出覆盖报告，完成并导入当前 HTML 的覆盖审阅。",
    "relative_resources": "原始 HTML 使用了相对资源路径。请先提供资源已内嵌的单文件导出。",
    "preview_label": "在浏览器打开 HTML 预览",
}

SUGARCUBE_REQUEST_GROUPING_LABELS = {
    "file_order": "文件顺序",
    "scene": "场景分组",
}

DURABLE_SYNC_RUN_COPY = {
    "status_by_id": "按运行 ID 查询同步任务并只读重解析失败回执",
    "run_label": "运行 ID",
    "run_dir_label": "运行目录",
    "check_manifest_label": "检查清单",
    "ack_warning": "同步翻译·确认指定质量报警",
    "unack_warning": "同步翻译·撤销指定质量报警的确认",
    "status_label": "运行状态",
    "status_unknown": "未知",
    "model_fact": "模型：{provider} / {model}",
    "status_labels": {
        "paused": "已暂停",
        "pause_requested": "等待在途回执",
        "planned": "已创建，等待执行",
        "running": "执行中",
        "cancel_requested": "正在取消",
        "completed": "已完成",
        "completed_with_errors": "完成但有未解决项",
        "failed": "失败",
        "cancelled": "已取消",
    },
    "next_action_label": "下一步",
    "next_action_labels": {
        "wait_pause": "等待暂停完成",
        "resume": "继续运行",
        "check": "生成检查预览",
        "derive": "复用结果新建任务",
        "wait_cancel": "等待取消完成",
    },
    "outcome_unknown_fact": "结果未知请求（可能已计费，重试需显式确认）",
    "cancel_requested_fact": "已请求取消，执行器会在安全点停止调度",
    "anomaly_heading": "同步任务状态异常",
    "anomaly_message": "没有正在等待完成的步骤。",
    "interrupted_heading": "本机同步命令已中断",
    "interrupted_locate_heading": "本机同步命令已中断，正在定位运行记录",
    "interrupted_locate_message": (
        "本机进程已停止。正在按运行 ID 查询这次任务，随后可继续或取消。"
    ),
    "recover_located_heading": "已定位这次同步运行",
    "recover_located_message": (
        "本机进程已停止，同步运行仍可继续或取消；"
        "请选择「继续 / 查看最新任务」或「取消任务」。"
    ),
    "recover_located_terminal_message": (
        "这次运行已经结束；点击「继续 / 查看最新任务」可生成检查预览。"
    ),
    "recover_located_derive_message": (
        "这次运行存在未解决或结果未知项；如需继续，请使用「复用结果新建任务」"
        "（默认排除结果未知条目，不重复调用）。"
    ),
    "worker_stopped_message": (
        "本机进程已停止，但同步运行不会被隐式取消；"
        "已提交的请求不会重发，可稍后用「继续 / 查看最新任务」恢复。"
    ),
    "command_interrupted_message": "本机命令已中断；可稍后重试，已持久化的运行记录不受影响。",
    "plan_preparation_interrupted": "建计划已中断。Ren’Py 与 RPG Maker MV 项目重新点击「开始」时可复用已保存的检索查询。",
    "query_retry_title": "确认重发结果未知的检索请求",
    "query_retry_message": "检索请求已发出，但本地没有保存响应。重发可能重复计费，是否继续？",
    "query_retry_confirm": "确认重发",
    "query_retry_heading": "正在继续准备同步计划",
    "query_retry_continue": "正在复用已保存的查询向量，并重发已确认的请求。",
    "query_retry_command": "同步翻译·确认重发结果未知的检索请求",
    "query_fresh_start_command": "同步翻译·使用新令牌重新建计划",
    "segmented_retry_title": "确认按当前上限分段执行",
    "segmented_retry_message": (
        "待派发工作量超过当前单次运行上限（不会自动扩大上限）。\n"
        "{summary}\n\n"
        "是否明确按当前上限分段执行？耗尽后将保留已验收结果，并可用「复用结果新建任务」续译。"
    ),
    "segmented_retry_confirm": "确认分段执行",
    "segmented_retry_heading": "正在按当前上限分段执行",
    "segmented_retry_continue": "不会自动扩大预算上限；耗尽后将保留已完成结果。",
    "budget_stop_reason_labels": {
        "run_policy.max_attempts": "达到整轮尝试次数上限",
        "run_budget_exhausted.time": "达到整轮运行时限",
        "run_budget_exhausted.cost": "达到费用上限",
    },
    "query_preparation_fact": "检索查询已保存 {saved} 条，复用 {reused} 条，本次新取 {new} 条",
    "plan_preparation_fact": "计划准备耗时：总计 {total:.2f}s（加载 {load:.2f}s · 查询 {query:.2f}s · 检索 {retrieve:.2f}s · 冻结 {freeze:.2f}s；索引加载：原文 {source_loads} 次 / 历史 {history_loads} 次）",
    "log_hint_fact": "原始输出已保留在诊断与运行日志中",
    "error_fallback": "同步命令执行失败（{code}），请查看诊断与运行日志。",
    "error_messages": {
        "SYNC_RUN_NOT_FOUND": "没有找到同步运行记录；请先启动一次同步翻译。",
        "SYNC_RUN_BUSY": "该运行正在被另一个进程使用；请等待其结束后重试。",
        "SYNC_RUN_STORAGE_ERROR": "运行存储校验失败；请查看诊断日志，必要时从备份恢复。",
        "SYNC_RUN_ARTIFACT_MISSING": "运行制品缺失；请重新生成检查预览。",
        "SYNC_RUN_ARTIFACT_STALE": "运行制品已变化；请重新生成检查预览。",
        "SYNC_RUN_NOT_TERMINAL": "运行尚未结束，暂时不能生成检查预览；请先继续运行。",
        "SYNC_RUN_NO_WORK": "当前没有待翻译内容，无需启动同步任务。",
        "SYNC_PLAN_QUERY_OUTCOME_UNKNOWN": "同步计划有结果未知的检索请求，确认可能重复计费后才会重发。",
        "SYNC_PLAN_QUERY_INVALID_RESPONSE": "检索响应已保存，但向量或用量校验失败。若确需再次调用供应商，请从诊断命令使用新令牌重新建计划。",
        "SYNC_PLAN_QUERY_FAILED": "检索查询失败，已保存的向量仍可复用。修复问题后重新点击「开始」。",
        "SYNC_RAG_RETRY_CONFIRMATION_STALE": "历史库重试确认已失效。请重新点击「继续更新历史库」查看当前状态。",
        "SYNC_RAG_RETRY_REQUIRES_RUN": "历史库重试确认仅适用于原 Ren’Py 同步翻译运行。",
        "SYNC_RUN_ID_FILE_FAILED": "未能写入同步运行 ID 文件，任务尚未执行。请查看诊断日志后重试。",
        "SYNC_RUN_BUDGET_EXHAUSTED": (
            "当前运行预算不足以完成本次计划，已在调用模型前拦截（不会自动扩大上限）。"
            "请按预检建议调整上限，或明确选择分段执行。"
        ),
        "SYNC_RUN_FRESHNESS_MISMATCH": (
            "项目、源文件、模型或配置已变化，sync-resume 按严格校验拒绝续跑；"
            "若源运行已结束且仅调整模型/推理强度或配置，可使用「复用结果新建任务」安全复用。"
        ),
        "INVALID_RUN_SELECTOR": "运行选择参数无效；请重新从「继续 / 查看最新任务」进入。",
        "STALE_CHECK": "上次检查已失效；请重新生成检查预览后再写回。",
        "UNSAFE_CHECK_STATUS": "检查未通过，不能写回；请先处理阻塞项。",
    },
    "no_run_heading": "没有可继续的同步任务",
    "failed_heading": "同步任务失败",
    "run_failed_message": "运行已失败；请查看诊断与运行日志及公开制品，修正后可复用结果新建任务。",
    "started": "同步任务已启动",
    "resumed": "同步任务已恢复",
    "terminal_heading": "同步执行已完成",
    "terminal_message": "执行器已停止调度；正在离线生成检查预览，不会修改项目脚本。",
    "cancelled_heading": "同步任务已取消",
    "cancelled_message": "运行已取消；已完成的结果仍保留在运行记录中。",
    "pause": "安全暂停",
    "pause_hint": "停止新派发和重试，等待在途回执。暂停期间仍计入总时限。",
    "pause_failed": "暂停请求未确认，请查看运行状态或重试。",
    "paused": "已暂停，可调整预算后继续",
    "pause_requested": "已请求暂停，等待在途回执。若进程已退出，租约到期后可再次请求暂停。",
    "resume_limits": "调整并继续当前任务",
    "budget_usage": "尝试已用 {attempts_used} 次，剩余 {attempts_remaining} 次。墙钟已用 {elapsed_seconds} 秒，剩余 {remaining_seconds} 秒。",
    "cancel_wait_heading": "正在等待取消完成",
    "cancel_wait_message": "已请求取消；执行器会在安全点停止，请稍后查询最新状态。",
    "run_pending_message": "运行尚未结束；可稍后查询最新状态或继续运行。",
    "recover_heading": "正在恢复同步任务",
    "recover_message": "将从已持久化的进度继续，不会重发已提交的请求。",
    "completed_heading": "同步任务已完成",
    "completed_message": "运行已结束；点击「继续 / 查看最新任务」可生成检查预览。",
    "derive_heading": "同步任务已结束，可复用结果新建任务",
    "derive_message": (
        "该运行存在未解决项或结果未知项，默认不能直接继续；"
        "请确认重复调用/计费风险，或在排除结果未知条目后复用结果新建任务。"
    ),
    "pending_heading": "同步任务仍在运行",
    "pending_message": "可稍后查询最新状态；关闭本机进程不会取消该运行。",
    "cancel_done_message": "取消请求已完成；已完成的结果仍保留在运行记录中。",
    "cancel_missed_heading": "取消未生效，运行已经结束",
    "cancel_missed_message": (
        "运行在取消生效前已经结束；已完成的结果仍保留，可继续生成检查预览。"
    ),
    "cancel_unknown_message": "取消请求已发送；请稍后查询最新状态确认结果。",
    "derive_button": "复用结果新建任务",
    "derive_button_tooltip": "基于该运行已成功且仍通过校验的结果创建新的同步任务（原运行记录不会被修改）。",
    "derive_confirm_title": "复用结果新建同步任务",
    "derive_confirm_body": (
        "将复用运行 {run_id} 中已成功且仍通过校验的结果，创建新的同步任务；"
        "原运行记录不会被修改。是否继续？"
    ),
    "derive_unknown_title": "选择结果未知条目的处理方式",
    "derive_unknown_body": (
        "运行 {run_id} 存在 {count} 条结果未知的内容。"
        "它们是否已被服务端执行无法确定，重试可能导致重复调用与计费。"
    ),
    "derive_exclude_option": "排除结果未知条目（当前范围须已移除这些条目）",
    "derive_retry_option": "重试结果未知条目（确认可能重复调用/计费）",
    "derive_dialog_hint": "新建任务只会复用已确认成功、且仍通过当前适配器校验的结果，不会修改原运行记录。",
    "derive_preview_running": "正在生成派生复用预览（只读，不调用模型或 embedding）",
    "derive_preview_title": "派生复用预览",
    "derive_preview_failed_title": "无法生成派生复用预览",
    "derive_preview_failed_message": "派生复用预览失败，未创建新任务。请查看诊断与运行日志中的错误详情。",
    "derive_reuse_model_change_checkbox": "模型/推理强度/生成参数已变更，显式沿用通过当前适配器复验的 {count} 条已验收译文",
    "derive_reuse_budget_hint": "上方预算按默认选项估算。关闭冻结参考复用可能导致对应译文全部重译。更改选项后请先更新预览，再确认新预算。",
    "derive_refresh_button": "更新预览和预算",
    "derive_updated_title": "确认更新后的派生预览和预算",
    "derive_reuse_frozen_context_checkbox": "复用 {count} 个分块的冻结检索参考（避免重复调用 embedding）",
    "derive_reuse_fact": "派生复用：译文 {reused_items}/{total_items} 条 · 冻结检索 {reused_chunks} 块 · 重检 {re_retrieve_chunks} 块",
    "derive_exclusion_preview_command": "同步翻译·核对当前范围是否已排除结果未知条目",
    "derive_preview_command": "同步翻译·只读预览派生复用兼容性",
    "derive_model_change_command": "同步翻译·模型/推理强度变更后沿用已验收译文并派生",
    "derived_heading": "已创建新的同步任务",
    "derived_message": "新运行已结束；正在离线生成检查预览。",
    "check_ready_heading": "检查通过，已生成可写回预览",
    "check_ready_message": (
        "结果、结构与质量门禁已通过检查；项目脚本尚未修改，请审查后确认写回。"
    ),
    "check_blocked_heading": "检查未通过，不能写回",
    "check_blocked_message": "写回门禁已拒绝该结果；请处理阻塞项后重新生成检查预览。",
    "apply_preview_button": "确认并写回预览",
    "applied_heading": "同步翻译已写回",
    "applied_message": "预览已通过源快照与绑定校验，并原子写入项目脚本。",
    "already_applied_heading": "该预览已写回过",
    "already_applied_message": "项目脚本已保持上次写回的内容。",
    "check_already_applied_message": "已确认译文写回完成，原检查预览已保留。",
    "rag_pending_heading": "译文已写回，历史库更新待恢复",
    "rag_pending_message": "再次确认同一预览可继续更新历史库，并复用已保存的向量和批次响应。若日志提示响应校验失败，该文件的更新仍待恢复。",
    "rag_recovery_button": "继续更新历史库",
    "rag_recovery_message": "点击「继续更新历史库」可复用已保存的向量和批次响应。",
    "rag_recovery_confirm": "将重新校验已写回的译文和检查制品，再继续更新历史库。是否继续？",
    "rag_recovery_running": "正在恢复同步 RAG 历史库",
    "rag_recovery_running_message": "正在复核已写回的译文并复用已保存的向量。",
    "rag_resumed_fact": "已从本地恢复 {count} 条历史向量",
    "rag_unknown_fact": "历史库结果未知的批次：{count}",
    "rag_unknown_message": "历史库有已请求但未保存响应的批次。确认可能重复计费后才会重试对应批次。",
    "rag_retry_title": "确认重试历史库批次",
    "rag_retry_message": "该批次可能已在供应商侧执行。重试可能重复计费，本次只重发与当前确认匹配的批次。是否继续？",
    "rag_retry_confirm": "确认重试该批次",
    "rag_apply_command": "写回同步预览或续接历史库更新",
    "rag_retry_command": "确认重试结果未知的历史库批次",
    "rag_check_command": "检查同步结果或查找待恢复的历史库更新",
}


# Settings · Model Profiles page copy (#348 P3). Credential references only.
MODEL_CATALOG_SOURCE_LABELS = {
    "provider_models_endpoint": "供应商模型列表",
}

ADVANCED_SETTINGS_NAV_COPY = {
    "catalog_entry": "{label} · 新增模型 ID",
    "hint": "高级设置影响请求、上下文和本地路径；无效字段会阻止保存。",
    "search": "搜索中文标签或配置键（Ctrl+F）",
    "search_label": "查找设置",
    "search_help": "按 Enter 定位设置；搜索框获得焦点时，按 Esc 清除搜索。",
    "category": "跳转类别",
    "all_categories": "选择类别…",
    "clear": "清除搜索",
    "previous": "上一项",
    "next": "下一项",
    "matches": "匹配 {count} 项；按 Enter 定位，Tab 可进入字段。",
    "empty": "共 {count} 项设置；可搜索或跳转类别。",
    "no_matches": "没有匹配的设置；请修改关键词或清除搜索。",
    "engine_notice_title_mv": "RPG Maker MV 高级参数过滤",
    "engine_notice_title_sugarcube": "SugarCube 高级参数过滤",
    "engine_notice_hidden": "已隐藏当前引擎未适配的 {hidden} 个分组，可随时展开查看全部参数。",
    "engine_notice_showing_all": "当前正在显示全部引擎的高级参数（含 {hidden} 个当前引擎未适配分组）。",
    "show_all_engines": "显示全部参数",
    "show_current_engine": "仅显示当前引擎",
}

MODEL_PROFILES_PAGE_COPY = {
    "hint": (
        "选择任务使用的模型，或维护模型方案与供应商连接。"
        "修改后点击「保存设置」生效，凭据只保存引用。"
    ),
    "sections_label": "模型与供应商配置区域",
    "routes_tab": "默认与阶段",
    "profiles_tab": "模型方案",
    "providers_tab": "供应商连接",
    "management_show": "配置管理与旧设置…",
    "management_hide": "收起配置管理与旧设置",
    "edit_provider": "编辑连接",
    "routes_hint": "未勾选的阶段沿用默认模型和执行方式；勾选后可为该阶段单独设置。",
    "route_override": "单独设置阶段",
    "legacy_hint": (
        "这个项目仍使用旧模型配置。可在此预览并迁移，保留原有模型、供应商连接和阶段路由。"
    ),
    "migrate_button": "预览迁移",
    "legacy_title": "旧模型配置",
    "legacy_fields_show": "展开旧配置兼容（{count} 项旧字段）",
    "legacy_fields_hide": "收起旧配置兼容",
    "invalid_title": "模型路由配置无效",
    "empty_title": "尚未创建模型路由配置",
    "ready_title": "模型路由配置",
    "management_title": "配置管理与旧设置",
    "readiness_valid": "配置校验通过；凭据与实际连接尚未验证。",
    "readiness_invalid": "配置有 {count} 项校验问题，保存会被阻止；请检查模型、供应商和阶段路由。",
    "remove_pending_title": "等待保存移除操作",
    "invalid_hint": (
        "model_routing 配置无效（{reason}），已禁用编辑与创建。"
        "请修正配置文件，或点击「移除模型路由配置」并在保存后回退旧配置；"
        "移除不会修复或迁移旧配置本身。"
    ),
    "profiles_group": "模型方案",
    "profile_editor_group": "模型方案详情",
    "providers_group": "供应商连接",
    "provider_editor_group": "供应商连接详情",
    "defaults_group": "默认主模型与执行方式",
    "routes_group": "任务阶段路由",
    "capabilities_group": "能力覆盖（高级）",
    "capabilities_show": "展开能力覆盖与上下文预算",
    "capabilities_hide": "收起能力覆盖与上下文预算",
    "capability_risk": (
        "覆盖值会直接改变运行时能力判定，可能让不受支持的组合通过预检；"
        "仅在确认 Provider 实际能力后使用。"
    ),
    "diagnostics_group": "诊断",
    "create_button": "创建模型路由配置",
    "create_tooltip": (
        "创建一个最小的模型路由配置"
        "（Google Gemini 供应商连接 + Gemini Main 模型方案，暂定执行方式为 Gemini Batch）。"
    ),
    "create_blocked_tooltip": (
        "检测到旧模型配置：请先按页面说明完成迁移；"
        "空白创建会丢失旧模型、供应商连接与阶段路由。"
    ),
    "create_invalid_tooltip": (
        "model_routing 当前无效：请先修正或移除，不能从空白创建覆盖。"
    ),
    "remove_button": "移除模型路由配置",
    "remove_tooltip": (
        "保存后删除 model_routing，运行时回退到旧配置；可用「重新加载」撤销；"
        "不会修复或迁移旧配置本身。"
    ),
    "remove_pending": (
        "已标记移除 model_routing；保存设置后生效，重新加载可撤销；"
        "移除不会修复旧配置本身。"
    ),
    "add_profile": "新增",
    "copy_profile": "复制",
    "delete_profile": "删除",
    "diagnose": "诊断",
    "add_provider": "新增供应商",
    "delete_provider": "删除供应商",
    "strategy_labels": {
        "sync": "同步",
        "gemini_batch": "Gemini Batch",
    },
    "strategy_unavailable_suffix": "（不可用）",
    "strategy_placeholder": "请选择执行方式",
    "profile_placeholder": "请选择主模型",
    "embedding_none_option": "（不绑定）",
    "new_provider_label": "新供应商",
    "new_profile_label": "新模型方案",
    "create_provider_label": "Google Gemini",
    "create_profile_label": "Gemini Main",
    "models_placeholder": "逗号分隔；留空只使用主模型",
    "context_labels": {
        "context_limit_tokens": "上下文上限 tokens",
        "context_budget_tokens": "上下文预算 tokens",
    },
    "validation_summary": "当前有 {count} 项校验问题，保存会被阻止。",
    "diagnostics_empty": "没有可显示的诊断项。",
    "probe_report_title": (
        "能力探测：{profile}（{adapter}）状态 {status}，请求数 {requests}"
    ),
    "probe_capability_line": "- {name}：{status}{detail}",
    "profile_label": "方案名称 / ID",
    "provider_label": "供应商连接",
    "model_label": "模型",
    "models_label": "轮换模型",
    "embedding_label": "嵌入模型方案",
    "override_label": "覆盖",
    "inherit_value": "跟随适配器",
    "force_on": "强制支持",
    "force_off": "强制不支持",
    "structured_output_label": "结构化输出模式",
    "reasoning_effort_label": "推理强度 (reasoning_effort)",
    "reasoning_effort_default": "默认（留空 / 跟随服务端）",
    "reasoning_effort_hint": "仅对 OpenAI Compatible 同步模型生效；留空时不会向请求体发送该字段。",
    "reasoning_effort_invalid": "推理强度校验失败：{reason}",
    "preset_placeholder": "选择预设以填充连接（不会自动保存）",
    "extra_headers_invalid": "额外请求头必须是 JSON 对象：{reason}",
    "model_placeholder": "选择、搜索或输入模型 ID",
    "model_choices_hint": "可搜索、选择或手填模型 ID；刷新可从当前供应商获取更多选项。",
    "model_catalog_unsupported": "此连接暂未配置可读取的模型目录；可手填模型 ID，或在「编辑连接」中填写模型目录 URL。",
    "model_catalog_save_connection": "请先保存供应商连接与模型方案，再刷新该连接的模型目录。当前编辑内容会保留。",
    "model_catalog_button": "刷新模型列表",
    "model_catalog_running": "正在拉取模型…",
    "model_catalog_tooltip": (
        "点击后只读获取当前连接的模型目录，不生成内容。"
        "支持 Gemini、OpenAI 兼容直连，以及已有官方目录或自定义目录 URL 的 LiteLLM 连接。"
        "失败或未收录时仍可手动输入模型 ID。"
    ),
    "model_catalog_command": "刷新 Gemini / LiteLLM / OpenAI 兼容模型目录（只读）",
    "model_catalog_loaded": "已拉取 {count} 个模型（来源：{source}）；手动输入始终可用。",
    "model_catalog_failed": "模型目录拉取失败：{code}。仍可手动输入模型 ID。",
    "model_catalog_stale": "已忽略 Profile「{profile_id}」的过期目录结果，请重新拉取。",
    "model_catalog_unavailable": "当前宿主不支持模型目录拉取，请手动输入模型 ID。",
    "default_profile_label": "主模型",
    "default_strategy_label": "默认执行方式",
    "route_stage_labels": {
        "translation": "初译",
        "keyword": "术语",
        "revision": "订正",
        "project_analysis": "项目分析",
        "final_review": "最终审校",
    },
    "route_profile": "模型方案",
    "route_strategy": "执行方式",
    "route_inherited": "跟随默认",
    "provider_fields": {
        "label": "标签",
        "adapter": "适配器",
        "preset": "供应商预设",
        "upstream": "上游供应商",
        "base_url": "API Base",
        "models_url": "模型目录 URL",
        "credential_kind": "凭据引用",
        "credential_name": "引用名称 / 环境变量",
        "credential_env": "备用环境变量",
        "extra_headers": "额外请求头（JSON，非敏感）",
    },
    "credential_kind_labels": {
        "api_keys_json": "本机 api_keys.json 槽位",
        "keyring": "系统安全存储（keyring）",
        "env": "环境变量引用",
        "none": "无需鉴权",
    },
    "no_selection": "尚未选择 ModelProfile。",
    "saved_hint": "修改会随「保存设置」一起写入 translator_config.json。",
    "delete_profile_blocked": "该 ModelProfile 仍被默认值、阶段路由或 embedding 引用，不能删除。",
    "delete_provider_blocked": "该 Provider 仍被 ModelProfile 使用，不能删除。",
    "unknown_error": "操作失败：{reason}",
    "probe_button": "测试所选 Profile 能力",
    "probe_running": "正在测试能力…",
    "probe_tooltip": (
        "发起恰好 1 次真实 Provider 请求，分别报告鉴权、同步生成、结构化输出、"
        "reasoning、usage，并显示 Batch/embedding 的声明能力；会产生少量费用。"
    ),
    "invalid_integer": "以下字段需要整数，已忽略对应覆盖值：{fields}。",
    "no_supported_strategy": (
        "该 ModelProfile 没有可用执行方式：请检查能力覆盖或 Provider 配置。"
    ),
    "probe_unavailable": "当前宿主不支持能力探测。",
    "probe_failed": "能力探测失败：{code}。请查看诊断与运行日志。",
    "reason_labels": {
        "missing_provider": "该 ModelProfile 引用的 Provider 不存在",
        "embedding_profile": "embedding profile 不能用于生成阶段",
        "missing_gemini_adapter": "不是 Gemini 直连模型，无法使用 Gemini Batch",
        "missing_remote_batch": "该模型未声明远程 Batch 能力",
        "missing_sync_generation": "该模型未声明同步生成能力",
        "unsupported_strategy": "不支持的执行方式",
    },
    "error_messages": {
        "STRATEGY_NOT_SUPPORTED": "该模型不支持所选执行方式：{reason}。",
        "UNKNOWN_PROFILE": "找不到该 ModelProfile；请刷新页面后重试。",
        "UNKNOWN_PROVIDER": "找不到该 Provider；请先修复或重新选择引用。",
        "PROFILE_IN_USE": "该 ModelProfile 仍被默认值、阶段路由或 embedding 引用，不能删除。",
        "PROVIDER_IN_USE": "该 Provider 仍被 ModelProfile 使用，不能删除。",
        "INVALID_STRATEGY": "执行方式无效；请选择同步或 Gemini Batch。",
        "INVALID_CREDENTIAL_KIND": "凭据引用类型无效；请重新选择。",
        "UNKNOWN_CAPABILITY_OVERRIDE": "包含不支持的能力覆盖项；请重置该覆盖。",
        "MODEL_ROUTING_INVALID": "model_routing 校验失败；请先修复校验问题。",
    },
}

MODEL_MIGRATION_COPY = {
    "preview_title": "预览模型配置迁移",
    "confirm": "确认迁移",
    "file": "配置文件：{path}",
    "legacy_models": "保留的旧入口：同步 {sync_model} / Gemini Batch {batch_model}",
    "default": "迁移后的默认模型：{model}（{strategy}）",
    "routes_title": "按{strategy}入口查看迁移后的阶段路由",
    "route": "{stage}：{model}（{strategy}）",
    "confirm_hint": "确认后保存新模型配置，并备份原文件。",
    "dirty": "请先保存或重新加载设置，再预览已保存的模型配置。",
    "context_changed": "项目、当前任务或编辑状态已变化，请重新预览。",
    "already_current": "此配置已使用新版模型设置。",
    "refused_title": "模型配置迁移未完成",
    "success_title": "模型配置已迁移",
    "success": (
        "已添加模型路由配置，保留原有 Sync 和 Batch 入口及阶段路由。\n"
        "当前翻译方案：{model}（{strategy}）\n\n"
        "原配置备份：{backup}\n迁移报告：{report}\n\n"
        "回滚命令（{shell}）\n{command}"
    ),
    "refresh_failed": "配置已迁移，请点击「重新加载」刷新界面。",
}

TRANSLATION_WORKFLOW_STEP_COPY = {
    "build": ("正在准备翻译内容", "正在扫描待翻译文本并准备待提交内容。"),
    "submit": ("正在提交翻译任务", "正在上传请求文件并创建云端批量任务。"),
    "resume-submit": ("正在继续提交翻译任务", "正在使用已上传的请求创建云端批量任务。"),
    "inspect": ("正在读取批量任务", "正在读取 CLI 给出的下一步。"),
    "recover-submit": ("正在恢复提交状态", "正在从提交日志恢复远端批量任务信息。"),
    "status": ("正在刷新任务状态", "正在查询云端任务处理状态。"),
    "download": ("正在获取翻译结果", "任务已完成，正在下载结果文件。"),
    "check": ("正在检查翻译结果", "正在校验结果是否可以进入写回前预览。"),
    "merge-retry": ("正在合并补译结果", "正在把补译结果合并回父翻译包。"),
    "check-parent": ("正在重新检查父任务", "补译结果已合并，正在重新校验父翻译包。"),
}

TRANSLATION_WORKFLOW_COPY = {
    "anomaly_heading": "翻译流程状态异常",
    "anomaly_message": "没有正在等待完成的步骤。",
    "failed_heading": "翻译流程中断",
    "step_failed_fallback": "{step_heading}没有正常完成，请查看下方原始输出。",
    "max_cost_blocked_message": (
        "提交被成本上限拦截。请在高级设置中提高「提交成本上限」，"
        "或先拆分任务包以降低单次提交成本。"
    ),
    "max_cost_blocked_fact": "建议：检查高级设置中的提交成本上限，或先运行 split 拆包。",
    "uncertain_submit_fact": (
        "建议：在诊断与运行日志运行 recover-submit，或按提示使用 --resume / --force。"
    ),
    "quota_blocked_message": (
        "提交云端任务时命中配额或资源限制。当前批量包可能过大，"
        "建议先运行拆包，把当前任务拆成小包后再继续提交。"
    ),
    "quota_blocked_fact": "建议：先运行 split 拆包，再继续最新任务。",
    "split_command_fact": "拆包命令：{command}",
    "no_work_heading": "没有待翻译内容",
    "no_work_message": "当前项目没有需要翻译的待译文本。",
    "build_failed_heading": "无法完成翻译任务准备",
    "build_failed_message": "翻译任务准备未完成，请查看诊断与运行日志。",
    "query_succeeded_heading": "云端任务已完成",
    "query_succeeded_message": "查询结果：云端批量任务已完成。请点击「继续翻译」执行后续步骤。",
    "terminal_failed_heading": "批量任务没有成功完成",
    "terminal_failed_message": "当前状态为 {state_label}，请查看原始输出后重试或重新生成任务。",
    "waiting_heading": "批量任务仍在处理",
    "waiting_message": "稍后可以继续刷新最新任务状态；任务成功后再下载并检查结果。",
    "unknown_state": "未知",
    "check_result_fact": "检查结果：{label}",
    "check_warnings_heading": "翻译结果可写回，但有质量报警",
    "check_warnings_message": (
        "检查结果为可写回，但发现需要人工关注的质量问题。"
        "可先写回，再按规则、文件或严重程度筛选报警并处理。"
    ),
    "check_ready_heading": "翻译结果检查通过",
    "check_ready_message": "检查结果为可写回，可以进入写回前确认。",
    "check_blocked_retry_heading": "补译结果仍需处理",
    "check_blocked_heading": "翻译结果需要处理",
    "check_blocked_message": (
        "检查结果为 {check_label}，普通流程不应写回；"
        "请先查看问题并重试或修复。"
    ),
    "check_blocked_retry_message": (
        "补译包检查结果为 {check_label}，暂不能合并回父任务；"
        "请先查看问题清单，必要时继续补译或人工处理。"
    ),
    "done_heading": "翻译流程完成",
    "done_message": "当前翻译任务流程已完成。",
}

SYNC_TRANSLATION_STEP_COPY = {
    "sync-start": (
        "正在启动同步翻译",
        "正在构建冻结翻译计划并创建可恢复的同步运行。",
    ),
    "sync-status": (
        "正在查询同步任务状态",
        "正在读取同步任务的进度与下一步动作，不会调用模型。",
    ),
    "sync-resume": (
        "正在继续同步翻译",
        "正在从已持久化的进度恢复；已提交的请求不会重复发送。",
    ),
    "sync-pause": ("正在请求暂停", "停止新派发并等待在途回执。"),
    "sync-cancel": (
        "正在取消同步任务",
        "正在请求停止后续调度；已经成功的结果仍会保留在运行记录中。",
    ),
    "sync-derive": (
        "正在复用结果新建同步任务",
        "正在基于已有成功结果创建可继续的新任务。",
    ),
    "check": (
        "正在检查同步翻译结果",
        "正在离线检查翻译结果或确认待恢复的历史库更新。",
    ),
    "apply": (
        "正在写回同步翻译预览",
        "正在复核源快照与预览绑定，然后原子写回项目脚本。",
    ),
}

RETRY_FOLLOWUP_COPY = {
    "cannot_continue_title": "无法继续补译",
    "no_pending_steps": "补译流程暂无后续步骤；可查看诊断与运行日志的任务上下文确认状态。",
    "log_heading_prefix": "正在补译",
}

SPLIT_DIALOG_COPY = {
    "title": "拆分翻译包",
    "hint": (
        "将把当前翻译包拆成多个子包。拆分后 RAG 记忆库为静态快照，"
        "各子包需分别 submit，不会自动提交。"
    ),
    "max_chunks_label": "每包最大块数 (--max-chunks)",
    "max_items_label": "每包最大条目 (--max-items)",
    "unlimited": "不限制",
    "display_prefix_label": "显示名前缀 (--display-name-prefix)",
    "display_prefix_placeholder": "留空则沿用源包显示名",
    "cancel": "取消",
    "confirm": "开始拆分",
}

BATCH_WRITEBACK_DIALOG_COPY = {
    "unsupported_title": "当前模式不支持",
    "recheck_unsupported": "「重新检查」仅适用于批量翻译。",
    "recheck_unavailable_title": "无法重新检查",
    "recheck_no_manifest": "没有可检查的任务记录。",
    "recheck_not_ready": "请先完成翻译并下载结果，再重新检查。",
    "recheck_running_heading": "正在重新检查",
    "recheck_running_message": "正在校验翻译结果是否可以写回；完成后这里会更新写回摘要。",
    "recheck_log_prefix": "正在重新检查",
    "apply_unsupported": "「写回翻译」仅适用于批量翻译。",
    "apply_no_manifest_title": "无法写回",
    "apply_no_manifest": "没有可写回的任务；请先完成结果检查。",
    "apply_blocked_title": "当前不能写回",
    "apply_blocked_fallback": "只有检查结果为可写回时才允许写回。",
    "apply_confirm_intro": "即将把翻译写回游戏脚本。",
    "apply_confirm_backup": "写回前请确认已在副本或备份上验证。",
    "apply_confirm_title": "确认写回翻译",
    "apply_confirm_yes": "确认写回",
    "apply_confirm_no": "取消",
    "apply_log_prefix": "正在写回",
}

BATCH_EXPORT_DIALOG_COPY = {
    "unknown_gate": "未知",
    "unsupported_title": "当前模式不支持",
    "export_unsupported": "导出或写回并导出仅适用于批量翻译。",
    "no_manifest_title": "无法导出",
    "no_manifest": "没有可导出的任务；请先完成结果检查。",
    "blocked_title": "当前不能导出或写回",
    "blocked_fallback": "只有检查结果为可写回时才允许写回并导出；仅导出也使用同一门禁。",
    "unreadable_title": "无法读取任务",
    "unreadable_manifest": "任务记录读取失败，请重新检查任务。",
    "export_only_confirm_title": "确认仅导出",
    "export_only_confirm_body": (
        "即将导出本次实际发生字节变化的完整文件，不修改游戏脚本或翻译进度。\n\n"
        "导出目录：{export_root}"
    ),
    "apply_export_confirm_title": "确认写回并导出",
    "apply_export_confirm_body": (
        "即将把翻译写回游戏脚本，并导出同一份渲染结果。\n"
        "写回前请确认已在副本或备份上验证。\n\n"
        "导出目录：{export_root}"
    ),
    "confirm_yes": "继续",
    "confirm_no": "取消",
    "invalid_args_title": "导出参数无效",
    "log_prefix": "正在导出/写回",
}

SYNC_ACTION_DIALOG_COPY = {
    "unsupported_title": "当前模式不支持",
    "switch_to_sync": "请先切换到同步翻译。",
    "running_title": "任务运行中",
    "stop_or_wait": "请先停止或等待当前任务结束。",
    "derive_unavailable_title": "没有可复用结果的运行",
    "derive_unavailable_body": "当前没有包含可复用结果的同步运行。",
    "derive_log_heading": "正在复用结果新建同步任务：{run_id}",
    "apply_unavailable_title": "无法写回",
    "apply_unavailable_body": "请先完成同步运行并通过检查，生成绑定预览。",
    "apply_confirm_title": "确认写回同步翻译",
    "apply_confirm_yes": "确认写回",
    "apply_confirm_no": "取消",
    "apply_confirm_body": (
        "即将重新校验源快照、检查绑定与预览制品，然后修改项目脚本。\n\n"
        "运行 ID：{run_id}\n\n"
        "如果脚本、结果或检查制品在预览后发生变化，写回会自动拒绝。是否继续？"
    ),
    "apply_log_heading": "正在写回同步翻译预览",
    "resume_no_project_title": "请先选择项目",
    "resume_no_project_body": "请先选择游戏的 work 目录。",
    "resume_requires_doctor_title": "请先运行环境检查",
    "resume_requires_doctor_body": (
        "继续同步任务会重新校验项目与源文件；"
        "请先完成环境检查并处理阻塞项。"
    ),
    "resume_blocked_by_litellm_title": "LiteLLM 正在安装",
    "resume_blocked_by_litellm_body": "请等待 LiteLLM 后台安装完成后再继续同步任务。",
    "resume_log_heading": "正在查询 / 继续同步任务",
    "cancel_unavailable_title": "没有可取消的任务",
    "cancel_unavailable_body": "当前没有正在运行的同步任务，或任务已经结束。",
    "cancel_requires_stop_title": "请先停止本机任务",
    "cancel_requires_stop_body": "取消运行不会中断本机进程；请先点击「停止」，再执行「取消任务」。",
    "cancel_confirm_title": "确认取消同步任务",
    "cancel_confirm_body": (
        "将请求执行器停止后续调度，运行 ID：{run_id}。\n\n"
        "已经完成的结果仍会保留；取消不会回滚已写回内容，"
        "也不会自动重试结果未知的请求。是否继续？"
    ),
    "cancel_confirm_yes": "确认取消",
    "cancel_confirm_no": "返回",
    "cancel_log_heading": "正在取消同步任务",
}

REVISION_WRITEBACK_DIALOG_COPY = {
    "unsupported_title": "当前模式不支持",
    "unsupported_body": "「写回订正」仅适用于订正相关模式。",
    "blocked_title": "当前不能写回订正",
    "blocked_fallback": "请先完成订正预览并确认有可写回项。",
    "confirm_intro": "即将把订正写回游戏脚本。",
    "confirm_backup": "订正会修改现有译文行；写回前请确认已在副本或备份上验证。",
    "confirm_title": "确认写回订正",
    "confirm_yes": "确认写回",
    "confirm_no": "取消",
    "no_manifest_title": "无法写回订正",
    "no_manifest": "没有可写回的订正任务记录。",
    "running_heading": "正在写回订正",
    "running_message": "正在写回订正；完成后这里会显示写回摘要。",
    "log_prefix": "正在写回订正",
}

SETTINGS_SAVE_COPY = {
    "save_blocked_title": "无法保存",
    "advanced_invalid_status": "高级设置有无效字段，未保存。",
    "rollback_failed_log": "全局设置回滚失败，请检查 translator_config.json：{error}",
    "project_context_saved_log": "当前项目上下文开关已保存：{path}",
    "sync_game_root_partial_status": "设置已保存，但同步项目目录到工作台失败。",
    "saved_log": (
        "设置已成功保存（全局项 → translator_config.json；"
        "RAG/原文索引/项目分析开关 → 当前项目 project_context_settings.json）。"
    ),
    "model_refresh_failed_log": "保存后刷新模型列表失败：{error}",
    "saved_toast": "设置已成功保存",
    "toast_failed_log": "提示通知显示失败：{error}",
    "save_failed_title": "保存设置失败",
    "save_failed_log": "保存设置失败：{error}",
    "no_project_title": "未选择项目",
    "no_project_body": "请先选择游戏的 work 目录。",
    "sync_game_root_failed_title": "同步项目目录失败",
    "sync_game_root_failed_log": "同步设置页 game_root 到当前窗口状态失败: {error}",
}

PROGRESS_DISPLAY_COPY = {
    "status_labels": {
        "idle": "尚未开始",
        "preparing": "正在准备",
        "running": "运行中",
        "waiting": "等待响应",
        "stopping": "正在停止",
        "paused_resumable": "已停止（可恢复）",
        "completed": "全部完成",
        "partial": "部分完成",
        "failed": "失败",
        "stale": "材料已变化",
    },
    "default_busy_label": "正在处理…",
    "unknown_value": "未知",
    "scanning_unknown_total": "正在统计，已发现 {count}{unit}",
    "stage_prefix": "阶段 {index}/{total}",
    "waiting_prefix": "等待中：{detail}",
    "current_item_prefix": "当前事项：{item}",
    "next_action_prefix": "下一步：{hint}",
    "eta_separator": " · ",
    "stopping_suffix": "正在停止",
    "stopping_label": "正在停止…",
    "durable_items_label": "已接受条目",
    "durable_requests_label": "已完成请求",
    "durable_unresolved_label": "未解决条目",
    "durable_retryable_failed_label": "可重试失败请求",
    "durable_terminal_failed_label": "无法解决请求",
    "durable_effective_progress_label": "有效进度",
    "bootstrap_rag_stopping_heading": "正在停止记忆库预建",
    "bootstrap_source_index_stopping_heading": "正在停止原文索引预建",
    "install_font_running": "正在后台下载并校验推荐字体…",
    "install_font_stopping": "正在停止推荐字体下载…",
    "install_relation_analyzer_running": "正在后台安装关系分析器…",
    "install_litellm_running": "正在后台安装 LiteLLM…",
    "install_litellm_updating": "正在后台更新 LiteLLM…",
    "sdk_preparing": "正在准备下载推荐 SDK…",
    "sdk_download_stage": "下载 SDK",
    "sdk_extract_stage": "解压安装",
    "sdk_stopping": "正在停止 SDK 安装…",
    "registry_refresh_preparing": "准备刷新…",
    "registry_refresh_stage": "刷新项目",
    "registry_ingest_preparing": "准备导入…",
    "registry_ingest_stage": "导入项目",
    "registry_stopping": "正在停止…",
    "project_analysis_preparing": "正在准备项目分析…",
    "batch_remote_waiting_stage": "云端排队与处理",
    "batch_remote_waiting_detail": "正在等待远端批量任务完成",
    "batch_remote_waiting_next": "稍后刷新云端状态",
    "sync_plan_stage_loading": "加载索引",
    "sync_plan_stage_querying": "查询向量",
    "sync_plan_stage_retrieving": "检索上下文",
    "sync_plan_stage_freezing": "冻结计划",
    "sync_plan_stage_frozen": "计划已冻结",
}

TASK_NOTICE_COPY = {
    "sync_translation_persistence": (
        "同步任务在本地自动保存进度：关闭或停止本机进程不会丢失进度，"
        "可用「继续 / 查看最新任务」恢复；只有「取消任务」才会停止后续调度。"
        "生成预览阶段不会修改项目脚本，检查通过并确认后才写回。"
    ),
}

INFO_BAR_COPY = {
    "close_accessible_name": "关闭提示",
    "close_tooltip": "关闭提示",
}

WRITEBACK_SUMMARY_COPY = {
    "impact": "将影响 {files} 个文件，约 {lines} 处译文行",
    "details": "写回详情",
    "scroll_hint": "按方向键或 Page Up、Page Down 滚动查看，按 Tab 移到下一项。",
}

WRITEBACK_INFO_BAR_COPY = {
    "allow_title": "检查通过，可以写回",
    "allow_body": "最近一次检查满足写回条件；写回前请确认已备份项目。",
    "allow_with_warnings_title": "检查通过，但存在质量报警",
    "allow_with_warnings_body": (
        "发现 {count} 条译文质量报警。质量报警默认不阻止写回，"
        "可先查看报警详情或直接写回。"
    ),
    "allow_with_warnings_body_unknown": (
        "最近一次检查存在需要人工关注的质量报警。质量报警默认不阻止写回，"
        "可先查看报警详情或直接写回。"
    ),
    "view_quality_action": "查看质量报警",
    "stale_title": "检查结果已过期，需重新检查",
    "quality_blocker_title": "质量规则阻断写回",
    "blocked_title": "当前不能写回",
    "recheck_prompt": "请处理原因后点击「重新检查」。",
    "recheck_action": "重新检查",
}

ISOLATED_PROJECT_RUN_COPY = {
    "run_config": "项目隔离运行配置（只读预览）",
    "preflight": "单项目隔离预检（不改全局配置）",
    "doctor": "按运行配置执行隔离检查（不写回）",
}

QUEUE_MANAGEMENT_COPY = {
    "create": "后台队列·创建任务（不写回）",
    "prepare": "后台队列·单项目隔离预处理（不写回）",
    "translate": "后台队列·单项目耐久同步翻译（需目标模板，不写回）",
    "check": "后台队列·单项目绑定运行检查（不写回）",
    "start": "后台队列·启动后台 Worker",
    "status": "后台队列·查看任务状态",
    "pause": "后台队列·暂停任务",
    "resume": "后台队列·恢复任务",
    "stop": "后台队列·停止任务",
    "reorder": "后台队列·调整待运行顺序",
    "skip": "后台队列·跳过项目",
    "retry": "后台队列·重试未完成阶段",
}

QUEUE_CREATE_COPY = {
    "title": "创建后台队列任务",
    "no_writeback_banner": (
        "后台队列不会自动写回游戏脚本，也不会提供 apply / work-apply 入口。"
    ),
    "mode_label": "执行模式",
    "model_label": "模型 / Profile（可选）",
    "budget_label": "预算上限（USD，可选）",
    "budget_placeholder": "例如 5.0，留空不限。已发送请求可能超支",
    "start_immediately": "创建后立即启动后台 Worker",
    "submit": "创建任务",
    "invalid_budget": "预算上限必须是大于 0 的有限数值（或留空）。",
    "missing_bound_run_id": "仅检查模式要求每个项目填写明确的 durable Sync run_id（不能留空，也不能为 latest）。",
    "no_projects": "没有可加入队列的 Ren'Py 项目。",
}

QUEUE_TASK_CENTER_COPY = {
    "title": "任务中心",
    "no_writeback_banner": (
        "后台队列仅执行预处理、隔离翻译与离线检查，不包含任何写回（apply / work-apply）入口。"
        "切换当前游戏不会影响后台队列运行。"
    ),
    "empty_state": "暂无后台队列任务。可在「设置 → 项目列表」选择 Ren'Py 项目后点击「加入后台队列…」。",
    "refresh": "刷新",
    "new_from_projects": "去项目列表新建…",
    "summary_group": "任务汇总",
    "items_group": "队列项目",
    "stages_group": "阶段明细",
    "logs_group": "最近日志",
    "actual_cost_label": "已发生费用",
    "estimated_cost_label": "预估费用",
    "budget_label": "预算上限",
    "reserved_cost_label": "在途预留",
    "remaining_budget_label": "剩余预算",
    "category_breakdown_label": "分项账本",
    "unknown_retry_title": "确认重试结果未知的项目",
    "unknown_retry_body": (
        "所选项目存在尚未确认的「结果未知（outcome_unknown）」请求证据。"
        "供应商可能已计费，继续重试可能产生重复费用。确认保留原证据并继续重试吗？"
    ),
}
