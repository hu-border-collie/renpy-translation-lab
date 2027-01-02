# 代码路径索引

本文列出维护当前配置、模型路由、执行、写回和 GUI 页面时需要核对的主要入口。它是调用链
索引，不替代模块 docstring、测试或用户手册。源码与测试路径已按 2026-10-24 的
`main@b5a3f14` 核对，目录分层见[架构概览](architecture.md)，测试运行见[测试目录](../tests/README.md)。

上下文预建失败诊断：`context_engine/embedding_diagnostics.py` 提取有界白名单异常事实，
`embedding_adapters.py` 包装 SDK 异常前保留这些事实，`embedding_runtime.py` 提供公共诊断。
`execution/mv_preprocessing.py` 附加失败阶段、批次与耗时；`gemini_translate_batch.py` 的
两种 bootstrap 摘要和 `gui_qt/reports/bootstrap_report.py` 消费相同字段。
回归入口为 `tests.context_engine.test_embedding_diagnostics`、
`tests.execution.test_mv_preprocessing` 与 `tests.gui.reports.test_gui_bootstrap_report`。

## `translator_config.json`

- `translator_runtime.py`
  - `load_translator_settings()`：项目路径、prepare、Sync 与上下文配置。
  - `load_config()`：`api_keys.json`、环境变量和兼容模型/吞吐字段。
  - `load_runtime_config()`：长生命周期宿主使用的 defaults → credentials → project config
    聚合入口。
- `gui_qt/project_state.py`
  - `ProjectState.load_translator_config()`：GUI 原始 JSON object 读取。
  - `ProjectState.save_translator_config()`：路径规范化后写回；保存者需传入已保留未知字段的对象。
  - `ProjectState.set_game_root()` / `set_workspace_root()`：项目/工作区切换的即时持久化入口。
- `foundation/config_store.py`：`read_json_object()` / `write_json_object()`，共用写锁与原子替换；
  GUI 配置、`api_keys.json` 和模型配置迁移都经这里。
- `gui_qt/settings/settings_schema.py`
  - `SettingField` / `ADVANCED_SETTING_FIELDS`：高级字段定义。
  - `read_advanced_settings()` / `validate_advanced_settings()` / `apply_advanced_settings()`：
    高级字段读取、验证与合并。
- `foundation/project_context_settings.py`
  - `load_project_context_settings()` / `save_project_context_settings()`：当前项目
    `<work>/project_context_settings.json`。
  - `read_batch_context_flags()`：项目级覆盖优先、全局默认兜底。
- `gui_qt/app.py`
  - `_load_config_to_ui()`：当前 Settings 多页面加载协调。
  - `_current_config_ui_snapshot()`：dirty baseline 的扁平快照。
  - `_on_save_config()`：保存入口（ensure pages / flush LiteLLM / coordinator.save 或 widget collect）。
  - `_persist_collected_settings()`：调用 Qt-free apply 后执行两文件写盘与回滚。

## 模型与供应商

- `providers/litellm_provider_config.py`
  - 自定义 Provider ID、URL、环境变量、catalog 与 keyring 约定。
- `providers/model_profile.py`
  - `build_profile_registry()`：旧 `sync.*` / `batch.*` 到内部 profile slot 的只读适配。
  - `resolve_routing_plan()`：冻结 ModelRoutingPlan 和阶段路由。
  - `validate_routing_plan()`：能力、策略和凭据引用检查。
  - `build_sync_backend()`：从已解析 profile 构造实际 Sync adapter。
- `providers/model_routing_config.py`
  - `validate_model_routing_section()`：#348 schema-v1 纯验证器。
  - `LEGACY_FIELD_MAPPINGS` / `legacy_fields_present()`：P1 migrator 的冻结输入清单。
- `providers/model_routing_reader.py`
  - `runtime_settings_view()` / `read_routing_plan()`：P2 生产兼容读取；新任务使用 v1，旧配置保持原读取，已有任务优先冻结路由。
- `providers/sync_model_backend.py` / `providers/litellm_sync_backend.py`：Sync 请求适配与模型目录解析。

## TranslationPlan 与任务执行

- `quality_review/translation_plan.py`：计划构造、序列化、fingerprint 和 source/context/model 快照。
- `translator_runtime.py`：生产 Sync plan/build 与 backend 接线。
- `gemini_translate_batch.py`：Batch build/submit/status/download/check/apply 与阶段请求入口。
- `execution/sync_run_service.py`：CLI `sync-start` 等命令使用的耐久 Sync start/resume/status/cancel/derive 服务。
- `execution/sync_derive_reuse.py`：`sync-derive --preview`、五层兼容性分析、冻结检索层恢复与多跳复用追溯核心（CLI、GUI、预算与服务共用）；回归见 `tests.execution.test_sync_derive_reuse`。
- `execution/sync_run_budget.py`：耐久 Sync（Ren'Py / MV / SugarCube 直启、`sync-derive`、队列、预检与 GUI）共用的运行预算解析、历史延迟估算、复用统计与阻断/分段判定。
- `execution/preflight_service.py`：#761 首个切片抽出的共享只读翻译预检应用服务（零 CLI / `translator_runtime` 依赖），提供 `PreflightRequest` / `PreflightContextSnapshot` / `PreflightResult` / `PreflightError`、`summarize_preflight_coverage()`、`summarize_preflight_quality()`、`evaluate_durable_sync_budget()` 与 `run_translate_preflight()`；CLI `translate-preflight` 与队列 `queue_prepare.run_isolated_renpy_preflight()` 共用同一判定路径。回归见 `tests.execution.test_preflight_service`。
- `gui_qt/workflows/sync_translation_workflow.py` → `gemini_translate_batch.py sync-*`：当前 GUI Sync
  入口；步骤状态机只消费 schema-v1 envelope，运行/恢复/取消均经 #347 服务。
- `execution/sync_run_contracts.py`：状态、退出码、错误码和合法转换。
- `execution/sync_run_store.py`：SQLite/WAL 持久层；产品 UI 不应直接读取。

## Engine adapter 与写回

- `engine_adapters/`：项目发现、候选、coverage、occurrence、relocation、
  validation、声明式 writeback plan。
- `engine_adapters/rpgmaker_mv.py`：#570 的 MV 叙事共享核心、显式 core / 插件窗口、
  独立源 / 目标快照和 102 / 402 联动计划；`rpgmaker_mv_controls.py` 提供严格控制码规则。
  原创材料与回归见 `tests/fixtures/rpgmaker_mv_narrative/` 和
  `tests/engine_adapters/test_rpgmaker_mv.py`。
  `engine_adapters/rpgmaker_mv_fields.py` 管理显式系统术语／地图显示名路径与角色；
  `tests/engine_adapters/test_mv_display_fields.py`、`tests/execution/test_mv_display_sync.py`
  及 `tests/fixtures/rpgmaker_mv_display/` 验证提取、参数保护和同一耐久事务链路。
- `engine_adapters/project_config.py`：目录标记识别、缺省引擎／MV 内容根解析、显式选择、支持窗口读取（拒绝待审阅草稿与报告直接充当批准文件）与产品入口限制。
- `engine_adapters/mv_compatibility.py`：#756 的只读静态 MV 兼容性调查、六个核心脚本与插件（含禁用项）元数据／冲突／MV-MZ 混用检查、与旧批准窗口的差异对比及待审阅草稿安全导出；CLI `mv-compatibility`、`doctor` 与 `MvProjectSetupDialog` 共用同一逻辑。原创夹具与回归见 `tests/support/mv_compatibility_fixtures.py`、`tests/engine_adapters/test_mv_compatibility.py` 与 `tests/cli/test_mv_compatibility_cli.py`。
- `engine_adapters/project_setup.py`：CLI / GUI 共用的准备缺项、原始源建议及保留范围的配置编辑；
  `gui_qt/dialogs/mv_project_setup_dialog.py` 提供浏览表单及只读兼容性调查／导出入口，保存后由 doctor 检查材料和覆盖审阅。
- `engine_adapters/mv_scope.py`：可选的 MV 精确位置清单，校验文件／原文字串摘要与类型化路径；只缩小请求范围，不隐藏完整材料的覆盖阻断。
- `execution/mv_sync.py`：MV 完整材料审计、独立 review 绑定、耐久 Sync 源／目标身份、
  occurrence 到共享结果与 schema 2 plan 的桥接；产品回归见 `tests/execution/test_mv_durable_sync.py`，
  操作与真实验收边界见 [MV Sync](rpgmaker_mv_sync.md)。
- `execution/sugarcube_sync.py`：将 SugarCube 场景预览冻结为 TranslationPlan 和耐久 Sync 请求，
  从父请求派生定点重试并校验内存 HTML 预览。模拟模型回归见 `tests/execution/test_sugarcube_sync.py`。
- `execution/sugarcube_product.py`：绑定项目路径与覆盖审阅，检查结果及质量规则，生成 HTML 预览并原子写出独立译版。
  CLI 回归见 `tests/execution/test_sugarcube_product.py`，操作见 [SugarCube 同步流程](sync_workflow.md#sugarcube-单文件-html)。
- `execution/mv_batch.py`：将同一 MV occurrence 接入 Batch job，保留完整材料身份；共享 JSON plan／writer，
  同事务保存写回凭据，限定前序拆包的已检查输出，并恢复写后进度／导航。
  离线 Provider、控制码／镜像、补译、拆包、漂移和事务回归见 `tests/execution/test_mv_batch.py`。
- `execution/mv_preprocessing.py`：MV 关键词真实位置、source-only 记录、独立审阅历史输入、
  准备状态和受控检索；复用 `context_engine/rag_memory.py` 的两种 store、写 session、
  `advanced_context.py` 排名及共享 ContextAssembler，不扫描 Ren'Py JSON 或推断目标批准。
  `foundation/source_location.py` 在 prompt／报告中展示类型化 JSON 路径。
  回归见 `tests/execution/test_mv_preprocessing.py`、
  `tests/context_engine/test_store_write_session.py`、`tests/gui/application/test_gui_mv_sync.py`。
- `quality_review/translation_core.py`：共享 TranslationUnit/ModelResult/WritebackAction 与结果规范化。
- Batch 与 durable Sync 的 check/preview/apply 测试是写回安全事实；新增入口必须复用，
  不得仅凭模型任务完成状态授权写回。
- `execution/batch_export.py`：P1 `export_only` 与 P2 `apply_and_export` 的导出路径/回执/事务核心；
  P2 把 workspace payload、export payload 与 `apply_export_record.json` 放进同一个
  `atomic_io.atomic_write_many_bytes` journal，receipt 的 pending 状态计划由
  `gemini_translate_batch.py` 幂等补记 progress/RAG/latest/manifest。
- `execution/project_run_config.py`：#717 隔离项目运行配置、Ren'Py 布局与快照校验、
  凭据引用提取、内联密钥拒绝及独立子进程 runner；回归见
  `tests/execution/test_project_run_config.py` 与 `tests/cli/test_project_run_config_cli.py`。
- `execution/queue_contracts.py`、`execution/queue_store.py`、`execution/queue_worker.py`：#718
  SQLite WAL 持久化队列、互斥租约、后台 Worker、崩溃/在途子进程恢复与 `QueueService`；
  回归见 `tests/execution/test_queue_store.py`、`tests/execution/test_queue_worker.py` 与
  `tests/cli/test_queue_cli.py`。
- `execution/queue_prepare.py`：#719 批量预处理、内置受信任解包、手动译文模板保护（`isolate`/`block`）、
  离线/计费上下文步骤区分、重复运行产物复用（`prepare_receipt.json`）与翻译就绪判断；
  回归见 `tests/execution/test_queue_prepare.py`。
- `execution/queue_execution.py`：#720 串行 Durable Sync 执行（`queue-translate`）、断点续跑与崩溃恢复核对、
  显式绑定运行检查（`queue-check`，禁止 `latest`）及三段式报告（有效译文/检查结论/质量告警）；
  回归见 `tests/execution/test_queue_execution.py`。
- `foundation/atomic_io.py`：多文件 prepared/committed journal、strict target guard（事务外修改
  fail closed）、expected preimage 与 post-commit validator；P1/P2 之外的 apply/revision
  也继续复用同一恢复内核。

## GUI 工作台与 Settings

- `gui_qt/app.py`：应用壳、导航、Settings 总协调和遗留 glue。
- `gui_qt/command_dispatch.py`：`CommandKind` / `CommandDispatcher` / `CommandOutputBuffer`，
  统一 `MainWindow` 的 CLI 命令分发、进度刷新、错误路由与输出缓冲。
- `gui_qt/task_controllers.py`：`TaskControllerRegistry` 与 5 个按工作模式划分的
  `TaskController`（Batch / Sync / Keyword / Revision / Bootstrap），各自持有会话、
  缓冲与项目级运行态，`MainWindow._switch_game_root()` 通过 `reset_all_projects()` 统一重置。
- `gui_qt/task_state.py`：`TaskState` / `ShortcutStates`，集中持有全局任务运行槽、
  活动 `CommandKind` 与各任务/设置/写回提示动作的显式使能态，替代从控件
  `.isEnabled()` 反推状态，并在 `_switch_game_root()` 时重置项目级动作状态。
- `gui_qt/workbench/`：真实工作台页面及页面 contract 的参考实现
  （`gui_qt/workbench/page_contract.py` / `gui_qt/workbench/coordinator.py`）；
  页面向宿主暴露语义化方法（如 `apply_action_icons`、`set_stop_label`、
  `set_engine_chrome`、`is_showing_empty_state`、`connect_proposal_ready`、
  `status_summary_texts`），`MainWindow` 不再持有页面内部控件别名或直接操作其子控件。
- `gui_qt/workflows/*_workflow.py`：GUI 动作到 CLI/服务调用的包装。
- `gui_qt/diagnostics_context.py`：CLI 命令参考与诊断入口。
- `gui_qt/user_copy.py`：共享用户文案；新增产品能力须同步。
- `gui_qt/reports/readiness_display.py`：doctor / preflight 结果的纯呈现投影（不扫描、不判断业务门禁）；
  `gui_qt/app.py` 的 `_readiness_project_identity` / `_readiness_task_identity` / `_sync_readiness_display`
  绑定已保存设置与操作代次，`gui_qt/workbench/translation_page.py` 显示两个翻译页的摘要。
- `gui_qt/settings/page_contract.py`：`SettingsPage` Protocol、`SettingsIssue`、`SettingsPageActions`。
- `gui_qt/settings/registry.py`：`SettingsPageSpec` / `SettingsPageRegistry` / `build_default_registry`；
  11 个分类的页面身份、唯一配置键所有权与 lazy 属性映射的唯一来源。
- `gui_qt/settings/coordinator.py`：`SettingsCoordinator` 的 `ensure_page` / `activate` / `load` /
  `collect` / `validate` / `reset` / `focus_issue` / `set_task_running`（记录并在建页时补发） /
  `set_baseline` / `is_dirty` / `leave_guard_prompt` / `save`（经 host `persist`）；不依赖 Qt。
- `gui_qt/settings/leave_guard.py`：未保存离开保护文案。
- `gui_qt/settings/save_apply.py`：`apply_collected_settings` 把 collect() 快照应用到原始 JSON 对象；
  extras 由宿主注入，写盘仍走 `MainWindow._persist_collected_settings`。
- `gui_qt/settings/litellm_page.py`：Phase C 迁出的 LiteLLM `SettingsPage`；局部 worker 复用
  #297 的取消、operation identity、retired ownership 与 shutdown 合同。
- `gui_qt/settings/page_chrome.py`：迁移页共用 chrome。
- `gui_qt/settings/models_page.py`：Phase D 迁出的「模型」`SettingsPage`；无局部 worker，目录
  extras 由宿主注入，保存仍走 `MainWindow._on_save_config`。
- #528：LiteLLM / Models 内部状态不再转发到 `MainWindow`；目录/版本/连接事件由页面直接处理。
  `_settings_save_extras()` 读取页面修改标志，`_owned_background_threads()` 读取页面 warmup worker；
  `_litellm_provider_registry()` 为密钥页提供已加载页面编辑值或未加载时的保存配置。
  宿主剩余控件别名、安装/保存/关闭薄委托的实际用途见[架构说明](architecture.md#528-settings-内部兼容清理)。
- `gui_qt/settings/field_widgets.py`：基础 SettingField 控件工厂。
- `gui_qt/settings/project_page.py`：Phase D 迁出的「项目」`SettingsPage`；SDK 浏览/查找/下载
  仍由宿主对话框与 `SdkInstallWorker` 执行。
- `gui_qt/settings/context_page.py`：Phase D 迁出的「上下文」`SettingsPage`；保存仍走
  `MainWindow._on_save_config`。
- `gui_qt/settings/advanced_page.py`：Phase D 迁出的「高级」`SettingsPage`；Gemini 目录扩展与
  模型轮换清单由页面持有，保存与 `validate_advanced_settings` 仍走 `MainWindow._on_save_config`。
- `gui_qt/settings/gemini_catalog_widgets.py`：Gemini 目录 extras 与轮换 checklist 控件。
- `gui_qt/settings/appearance_page.py`：Phase D 迁出的「外观」`SettingsPage`；主题预览 `persist=False`，
  字体下载仍走宿主 `FontInstallWorker`，保存仍走 `MainWindow._on_save_config`。
- `gui_qt/settings/shortcuts_page.py`：Phase D 迁出的「快捷键」`SettingsPage`；只读目录，无配置字段。
- `gui_qt/settings/api_keys_page.py`：Phase D 迁出的「密钥」`SettingsPage`；对话框与 keyring 写入仍由宿主执行，无 translator_config 字段。
- `gui_qt/settings/extensions_page.py`：Phase D 迁出的「扩展」`SettingsPage`；关系分析器安装仍走宿主 `OptionalFeatureInstallController`，无 translator_config 字段。
- `gui_qt/settings/workspace_page.py`：Phase D 迁出的「项目列表」`SettingsPage`；嵌入 `GamesRegistryPanel`，刷新/导入 worker 仍在面板内，切换项目由宿主回调执行，并转发任务中心跳转回调。
- `execution/queue_policy.py`：#722 纯 Python 统一队列预算门禁、四类分项记账（正文 / 术语 / 分析 / Embedding）、暂停码、安全退避重试与 `outcome_unknown` 分类规则，以及 #761 预检切片新增的队列专属权限策略（`evaluate_queue_prepare_preflight()`、`evaluate_queue_translate_preflight()`）。
- `execution/queue_view_model.py`：#721 纯 Python（无 Qt 依赖）队列视图模型，统一 CLI `queue-status --output json` 与 GUI 任务中心的状态标签、六项分离指标、未知费用格式化（绝不显示为零）、暂停原因与分项账本汇总及可用操作计算。
- `gui_qt/dialogs/queue_create_dialog.py`：#721 创建后台队列任务对话框，支持四种模式、模型/Profile 覆盖、预处理选项、预算上限与 `check_only` 显式 `bound_run_id` 校验（无写回入口）。
- `gui_qt/widgets/queue_task_center.py`：#721 后台队列任务中心面板（零冷启动 SQLite I/O、按可见性轮询、独立于当前游戏切换、无写回入口）。
- Settings 页面/字段/异步任务现状与 Phase B 接入合同见
  [#202 Phase A 契约与现状基线](plans/issue-202-settings-page-contract.md)。

## 环境检查 doctor

- CLI：`gemini_translate_batch.py doctor`（只读，`--output json` 返回机器 envelope）
  → `legacy.load_translator_settings(persist_corrected_game_root=False)` → `load_glossary()` /
  `load_batch_settings()` → `collect_doctor_report()` → `print_doctor_report()`。
- 采集与建议：`gemini_translate_batch.py` 的 `collect_doctor_translation_progress()`、
  `collect_tl_doctor_counts()`、`collect_doctor_layout_context()` / `assess_doctor_layout_status()`、
  `collect_doctor_workflow_state()`、`collect_doctor_recommendations()` →
  `foundation/doctor_recommendations.py` 的稳定 code 与 `gui_qt/reports/doctor_report.py` 的用户摘要。
- GUI：`doctor_btn` / `Ctrl+D` → `MainWindow._on_doctor_button_clicked()` → `_on_run_doctor()` →
  `CliRunner` 执行 `doctor --output json --non-interactive --config-file <CONFIG.json>` →
  `_finish_doctor_command()` 从 stdout 信封读取报告 → `summarize_doctor_report()`。
  工作区总表对照由 `compare_registry_with_doctor_report()` 提供。
- 取消/身份：`_stop_doctor_command()` 和 `CliRunner` 非阻塞停止进程。项目切换时先丢弃当前检查结果的归属，
  完成时也会核对项目身份。检查期间仍可导航。
- 测试：`tests.gui.reports.test_gui_readiness_summary`、`tests.gui.reports.test_gui_doctor_report`、
  `tests.gui.application.test_gui_mv_sync`、`tests.foundation.test_doctor_recommendations`、
  `tests.cli.test_doctor_layout_status`、`tests.gui.reports.test_gui_games_registry_doctor_compare`。

## 字体字形覆盖 spike（#487）

- 只读核心：`foundation/font_coverage.py` 的 `load_font_face()` / `scan_font_references()` /
  `extract_translation_strings()` / `analyze_font_coverage()` / `format_report_markdown()`；
  只解析 `.rpy` 文本与 sfnt cmap，不启动 Ren'Py、不执行游戏 Python、不写项目。
- CLI：`scripts/font_coverage_report.py --game-root ... [--tl-dir ...] [--text-file ...]`
  `--output markdown|json`；路径边界限定在 `game_root` 内，越界字体引用标记 unknown。
- Fixture：`tests/fixtures/font_coverage_minimal/`（原创脚本/文本 + 可再分发 Noto 子集
  字体 + 损坏字体；许可证见 `game/fonts/README.md` / `LICENSE-OFL-1.1.txt`）。
- 测试：`tests.foundation.test_font_coverage`；合同与 doctor / preflight 接入建议见
  [Ren'Py 字体字形覆盖只读 spike](plans/renpy_font_coverage_spike.md)。

## Batch 翻译主路径

- CLI：`build` → `submit` → `status` → `download` → `check` → `apply`；辅助入口包括
  `estimate-cost`、`recover-submit`、`build-retry` / `merge-retry`、`quality-*`、`split` 相关命令。
  `check_results()` 写入 `last_check_summary` / `last_check_report_path` 与 writeback gate；
  `apply_results()` 先经 `require_safe_check_for_apply()` / `fail_apply_preflight()` 复核最近一次 check
  的 writeback gate，再重新校验 source snapshot、结构 blocker 和结果/预览制品；`--force`
  只能绕过“已写回”保护，不能绕过这些检查。
- GUI 页面：`gui_qt/workbench/batch_translation_page.py`（`BatchTranslationPage`，只渲染与回调）
  → `MainWindow._on_batch_translation_page_action()` / `_on_start_translation()` →
  `gui_qt/workflows/workflow_factory.py` 的 `create_workflow()` → `gui_qt/workflows/translation_workflow.py` 的
  `TranslationWorkflow`（`start_new()` 生成 `build`/`submit`/`status`，`current_step()` /
  `_args_for_step()` 规划命令，`complete_current_step()` 解析输出）。
- 执行与收尾：`_run_workflow_current_step()` → `_start_cli_command()` → `gui_qt/runtime/cli_runner.py` 的
  `CliRunner`（QProcess，参数列表、无 shell）→ `gemini_translate_batch.py`；
  `_on_workflow_step_finished()` → `_update_writeback_from_check()` →
  `gui_qt/reports/check_report.py` 的 `summarize_check_envelope()` / `summarize_check_output()` 生成
  `WritebackSummary`；用户点击写回后 `_on_apply_writeback()` 才执行
  `apply <manifest> --output json --non-interactive`。
- 拆分/补译：`gui_qt/workflows/split_batch_workflow.py` 的 `SplitBatchQueueWorkflow`、
  `gui_qt/workflows/retry_workflow.py` 的 `create_retry_followup_workflow()`；
  不确定提交状态由 `gui_qt/workflows/batch_workflow_support.py` 的
  `plan_unsubmitted_workflow_steps()` / `build_submit_cli_args()` / `build_recover_submit_cli_args()` 规划。
- 测试：`tests.gui.workflows.test_gui_translation_workflow`、`tests.gui.workflows.test_gui_batch_workflow_support`、
  `tests.gui.workflows.test_gui_workflow_factory`、`tests.gui.workflows.test_gui_workflow_guards`、
  `tests.gui.workbench.test_gui_task_pages`、`tests.gui.workbench.test_gui_task_controls`、`tests.gui.workflows.test_gui_split_batch`、
  `tests.gui.workflows.test_gui_retry_workflow`、`tests.cli.test_gemini_translate_batch_cli_contract`、
  `tests.cli.test_batch_golden_corpus`。

## 设置 · 模型与供应商（#348 P3）

- `gui_qt/settings/profiles_page.py`（`ProfilesSettingsPage`）持有单一配置键
  `model_routing`；增删改查通过 Qt-free 的 `providers/model_profiles_editor.py` 完成，保存经
  #202 coordinator → `gui_qt/settings/save_apply.py` 校验并原位写回，未知字段保留。
- 旧配置的迁移按钮委托 host 的 `migrate_model_config` 即时操作。`gui_qt/settings/model_migration.py`
  生成预览文案和回滚命令，host 使用预览的源指纹调用与 CLI 共用的文件事务。
- `model_profiles_editor.editor_view()` 输出无凭据的 provider/profile/能力/阶段路由投影；
  `section_issues()` 复用 `model_routing_config.validate_model_routing_section()`。
- CLI 对等入口：`profiles-show` / `profiles-validate` / `profiles-set-default` /
  `profiles-set-route` / `profiles-list-models`（`gemini_translate_batch.py`，离线、原子写回、
  保留未知字段；`profiles-list-models` 例外，需要凭据并只读拉取 Gemini / OpenAI-compatible 模型目录，不写配置），
  与 GUI 页共用同一 editor 核心。
- 直连 adapter：`providers/openai_compatible_sync_backend.py` 调用 Chat Completions；
  `providers/openai_compatible_contract.py` 统一结构化输出、`reasoning_effort` 能力校验与响应核对；
  `providers/openai_compatible_connection.py` 统一生成/目录路径的凭据、headers、URL 与脱敏；
  `providers/openai_compatible_model_catalog.py` 提供只读模型目录发现；
  `scripts/benchmark_reasoning_effort_keywords.py` 提供固定原创样本的本地模拟对照。
- `providers/profile_model_catalog.py` 为 CLI / GUI 共用的目录分派与 Gemini `models.list` 读取入口；Gemini 按方案用途筛选并在同一超时预算内读取有界分页。内置静态候选仍由 `providers/gemini_model_catalog.py` 维护。
- 测试：`tests.providers.test_model_profiles_editor`、`tests.gui.settings.test_settings_profiles_page`、
  `tests.gui.settings.test_settings_registry`、`tests.gui.settings.test_settings_save_apply`、
  `tests.providers.test_openai_compatible_model_catalog`、`tests.providers.test_profile_model_catalog`。
- #540 A 的 GUI 分类入口：`gui_qt/app.py` 的 `settings_nav` 保留单行横向滚动，
  与页面直接跳转同步，仍复用 Settings coordinator 的页面实例；`gui_qt/settings/page_chrome.py`
  的 `add_model_navigation()` 通过页面 action 回调连接统一编辑器和旧模型页。
  行为与布局回归：`tests.gui.settings.test_gui_settings_entry`（最小/常规/宽窗口、未保存编辑、
  默认值、配置状态区分、保存/重载与选择保留）。
- #540 B 的长表单：`gui_qt/settings/advanced_page.py` 按标签 / 配置键 / 路径过滤现有行并聚焦命中项，
  不改变 collect / baseline；`page_chrome.SettingsMasterDetail` 仅重排现有模型和供应商
  列表 / 详情控件。`tests.gui.settings.test_settings_advanced_page` 覆盖键盘搜索、类别跳转、清除、
  无匹配及编辑保留；`tests.gui.settings.test_gui_settings_entry` 覆盖响应式布局与共同保存回归。

## 同步翻译

- 统一入口：`gui_qt/workbench/translation_page.py`（`TranslationTargetSection`）挂在
  `BatchTranslationPage` / `SyncTranslationPage` 顶部 → 读 `model_routing_reader.profile_strategy_choices()`
  渲染 ModelProfile/ExecutionStrategy；策略切换通过 `_set_work_mode()` 在
  `WORKBENCH_NAV_ORDER` 的单一 `TRANSLATION` 导航项内切换两个执行页。
- GUI 耐久运行：`gui_qt/workbench/sync_translation_page.py`（`SyncTranslationPage`）→
  `_on_start_translation()` / `_on_resume_durable_sync()` / `_on_cancel_durable_sync()` →
  `gui_qt/workflows/sync_translation_workflow.py` 的 `SyncTranslationWorkflow` 步骤（`sync-start --profile`、
  `sync-status`、`sync-pause`、`sync-resume`、`sync-cancel`、`sync-derive`、`check`、`apply`）→
  `CliRunner` → `gemini_translate_batch.py --output json --non-interactive` →
  `run_durable_sync_command()` → `sync_run_service.SyncRunService` →
  `durable_sync_executor.DurableSyncExecutor` → `sync_run_store.SyncRunStore`（SQLite/WAL）。
- Provider 请求链（#528 / #531）：`build_production_sync_run_service()` 创建时装配
  `SyncRequestRuntime`，`build_production_backend_adapter()` →
  `sync_request.run_sync_request()` → `model_profile.build_sync_backend()` → 现有 Gemini / LiteLLM /
  OpenAI-compatible adapter。durable 入口绑定 timeout、深复制 custom providers、Gemini key
  选择与 SDK client factory；默认和显式 service 路径都在创建时完成。模型、地址、
  credential_ref 来自 frozen ModelRoutingPlan；env/keyring 值依原合同在请求时读取。
  `sync-start` / `sync-derive` 的默认 attempt timeout 从绑定值进入冻结的 executor policy；
  显式 policy 优先，`sync-resume` 从 store 读取初始策略和已提交的覆盖值。
- 直启 MV（#747）由 `SyncRunService.pause/resume` 接收控制请求，供 #761 的应用服务边界复用。
  `SyncRunStore` 在 T1、T2 检查暂停，在租约事务内提交暂停完成或策略版本。
  #748 可读取同一快照的 `dispatch_control`、`budget_usage`、`policy_history`。
  #763 的付费请求边界仍是 T2 派发登记及 T3/T4 回执，暂停不授予未知结果重试权限。
  测试见 `tests.execution.test_sync_pause` 与 `tests.execution.test_mv_source_index_session`。
  `gemini_translate_batch.run_sync_request()` 仍供非 durable CLI 调用者使用，保留原轮换行为，
  只作装配/薄转发。durable 禁止共享执行层与 LiteLLM adapter 的同 attempt 隐藏重试。
  响应/usage helper 同样从共享模块导入，不再由共享层回读 CLI。
- 依赖边界回归：`tests.execution.test_sync_request` 在新解释器中禁止导入两个 CLI 入口，执行共享请求与
  durable adapter；并验证 Provider/model/usage、超时、重试预算、固定 key 与单次调用语义。
  `tests.execution.test_durable_request_isolation` 通过生产 adapter 与 fake transport 验证 A/B/A
  创建顺序、真实 start/resume 的超时与凭据边界、默认/显式绑定、Gemini key、
  LiteLLM/直连模型地址和内部限流换 key 边界。
  这些离线检查不替代 #344 / #431 的真实 Provider 验收。
- GUI 只渲染公开 snapshot（进度、`next_action`、usage、制品路径）；不读数据库、不自行重试，
  也不改写 freshness / 写回判定。停止本机 worker 不会取消 run；取消是单独的 `sync-cancel`。
- GUI 写回：`check <RUN>` 在 `writeback_gate=allow` 时生成绑定预览，用户确认后
  `_on_apply_sync_translation()` → `apply <RUN>`，由 `apply_durable_sync_results()` 复核
  run/results/targets/check 制品哈希、源快照与预览绑定；重复 apply 为无副作用
  `already_applied`。旧 `gemini_translate.py` 入口仍保留为 CLI 兼容路径，不再是 GUI 主流程。
- 测试：`tests.gui.workflows.test_gui_sync_translation_workflow`、`tests.gui.workbench.test_gui_durable_sync_page`、
  `tests.gui.reports.test_gui_sync_translation_report`、`tests.execution.test_sync_run_service`、`tests.execution.test_sync_run_budget`、
  `tests.execution.test_durable_sync_workflow`、`tests.execution.test_durable_sync_executor`、
  `tests.execution.test_durable_sync_subprocess_recovery`、`tests.execution.test_sync_translation_preview`。

## 关键词提取与合并

- 同步关键词并发（`batch.keyword_extraction.max_in_flight`）与 MV 耐久同步并发（`rpgmaker_mv.max_in_flight`）均在「设置 → 高级」按各自字段独立配置（默认 `1`，上限 `32`），不会与 `sugarcube.max_in_flight` 混用。恢复任务始终沿用启动时冻结的并发值，并在状态摘要与 CLI 输出中显示 `max_in_flight`（关键词同时报告峰值与限流计数）。
- 关键词提取、证据校验与隔离复核：`quality_review/translation_core.py`、`quality_review/keyword_evidence.py`、`quality_review/keyword_glossary_merge.py`、`tests/quality_review/test_keyword_evidence.py`。
- Batch 提取：CLI `build-keywords` → `submit` → `status` → `download` → `export-keywords`（只读离线复核：`review-keywords`）。
  GUI `KeywordsPage` → `create_workflow(KEYWORD_EXTRACTION)` →
  `gui_qt/workflows/keyword_workflow.py` 的 `KeywordBatchWorkflow`；导出完成后
  `_copy_keyword_reports_to_game_parent()` 与 `keyword_merge_candidates_path_from_manifest()` 记录候选路径。
- 同步提取：`gui_qt/workflows/sync_keyword_workflow.py` 的 `SyncKeywordWorkflow` →
  `gemini_translate_batch.py sync-keywords` → `keyword_merge_candidates_path_from_sync_output()`。
  `execution/keyword_checkpoint.py` 保存实际服务响应及结果未知状态；
  `sync-keywords --resume <MANIFEST>` 与 GUI「继续提取」共用恢复路径。
  `KeywordCheckpoint.plan()` 分离有效结果与待补队列；`begin_repair()` 持久保存不完整块的
  修复轮次，支持中断后复用该轮响应。`workflow_progress.py` 消费队列与逐块保存事件，
  主进度只统计本轮待补；结束后 `keyword_report.py` 保留相同分母。
  `execution/mv_preprocessing.py` 的 `keyword_material_checker()` 复用完整事件审计，
  发送前通过 `live_material_identity()` 复核字节、文件集合与审阅身份。
  回归见 `tests.cli.test_sync_keyword_resume`、`tests.execution.test_keyword_checkpoint`、
  `tests.gui.application.test_gui_sync_keyword_resume` 与实际子进程日志刷新测试
  `tests.gui.runtime.test_gui_cli_runner`。
- 人工合并：工作台 Keywords 页「打开候选文件」→ `_on_open_keyword_candidates()`（`_load_keyword_candidate_selection()`
  经 `load_keyword_merge_context()` 解析候选、术语表目标，记入按项目绑定的
  `KeywordCandidateSelection`），再由「审核并合并到术语表」→ `_on_open_keyword_merge()` →
  `gui_qt/reports/keyword_merge_report.py` 的 `keyword_merge_ready()` / `read_keyword_candidate_snapshot()`
  （一次读取同时产出解析文本与内容指纹，避免解析旧内容再对新文件计时）/
  `load_keyword_merge_context(candidates_text=…)` →
  `gui_qt/dialogs/keyword_merge_dialog.py` 的 `KeywordMergeDialog`（先 `preview_selected_merge_actions()`，
  再 `merge_selected_candidates()`；写入前用 `KeywordReviewContext` +
  `keyword_review_context_stale_reason()` 复核项目、当前候选选择代次、
  `keyword_candidate_content_fingerprint()` 内容版本与术语表目标）→
  `quality_review/keyword_glossary_merge.py` 写 `glossary.json`（写入前备份）。
  CLI 等价入口为 `merge-keywords-to-glossary`，命令模板由
  `keyword_glossary_merge.build_merge_keywords_cli_command()` 生成。
- 历史证据：`quality_review/keyword_history.py` 只读匹配已有 old/new 译文，产出 consistent/conflict/ambiguous
  等证据状态，不直接改 glossary 或脚本。
- 测试：`tests.gui.workflows.test_gui_keyword_workflow`、`tests.gui.workflows.test_gui_sync_keyword_workflow`、
  `tests.gui.dialogs.test_gui_keyword_merge_dialog`、`tests.gui.reports.test_gui_keyword_merge_report`、
  `tests.gui.application.test_gui_keyword_candidate_entry`（#539 打开/审核入口端到端）、
  `tests.quality_review.test_keyword_glossary_merge`、`tests.quality_review.test_keyword_history`、
  `tests.quality_review.test_keyword_history_corpus`。

## 订正与写回

- Batch 订正：CLI `build-revisions` → `submit` → `status` → `download` → `preview-revisions`。
  `preview_revisions()` 写入 `last_revision_preview` / `last_revision_preview_at` 与 preview
  JSONL/Markdown；用户确认后 `apply-revisions` → `apply_revisions()` 重新校验
  `_require_valid_revision_preview()`、manifest/project identity、result JSONL hash、源文件快照、
  质量规则/策略和结构 blocker。`--force` 只绕过 `revision_applied_at`，不绕过这些检查。
- Sync 订正：`gui_qt/workflows/sync_revision_workflow.py` 的 `SyncRevisionWorkflow` →
  `gemini_translate_batch.py sync-revisions` 生成 preview 报告。`--resume <MANIFEST>`
  通过 `execution/sync_response_checkpoint.py` 重放已保存的响应，订正仍经同一 `apply-revisions` 门禁。
  关键词使用同一响应检查点，保留原有任务包与修复轮次。
- 订正提案：CLI `export-revision-corpus` → 外部/人工编辑 → `import-revision-proposals` →
  `gui_qt/dialogs/revision_selection_dialog.py` + `quality_review/revision_selection.py` 的 staged selection →
  `confirm-revision-proposals` → `preview-revisions` / `apply-revisions`。最终审校的
  `final-review-create-revisions` 也汇入同一门禁。
- 最终审校：`quality_review/final_review.py` 管 campaign package / unit / findings / quality 映射，
  `quality_review/final_review_llm.py` 管 prompt / schema / Batch JSONL / ingest；`final-review-build`
  按冻结的 `routes.final_review.strategy` 分流：Batch 走 `submit → download →
  final-review-ingest-results`，sync 走 `final_review_sync.py` 的
  `final-review-run-sync`。每个返回结果先保存到同一任务包的本地检查点，再发布单元状态和报告。
  续跑会在规划请求前恢复中断的发布。GUI 的「继续审查」也走同一命令。
- GUI 编排：`gui_qt/workbench/revision_page.py`（`RevisionPage`）→
  `gui_qt/workflows/revision_workflow.py` 的 `RevisionBatchWorkflow` / `RevisionProposalImportWorkflow` /
  `RevisionProposalConfirmWorkflow` 与 `RevisionCorpusExportWorkflow`；
  写回按钮 `_on_apply_revision()` → `apply-revisions <manifest>`，摘要由
  `gui_qt/reports/revision_writeback_report.py` / `gui_qt/reports/revision_report.py` 生成。
- 阶段呈现：`MainWindow._sync_revision_page_controls()` →
  `RevisionPage.set_guidance_state()` → `gui_qt/reports/revision_guidance.py`；仅投影 workflow、
  服务摘要、候选会话和审校状态，不授权动作。取消导入与跳过可选配套语料由
  `_choose_revision_corpus_manifest()` 区分；仍汇入同一提案导入路径。
- 纯核心：`quality_review/revision_corpus.py`（只读导出）、`quality_review/revision_proposals.py`（导入校验）、
  `quality_review/revision_selection.py`（选择/摘要绑定）、`quality_review/final_review_revision.py`（审校联动）、
  `quality_review/review_index.py`（#427 逐条审校索引、独立决定日志与 `needs_recheck` 绑定语义）。
- CLI：`review-index-build` / `review-index-status` / `review-decisions-import` /
  `review-decisions-export`（只读写本地 index 包，不触碰写回授权）。
- 测试：`tests.gui.workflows.test_gui_revision_workflow`、`tests.gui.workflows.test_gui_sync_revision_workflow`、
  `tests.gui.reports.test_gui_revision_guidance`（原创离线 fixture、窗口接线与取消/停止/失效）、
  `tests.gui.dialogs.test_gui_revision_selection`、`tests.gui.reports.test_gui_revision_writeback_report`、
  `tests.gui.reports.test_gui_revision_report`、`tests.gui.reports.test_gui_revision_corpus`、
  `tests.quality_review.test_revision_proposals`、`tests.quality_review.test_revision_corpus`、`tests.quality_review.test_review_index`、
  `tests.quality_review.test_final_review_revision`、`tests.cli.test_batch_golden_corpus`。

## 项目切换与工作区

- 入口：全局项目栏「切换项目」`_on_global_switch_project()` 只导航到 Settings·项目列表；
  「指定本地目录…」`_on_select_project()` 经 dirty 保护后直接切换；
  项目列表 `GamesRegistryPanel` 的「切换到此项目」回调 `_on_registry_switch_project()`；
  advanced `game_root` 保存时由 `_sync_state_game_root_from_settings()` 触发。
- 切换链：`_on_registry_switch_project()` → `_confirm_unsaved_config_before_registry_switch()` →
  `_switch_game_root()`：取消 CLI 进程并丢弃旧检查结果 → `ProjectState.set_game_root()` →
  `_save_game_root_to_config()`（`sync_project_asset_paths_in_config()` + `config_store` 原子写）→
  `_refresh_project_label()` / `_load_config_to_ui()` → `_clear_all_mode_sessions()` 并
  `reset_project()` 上下文库/Sync/关键词/订正页 → 清空 workflow、writeback、manifest、doctor、
  revision corpus/proposal 状态 → `_apply_work_mode_ui()` → `_refresh_diagnostics_context()`。
- 工作区：`_on_workspace_changed()` → `ProjectState.set_workspace_root()`；
  项目列表维护经 `gui_qt/workbench/games_registry_actions.py` → `execution/games_registry.py` 的
  `load_registry()` / `save_registry()` / `refresh_all()` / `merge_discovered_projects()` /
  `record_batch()` / `apply_workspace_setup()`，后台执行由 `RegistryRefreshWorker` /
  `RegistryIngestWorker` 承担。
- 测试：`tests.gui.application.test_gui_project_state`、`tests.gui.application.test_gui_project_bar`、
  `tests.gui.widgets.test_gui_games_registry_panel_layout`、`tests.gui.workers.test_gui_games_registry_worker`、
  `tests.gui.workbench.test_gui_games_registry_actions`、`tests.gui.widgets.test_gui_games_registry_view`、
  `tests.execution.test_games_registry`、`tests.gui.dialogs.test_gui_workspace_setup_dialog`。

## Settings 加载、保存、dirty 与离开保护

- 页面身份：`gui_qt/settings/registry.py` 的 `SettingsPageSpec` / `SettingsPageRegistry` /
  `build_default_registry()`；`MainWindow._settings_registry` 在构造时校验一键一主。
  `gui_qt/app.py` 的 `_SETTINGS_PAGE_SPECS` / `_SETTINGS_CONFIG_PAGE_KEYS` /
  `_SETTINGS_LAZY_ATTR_TO_PAGE` 现在只是 registry 的兼容别名。
- lazy 构建：`MainWindow.__getattr__` / `_ensure_settings_page()` →
  `SettingsCoordinator.ensure_page()` → `_create_*_settings_page()`；
  `_on_settings_nav_row_changed()` → `SettingsCoordinator.activate()`。
  普通切页只构建目标页；保存/重载经 `_ensure_settings_pages_for_config()` 补建全部配置页，
  并只保留已加载页面的编辑快照。
- 加载：`_load_config_to_ui()` → `ProjectState.load_translator_config()` → 按 registry 键填充
  `models` / `litellm` / `context` / `appearance` / `advanced` / `project`（项目页首次
  materialize 即加载 owned advanced 字段）→ `_update_config_ui_saved_snapshot()`。
  `_current_config_ui_snapshot()` / `_restore_config_ui_snapshot()` 负责 dirty 基线与补建时恢复；
  恢复只回写快照中存在的 advanced 键，避免把新补建页面覆盖成推荐值。
- 保存：coordinator 的 `SettingsPageActions.save` 委托
  `MainWindow._request_settings_save()` → `_on_save_config()`；
  `_on_save_config()` → `_ensure_settings_pages_for_config()` →
  `_flush_litellm_model_selection_save()` → `SettingsCoordinator.save()` →
  host `persist(collect())` → `apply_collected_settings()`（Qt-free）→
  `state.save_translator_config()`（`config_store`）→ `save_project_context_settings()`；
  项目文件失败时回滚全局文件；最后 `_sync_settings_dirty_baseline()`。
  `__new__` helper 无 coordinator 时走 `_widget_settings_collect()` + 同一 persist。
  页面 `collect()` 只返回值，均不写盘。
- dirty/离开保护：coordinator `is_dirty` / `leave_guard_prompt` 与 `_config_ui_saved_snapshot`
  同步；宿主仍弹出 Qt 对话框。
  `_confirm_unsaved_config_before_workflow()`、`_confirm_unsaved_config_before_registry_switch()`、
  `_confirm_unsaved_config_before_close()`、`_confirm_leave_config_tab()`；
  丢弃修改走 `_on_reload_config()`，恢复推荐值走 `_on_restore_recommended_config()`。
- 即时持久化边界：`_on_manage_api_keys()` → `ProjectState.save_api_keys()`；
  `_open_litellm_provider_key_dialog()` → `litellm_provider_config.store_provider_key_store()`；
  项目列表 → `games_registry.save_registry()`；`ProjectState.set_game_root()` /
  `set_workspace_root()`；字体 `_on_download_recommended_fonts()` → `FontInstallWorker`；
  扩展 `_on_install_relation_analyzer()` → `OptionalFeatureInstallController`；
  主题 `_on_theme_changed()` → `_set_theme_preference(persist=False)` 仅预览。
- 测试：`tests.gui.settings.test_settings_page_contract`、`tests.gui.settings.test_settings_registry`、
  `tests.gui.settings.test_settings_coordinator`、`tests.gui.settings.test_settings_save_apply`、`tests.gui.settings.test_gui_settings_coordinator`、
  `tests.gui.settings.test_gui_settings_layout`、`tests.gui.application.test_gui_shell_navigation`、
  `tests.gui.application.test_gui_app_config`、`tests.gui.settings.test_gui_settings_context_primary`、
  `tests.gui.settings.test_gui_settings_schema`、`tests.gui.settings.test_settings_litellm_page`、
  `tests.gui.settings.test_settings_models_page`、`tests.gui.settings.test_settings_project_page`、`tests.gui.settings.test_settings_context_page`、`tests.gui.settings.test_settings_advanced_page`、`tests.gui.settings.test_settings_appearance_page`、`tests.gui.settings.test_settings_shortcuts_page`、`tests.gui.settings.test_settings_api_keys_page`、`tests.gui.settings.test_settings_extensions_page`、`tests.gui.settings.test_settings_workspace_page`、`tests.gui.settings.test_gui_litellm_settings_page`、
  `tests.gui.settings.test_gui_litellm_settings`、`tests.gui.workers.test_gui_litellm_worker`、
  `tests.gui.settings.test_litellm_catalog_cache`、`tests.foundation.test_project_context_settings`。

## GUI 局部异步任务与生命周期

- CLI 长任务：`gui_qt/runtime/cli_runner.py` 的 `CliRunner`（QProcess，参数列表，流式 stdout/stderr，
  可 kill，声明 `supports_durable_status_polling = True` 能力标记）；`MainWindow._start_cli_command()`、
  `_on_workflow_step_finished()` 与 `gui_qt/command_dispatch.py` 的 `CommandDispatcher`、`gui_qt/task_state.py`
  的 `TaskState` 协同管理任务槽、使能派生、输出缓冲与完成回调，直接读取描述符与不可变类默认值而无测试形态反射分支。
- QThread worker：`litellm_worker.*`、`font_worker.FontInstallWorker`、
  `games_registry_worker.RegistryRefreshWorker` / `RegistryIngestWorker`、
  `sdk_install_worker.SdkInstallWorker`。
- QThreadPool：`context_library_worker.ContextLibraryStatusJob`（QRunnable）由
  `QThreadPool.globalInstance().start(job, -1)` 调度。
- QProcess 本地动作：`gui_qt/runtime/optional_feature_install.py` 的 `OptionalFeatureInstallController`
  串行执行 pip 安装。
- 生命周期设施（#297）：`gui_qt/runtime/lifecycle.py` 的 `ShutdownParticipant` /
  `CallbackShutdownParticipant`，`gui_qt/runtime/operation_identity.py` 的 operation identity 摘要；
  worker 取消后保留 retired ownership 到真实 `finished`，GUI 线程不得 `wait()` 固定等待，
  stale 结果不得覆盖新项目/新请求。Settings 页面化必须复用这些设施，不另建生命周期框架。
- 测试：`tests.gui.runtime.test_gui_lifecycle`、`tests.gui.runtime.test_gui_operation_identity`、
  `tests.gui.runtime.test_gui_optional_feature_install`、`tests.gui.workers.test_gui_font_worker`、
  `tests.gui.workers.test_gui_games_registry_worker`、`tests.gui.runtime.test_gui_cli_runner`、
  `tests.gui.workers.test_gui_context_library_worker`。

## P1/P2 配置迁移与生产读取

`providers/model_config_migration.py` 和 GUI host → `providers/model_routing_migration_store.py` →
`model_routing_migration.preview_migration` → schema validator / 兼容 reader →
`config_store` 备份、报告和原子替换。GUI 的原始 JSON 保存也委托该 store 并共用写锁。
P2 起 Sync/Batch 兼容入口消费合法 `model_routing`；步骤与边界见 [迁移说明](model_config_migration.md)。

## 测试入口速查

- 跨包导入：`tests.tooling.test_architecture_boundaries`，例外见 `tests/tooling/import_baseline.py`。
  [依赖方向与本地验证](architecture.md#跨包导入守卫)。
- Settings / 导航 / 配置：`tests.gui.settings.test_gui_settings_layout`、`tests.gui.application.test_gui_shell_navigation`、
  `tests.gui.application.test_gui_app_config`、`tests.gui.settings.test_gui_settings_context_primary`、
  `tests.gui.settings.test_gui_settings_schema`、`tests.gui.application.test_gui_project_state`、
  `tests.foundation.test_project_context_settings`。
- doctor / Batch / 同步：`tests.gui.reports.test_gui_readiness_summary`、`tests.gui.reports.test_gui_doctor_report`、
  `tests.gui.workflows.test_gui_translation_workflow`、`tests.gui.workflows.test_gui_sync_translation_workflow`、
  `tests.cli.test_gemini_translate_batch_cli_contract`、`tests.execution.test_sync_run_service`。
- 关键词 / 订正：`tests.gui.workflows.test_gui_keyword_workflow`、`tests.quality_review.test_keyword_glossary_merge`、
  `tests.gui.workflows.test_gui_revision_workflow`、`tests.gui.dialogs.test_gui_revision_selection`、
  `tests.quality_review.test_revision_proposals`。
- 工作区 / 项目切换：`tests.gui.application.test_gui_project_bar`、`tests.gui.widgets.test_gui_games_registry_panel_layout`、
  `tests.gui.workers.test_gui_games_registry_worker`、`tests.execution.test_games_registry`。
- 生命周期 / worker：`tests.gui.runtime.test_gui_lifecycle`、`tests.gui.runtime.test_gui_operation_identity`、
  `tests.gui.runtime.test_gui_optional_feature_install`、`tests.gui.workers.test_gui_litellm_worker`。
- 全量：`python -B tests/run_gui_tests.py -q`、`python -B tests/run_cli_tests.py -q`、
  `python scripts/run_quality_gates.py all`。

## 修改检查表

- 配置结构：同步 example、runtime reader、Settings schema/page、迁移和文档。
- CLI 命令/输出：同步 argparse、workflow、诊断命令参考和机器合同测试。
- GUI 入口/用语：同步 `gui_qt/user_copy.py`、GUI 文档和 GUI 测试。
- Settings 结构/导航：同步 `_SETTINGS_PAGE_SPECS`、lazy 映射、dirty 键所有权、
  `gui_qt/settings/` 合同（Phase B 起）和相关 GUI 测试。
- 写回：保持 check → bound preview → apply、source snapshot 和 blocker 合同。
- Model routing：run 开始时冻结 resolved profile/strategy/route；禁止静默跨模型回退。
