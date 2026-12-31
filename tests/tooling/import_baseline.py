"""Reviewed exceptions at 4f1c23d. Each note names the dependency and its exit."""

CLI = "gemini_translate_batch"
RUNTIME = "translator_runtime"

# Source file, exact target module, static occurrences, reason and removal condition.
BASELINE = (
    ("engine_adapters/renpy.py", RUNTIME, 1, "延迟加载旧适配器后端，改由调用方注入后删除"),
    ("providers/model_capability_probe.py", RUNTIME, 1, "探测读取配置路径，显式传入路径后删除"),
    ("providers/model_profile.py", RUNTIME, 1, "构造 Gemini 后端，注入客户端工厂后删除"),
    ("providers/openai_compatible_sync_backend.py", "execution.sync_concurrency", 1,
     "解析 Retry-After，共享解析器下移后删除"),
    ("quality_review/project_analysis.py", RUNTIME, 2, "分析库默认位置和项目根，显式传入路径后删除"),
    ("quality_review/sync_dispatch.py", "execution.sync_response_checkpoint", 1,
     "保存派发回执，改用共享恢复接口后删除"),
    ("execution/external_translation_work.py", CLI, 1, "外部工作包使用 Batch 接口，注入工作包服务后删除"),
    ("execution/fix_preserve_terms.py", CLI, 1, "修补结果依赖清单和响应校验，抽出结果服务后删除"),
    ("execution/fix_preserve_terms.py", RUNTIME, 1, "加载词表和检查保留词，改用显式词表服务后删除"),
    ("execution/games_registry.py", CLI, 2, "项目诊断调用 doctor，抽出诊断服务后删除"),
    ("execution/games_registry.py", RUNTIME, 2, "游戏根与配置切换，改用独立项目上下文后删除"),
    ("execution/import_manual_translations.py", CLI, 1, "人工译文导入依赖 Batch 结果，抽出导入服务后删除"),
    ("execution/mv_preprocessing.py", RUNTIME, 1, "MV 预处理读取运行设置，注入预处理配置后删除"),
    ("execution/project_run_config.py", RUNTIME, 1, "校验 TL 路径，共享路径校验下移后删除"),
    ("execution/queue_execution.py", CLI, 5, "队列启动、恢复、检查和隔离（预检已迁至 execution.preflight_service），其余接入 #761 后续切片后删除"),
    ("execution/queue_execution.py", RUNTIME, 2, "队列加载设置和术语，改用 #762 运行上下文后删除"),
    ("execution/queue_prepare.py", CLI, 2, "队列预处理上下文步骤和隔离（预检已迁至 execution.preflight_service），其余接入 #761 后续切片后删除"),
    ("execution/queue_prepare.py", RUNTIME, 2, "准备步骤加载运行设置，改用显式项目上下文后删除"),
    ("execution/renpy_sdk_install.py", RUNTIME, 1, "安装时检查 SDK，抽出 SDK 检测后删除"),
    ("execution/sugarcube_macro.py", RUNTIME, 1, "解析宏设定路径，抽出路径规则后删除"),
    ("execution/sync_request.py", RUNTIME, 2, "读取默认配置与创建客户端，注入请求环境后删除"),
    ("execution/translation_ab_experiment.py", CLI, 1, "实验调用 Batch 能力，注入实验服务后删除"),
    ("execution/translation_ab_experiment.py", RUNTIME, 1, "实验依赖运行设置，改用独立实验上下文后删除"),
    ("gui_qt/app.py", CLI, 3, "分析指纹、写回门禁、覆盖路径，迁移到共享查询后删除"),
    ("gui_qt/app.py", RUNTIME, 3, "SDK 发现与运行快照，改用 SDK 服务和显式快照后删除"),
    ("gui_qt/dialogs/quality_findings_dialog.py", CLI, 1, "清单保护路径，抽出清单查询后删除"),
    ("gui_qt/dialogs/workspace_setup_dialog.py", RUNTIME, 1, "发现与校验 SDK，抽出 SDK 服务后删除"),
    ("gui_qt/reports/quality_findings_report.py", CLI, 1, "确认质量报警，抽出确认服务后删除"),
    ("gui_qt/widgets/games_registry_view.py", RUNTIME, 1, "解析项目根，抽出共享路径规则后删除"),
    ("gui_qt/workbench/coverage_actions.py", CLI, 1, "导入覆盖审阅，抽出覆盖服务后删除"),
    ("gui_qt/workbench/engine_snapshot_actions.py", CLI, 3, "快照和复用导入导出，接入快照服务后删除"),
    ("gui_qt/workers/context_library_worker.py", CLI, 1, "计算分析指纹，改用领域查询后删除"),
    ("gui_qt/workers/coverage_worker.py", CLI, 1, "导出覆盖材料，抽出覆盖服务后删除"),
    ("gui_qt/workers/coverage_worker.py", RUNTIME, 2, "覆盖任务切换配置，改用显式快照后删除"),
)
