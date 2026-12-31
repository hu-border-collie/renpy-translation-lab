import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from execution import batch_submit_recovery

from gui_qt.diagnostics_context import (
    build_cli_commands,
    build_diagnostics_context,
    collect_existing_report_paths,
    format_cli_command,
    format_translation_plan_facts,
    idle_diagnostics_context,
    join_directory_file,
    manifest_for_preview,
    model_config_migration_commands,
    quote_cli_arg,
    resolve_package_dir,
    sync_diagnostics_context,
)


class GuiDiagnosticsContextTests(unittest.TestCase):
    def test_model_catalog_command_is_available_for_idle_sync_and_mv(self):
        contexts = (
            idle_diagnostics_context(batch_script_path="batch.py"),
            sync_diagnostics_context(sync_script_path="sync.py", batch_script_path="batch.py"),
            idle_diagnostics_context(batch_script_path="batch.py", engine="rpgmaker_mv"),
        )
        for context in contexts:
            with self.subTest(context=context.heading):
                commands = [item.command for item in context.commands if "profiles-list-models" in item.command]
                self.assertEqual(len(commands), 1)
                self.assertIn("--profile", commands[0])
                self.assertIn("--output json", commands[0])

    def test_snapshot_error_details_command_uses_machine_envelope(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path="work/manifest.json",
            manifest={"mode": "translation"},
        )
        by_label = {item.label: item.command for item in commands}
        command = by_label["版本资产·快照错误详情（JSON）"]
        self.assertIn("export-project-snapshot", command)
        self.assertIn("--output json", command)
        self.assertIn("--strict-exit-codes", command)

    def test_external_work_uses_shared_cli_without_provider_commands(self):
        commands = build_cli_commands(python_exe='python', batch_script_path='batch.py',
                                      manifest_path='work/manifest.json', manifest={'external_work': {}})
        text = '\n'.join(item.command for item in commands)
        self.assertIn('work-preview', text)
        self.assertIn('work-submit', text)
        self.assertIn('work-export --include-preserved', text)
        self.assertIn('check work/manifest.json', text)
        self.assertLess(text.index('check work/manifest.json'), text.index('work-preview'))
        self.assertLess(text.index('work-preview'), text.index('work-apply'))
        self.assertNotIn(' download ', text)
        self.assertNotIn(' submit ', text)

    def test_quote_cli_arg_quotes_paths_with_spaces(self):
        self.assertEqual(quote_cli_arg("C:\\Games\\My Game\\manifest.json"), '"C:\\Games\\My Game\\manifest.json"')
        self.assertEqual(quote_cli_arg("doctor"), "doctor")

    def test_damaged_external_work_markers_keep_external_commands(self):
        for manifest in ({'external_work': None}, {'external_work': []},
                         {'external_work': 'damaged'}, {'execution': 'external_work'}):
            with self.subTest(manifest=manifest):
                commands = build_cli_commands(python_exe='python', batch_script_path='batch.py',
                                              manifest_path='work/manifest.json', manifest=manifest)
                text = '\n'.join(item.command for item in commands)
                self.assertIn('work-status work/manifest.json', text)
                self.assertIn('work-submit', text)
                self.assertNotIn(' submit ', text)
                self.assertNotIn(' download ', text)
                self.assertNotIn(' apply ', text)

    def test_format_cli_command_uses_argument_list_style(self):
        command = format_cli_command(
            "python",
            "C:\\tool\\gemini_translate_batch.py",
            ["status", "C:\\jobs\\manifest.json"],
        )
        self.assertIn("python", command)
        self.assertIn("gemini_translate_batch.py", command)
        self.assertIn("status", command)

    def test_resolve_package_dir_from_manifest_path(self):
        package = resolve_package_dir(r"C:\logs\batch_jobs\job1\manifest.json")
        self.assertEqual(package, r"C:\logs\batch_jobs\job1")

    def test_resolve_package_dir_from_posix_manifest_path(self):
        package = resolve_package_dir("/tmp/jobs/job1/manifest.json")
        self.assertEqual(package, "/tmp/jobs/job1")

    def test_manifest_for_preview_omits_large_sections(self):
        preview = manifest_for_preview(
            {
                "mode": "translation",
                "files": {"a.rpy": {}},
                "chunks": [{"id": 1}],
            }
        )
        self.assertNotIn("files", preview)
        self.assertNotIn("chunks", preview)
        self.assertIn("_preview_note", preview)

    def test_manifest_preview_compacts_nested_translation_plan(self):
        preview = manifest_for_preview({
            "translation_plan": {
                "schema_version": 1,
                "plan_id": "plan-1",
                "plan_fingerprint": "fp-1",
                "execution_strategy": "gemini_batch",
                "source_identity": {"engine": "renpy", "adapter_version": "1"},
                "chunks": [{"large": "x" * 1000}],
                "request_summaries": [{"request_id": "request-1"}],
            },
            "translation_plan_diagnostics": {"request_count": 1},
        })
        plan = preview["translation_plan"]
        self.assertEqual(plan["request_count"], 1)
        self.assertNotIn("chunks", plan)
        self.assertNotIn("request_summaries", plan)

    def test_translation_plan_facts_show_current_and_legacy_modes(self):
        current = format_translation_plan_facts({
            "translation_plan": {
                "plan_fingerprint": "fp-1",
                "request_summaries": [{"request_id": "r1"}],
            },
            "translation_plan_diagnostics": {
                "request_count": 1,
                "context_truncated_requests": 1,
                "context_dropped_entries": 2,
                "context_provider_downgrade_count": 1,
            },
        })
        self.assertTrue(any("fp-1" in fact for fact in current))
        self.assertTrue(any("规范化请求数：1" in fact for fact in current))
        self.assertTrue(any("上下文裁剪请求数：1" in fact for fact in current))
        self.assertTrue(any("上下文供给降级数：1" in fact for fact in current))
        legacy = format_translation_plan_facts({})
        self.assertTrue(any("旧版兼容模式" in fact for fact in legacy))

    def test_translation_plan_facts_derive_missing_context_summary(self):
        facts = format_translation_plan_facts({
            "translation_plan": {
                "plan_fingerprint": "fp-1",
                "request_summaries": [{
                    "request_id": "r1",
                    "context_diagnostics": {
                        "layers": [{"truncated": True}],
                        "dropped": [
                            {"reason": "duplicate_text", "char_used": 0},
                            {"reason": "aggregate_budget_exceeded", "char_used": 4},
                        ],
                    },
                }],
            },
        })
        self.assertTrue(any("上下文裁剪请求数：1" in fact for fact in facts))
        self.assertTrue(any("上下文舍弃记录数：1" in fact for fact in facts))

    def test_collect_existing_report_paths_only_returns_existing_files(self):
        package_dir = r"C:\logs\batch_jobs\job1"
        paths = {
            join_directory_file(package_dir, "check_failures.jsonl"): True,
            join_directory_file(package_dir, "results.jsonl"): False,
        }

        entries = collect_existing_report_paths(
            package_dir,
            {"last_check_report_path": r"C:\logs\custom_report.json"},
            path_exists=lambda path: paths.get(path, False),
        )
        labels = [entry.label for entry in entries]
        self.assertIn("检查失败明细", labels)
        self.assertNotIn("批量结果", labels)

    def test_build_cli_commands_includes_submit_when_job_missing(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\jobs\manifest.json",
            manifest={"job_name": ""},
        )
        labels = [command.label for command in commands]
        self.assertIn("提交批量任务", labels)
        self.assertIn("查询任务状态", labels)

    def test_command_reference_includes_review_index_commands(self):
        manifest_path = r"C:\jobs\review_index_manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=manifest_path,
            manifest={
                "kind": "review_index",
                "inputs": {
                    "corpus_manifest": {
                        "path": r"C:\jobs\corpus\revision_corpus_manifest.json"
                    },
                    "quality_findings": {"path": r"C:\jobs\corpus\quality_findings.jsonl"},
                },
            },
        )
        by_label = {command.label: command.command for command in commands}

        self.assertIn("逐条审校·重建索引", by_label)
        self.assertIn("review-index-build", by_label["逐条审校·重建索引"])
        self.assertIn(
            "--quality-findings",
            by_label["逐条审校·重建索引"],
        )
        self.assertIn("--index", by_label["逐条审校·状态"])
        self.assertIn("review-index-status", by_label["逐条审校·状态"])
        self.assertIn("--index", by_label["逐条审校·导出决定"])
        self.assertIn("review-decisions-export", by_label["逐条审校·导出决定"])
        self.assertIn(
            "review_decisions_roundtrip.jsonl",
            by_label["逐条审校·导出决定"],
        )
        self.assertIn("--index", by_label["逐条审校·导入决定"])
        self.assertIn("review-decisions-import", by_label["逐条审校·导入决定"])
        self.assertIn(
            "review_decisions_roundtrip.jsonl",
            by_label["逐条审校·导入决定"],
        )

    def test_command_reference_includes_quality_html_report(self):
        manifest_path = r"C:\jobs\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=manifest_path,
            manifest={"mode": "translation"},
        )
        by_label = {command.label: command.command for command in commands}

        self.assertIn("导出 HTML 报告", by_label)
        self.assertIn("quality-report", by_label["导出 HTML 报告"])
        self.assertIn(manifest_path, by_label["导出 HTML 报告"])

    def test_command_reference_includes_cli_only_export_template(self):
        manifest_path = r"C:\jobs\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=manifest_path,
            manifest={
                "mode": "translation",
                "last_check_summary": {
                    "safety_level": "safe",
                    "writeback_gate": {"decision": "allow"},
                },
            },
        )
        by_label = {command.label: command.command for command in commands}

        self.assertIn("导出翻译文件（CLI，仅导出）", by_label)
        self.assertIn("--export-only", by_label["导出翻译文件（CLI，仅导出）"])
        self.assertIn("<EXPORT_ROOT>", by_label["导出翻译文件（CLI，仅导出）"])

    def test_command_reference_omits_apply_templates_without_allow_gate(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\jobs\manifest.json",
            manifest={
                "mode": "translation",
                "last_check_summary": {"safety_level": "safe"},
            },
        )
        labels = {command.label for command in commands}
        self.assertNotIn("写回翻译（仅可写回）", labels)
        self.assertNotIn("导出翻译文件（CLI，仅导出）", labels)

    def test_command_reference_includes_translate_preflight(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\jobs\manifest.json",
            manifest={"mode": "translation"},
        )
        by_label = {command.label: command.command for command in commands}
        self.assertIn("翻译预检", by_label)
        self.assertIn("translate-preflight", by_label["翻译预检"])
        self.assertIn("--strategy", by_label["翻译预检"])

        idle = idle_diagnostics_context(
            batch_script_path="gemini_translate_batch.py"
        )
        idle_labels = {command.label: command.command for command in idle.commands}
        self.assertIn("翻译预检", idle_labels)
        self.assertIn("translate-preflight", idle_labels["翻译预检"])

    def test_command_reference_includes_structured_doctor_for_both_engines(self):
        for engine in ("renpy", "rpgmaker_mv"):
            with self.subTest(engine=engine):
                context = idle_diagnostics_context(batch_script_path="batch.py", engine=engine)
                commands = {item.label: item.command for item in context.commands}
                self.assertIn(
                    'doctor --output json --non-interactive --config-file <CONFIG.json>',
                    commands["环境检查（结构化报告）"],
                )

    def test_sync_warning_commands_use_explicit_check_manifest(self):
        for engine in ("renpy", "rpgmaker_mv"):
            context = idle_diagnostics_context(batch_script_path="batch.py", engine=engine)
            commands = "\n".join(item.command for item in context.commands)
            for command in ("quality-ack", "quality-unack"):
                self.assertIn(f"{command} <CHECK_MANIFEST.json> --finding <ID> --output json", commands)

    def test_only_mv_offers_direct_pause_and_policy_commands(self):
        for engine in ("renpy", "rpgmaker_mv", "sugarcube"):
            context = idle_diagnostics_context(batch_script_path="batch.py", engine=engine)
            commands = "\n".join(item.command for item in context.commands)
            self.assertEqual("sync-pause <RUN>" in commands, engine == "rpgmaker_mv")
            self.assertEqual("--pause-generation" in commands, engine == "rpgmaker_mv")

    def test_command_reference_includes_durable_sync_lifecycle(self):
        commands = build_cli_commands(
            python_exe='python',
            batch_script_path='gemini_translate_batch.py',
            manifest_path=r'C:\jobs\manifest.json',
            manifest={'mode': 'translation'},
        )
        command_text = '\n'.join(item.command for item in commands)
        for name in (
            'sync-start',
            'sync-resume',
            'sync-status',
            'sync-cancel',
            'sync-derive',
        ):
            self.assertIn(name, command_text)
        self.assertIn('check', command_text)
        self.assertIn('apply', command_text)
        self.assertTrue(any('sync-start --run-id-file' in item.command for item in commands))
        self.assertTrue(any(
            'repair <REPORT.jsonl> --resume <RUN_DIR>' in item.command for item in commands
        ))
        self.assertTrue(any(
            'sync-start --retry-unknown-embedding <CONFIRMATION_TOKEN>' in item.command
            for item in commands
        ))
        self.assertTrue(any(
            'apply <RUN> --retry-unknown-rag <CONFIRMATION_TOKEN>' in item.command
            for item in commands
        ))
        self.assertTrue(any(
            'bootstrap-rag --skip-prepare --retry-unknown-rag <CONFIRMATION_TOKEN>' in item.command
            for item in commands
        ))
        self.assertTrue(any(
            'sync-start --client-token <NEW_TOKEN>' in item.command for item in commands
        ))
        self.assertIn(
            '同步翻译·从已保存的计划继续',
            [item.label for item in commands if 'sync-resume <RUN>' in item.command],
        )
        self.assertTrue(any(
            'sync-derive <RUN> --preview --exclude-unknown' in item.command
            for item in commands
        ))
        self.assertTrue(any(
            'sync-derive' in item.command and '--run-id-file' in item.command
            for item in commands
        ))

    def test_build_cli_commands_includes_compare_variants_dry_run(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\jobs\manifest.json",
            manifest={"mode": "translation", "job_name": ""},
        )
        by_label = {command.label: command.command for command in commands}
        self.assertIn("翻译 A/B 对比（试跑）", by_label)
        self.assertIn("compare-variants", by_label["翻译 A/B 对比（试跑）"])
        self.assertIn("--dry-run", by_label["翻译 A/B 对比（试跑）"])

    def test_sugarcube_check_reference_mentions_body_mismatch_for_sync_and_batch(self):
        from gui_qt.diagnostics_context import sugarcube_cli_commands

        checks = [c for c in sugarcube_cli_commands('python', 'batch.py') if ' check ' in c.command]
        self.assertEqual(len(checks), 2)
        self.assertTrue(all('提示疑似正文错配' in c.label for c in checks))

    def test_mv_batch_reference_keeps_batch_and_excludes_ab_and_version_assets(self):
        manifest = {
            "mode": "translation",
            "job_name": "",
            "translation_plan": {"execution_strategy": "gemini_batch"},
        }
        for engine, source_engine in (("rpgmaker_mv", ""), ("renpy", "rpgmaker_mv")):
            with self.subTest(engine=engine, source_engine=source_engine):
                manifest["translation_plan"]["source_identity"] = {"engine": source_engine}
                commands = build_cli_commands(
                    engine=engine, python_exe="python", batch_script_path="gemini_translate_batch.py",
                    manifest_path="manifest.json", manifest=manifest,
                )
                command_text = "\n".join(item.command for item in commands)
                self.assertIn(" check ", command_text)
                for operation in (
                    "compare-variants", "export-project-snapshot", "reconcile-project-snapshots",
                    "build-translation-records", "build-reuse-candidates", "import-reuse-decisions",
                    "export-reuse-results",
                ):
                    self.assertNotIn(operation, command_text)

    def test_build_cli_commands_includes_recover_submit_when_journal_has_job(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            package_dir = os.path.join(tmp_dir, "package")
            os.makedirs(package_dir)
            manifest_path = os.path.join(package_dir, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump({"job_name": "", "mode": "translation"}, handle)
            batch_submit_recovery.append_submit_journal_entry(
                package_dir,
                {
                    "event": batch_submit_recovery.EVENT_JOB_CREATED,
                    "submit_attempt_id": "attempt-1",
                    "job_name": "batches/job-1",
                },
            )
            commands = build_cli_commands(
                python_exe="python",
                batch_script_path="gemini_translate_batch.py",
                manifest_path=manifest_path,
                manifest={"job_name": "", "mode": "translation"},
            )
            labels = [command.label for command in commands]
            self.assertIn("恢复提交状态", labels)
            recover_command = next(
                command.command for command in commands if command.label == "恢复提交状态"
            )
            self.assertIn("recover-submit", recover_command)

    def test_build_cli_commands_omits_apply_after_applied(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\jobs\manifest.json",
            manifest={"job_name": "jobs/abc", "applied_at": "2026-01-01T00:00:00"},
        )
        labels = [command.label for command in commands]
        self.assertNotIn("写回翻译（仅可写回）", labels)

    def test_warn_translation_commands_include_remediation_paths(self):
        manifest_path = r"C:\logs\batch_jobs\job1\manifest.json"
        retry_path = r"C:\logs\batch_jobs\job1\retry_parts\retry1\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=manifest_path,
            manifest={
                "mode": "translation",
                "job_name": "batches/parent",
                "last_check_summary": {"safety_level": "warn"},
                "last_check_report_path": r"C:\logs\batch_jobs\job1\check_failures.jsonl",
                "last_retry_manifest_path": retry_path,
            },
        )

        by_label = {command.label: command.command for command in commands}
        self.assertNotIn("生成补译包", by_label)
        self.assertIn("提交补译任务", by_label)
        self.assertIn("合并补译结果", by_label)
        self.assertIn("重新检查翻译结果", by_label)
        self.assertNotIn("写回翻译（仅可写回）", by_label)
        self.assertNotIn("同步修复失败项", by_label)
        self.assertNotIn("生成订正包", by_label)
        self.assertNotIn("预览订正结果", by_label)
        self.assertIn(retry_path, by_label["提交补译任务"])
        self.assertIn(retry_path, by_label["检查补译结果"])
        self.assertIn("--require-checked-retry", by_label["合并补译结果"])
        self.assertIn(retry_path, by_label["合并补译结果"])

    def test_translation_commands_include_split_child_submit_examples(self):
        child_one = r"C:\logs\batch_jobs\job1\split_parts\part01_of_02\manifest.json"
        child_two = r"C:\logs\batch_jobs\job1\split_parts\part02_of_02\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\logs\batch_jobs\job1\manifest.json",
            manifest={
                "mode": "translation",
                "job_name": "",
                "split_children": [child_one, child_two],
            },
        )

        by_label = {command.label: command.command for command in commands}
        self.assertIn("提交拆分包 01", by_label)
        self.assertIn("提交拆分包 02", by_label)
        self.assertIn(child_one, by_label["提交拆分包 01"])
        self.assertIn(child_two, by_label["提交拆分包 02"])

    def test_warn_without_existing_retry_includes_build_retry(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\logs\batch_jobs\job1\manifest.json",
            manifest={
                "mode": "translation",
                "job_name": "batches/parent",
                "last_check_summary": {"safety_level": "warn"},
            },
        )

        by_label = {command.label: command.command for command in commands}
        self.assertIn("生成补译包", by_label)
        self.assertIn("build-retry", by_label["生成补译包"])
        self.assertIn("RETRY_MANIFEST_PATH", by_label["提交补译任务"])

    def test_warn_retry_placeholder_is_shell_safe(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\logs\batch_jobs\job1\manifest.json",
            manifest={
                "mode": "translation",
                "job_name": "batches/parent",
                "last_check_summary": {"safety_level": "warn"},
            },
        )

        command_text = "\n".join(command.command for command in commands)
        self.assertIn("RETRY_MANIFEST_PATH", command_text)
        self.assertNotIn("<retry-manifest.json>", command_text)

    def test_retry_manifest_commands_merge_back_to_parent(self):
        retry_path = r"C:\logs\batch_jobs\job1\retry_parts\retry1\manifest.json"
        parent_path = r"C:\logs\batch_jobs\job1\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=retry_path,
            manifest={
                "mode": "translation",
                "job_name": "batches/retry",
                "retry_of_manifest": parent_path,
            },
        )

        by_label = {command.label: command.command for command in commands}
        self.assertIn("合并补译结果", by_label)
        self.assertIn("重新检查父任务", by_label)
        self.assertNotIn("写回翻译（仅可写回）", by_label)
        self.assertIn(parent_path, by_label["合并补译结果"])
        self.assertIn(retry_path, by_label["合并补译结果"])
        self.assertIn(retry_path, by_label["检查补译结果"])
        self.assertIn("--require-checked-retry", by_label["合并补译结果"])
        self.assertIn("usage-import", by_label["导入当前结果用量"])
        self.assertIn("usage-report", by_label["查看项目模型用量"])

    def test_revision_manifest_commands_use_revision_apply_flow(self):
        manifest_path = r"C:\logs\batch_jobs\rev1\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=manifest_path,
            manifest={"mode": "revision", "job_name": "batches/rev"},
        )

        by_label = {command.label: command.command for command in commands}
        self.assertIn("预览订正结果", by_label)
        self.assertNotIn("导入结构化润色提案", by_label)
        self.assertIn("写回订正（预览确认后）", by_label)
        self.assertNotIn("检查翻译结果", by_label)
        self.assertNotIn("写回翻译（仅可写回）", by_label)
        self.assertIn("preview-revisions", by_label["预览订正结果"])
        self.assertIn("apply-revisions", by_label["写回订正（预览确认后）"])
        self.assertIn("usage-import", by_label["导入当前结果用量"])
        self.assertIn("usage-report", by_label["查看项目模型用量"])

    def test_sync_revision_manifest_offers_local_recovery_commands(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path="fixture/sync_runs/run/manifest.json",
            manifest={"mode": "revision", "execution": "sync", "revision_checkpoint_version": 1},
        )
        recovery = [entry.command for entry in commands if " sync-revisions " in entry.command]
        self.assertEqual(len(recovery), 2)
        self.assertTrue(all("--resume" in command and "--apply" not in command for command in recovery))
        self.assertEqual(sum("--retry-unknown" in command for command in recovery), 1)
        self.assertNotIn("提交订正任务", [entry.label for entry in commands])

    def test_proposal_import_manifest_includes_reimport_command(self):
        proposal_path = r"C:\review\selected proposals.jsonl"
        corpus_manifest_path = r"D:\exports\revision_corpus_manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\logs\batch_jobs\rev1\manifest.json",
            manifest={
                "mode": "revision",
                "proposal_import": {
                    "proposal_path": proposal_path,
                    "corpus_manifest_path": corpus_manifest_path,
                },
            },
        )

        by_label = {command.label: command.command for command in commands}
        self.assertIn("导入结构化润色提案", by_label)
        self.assertIn("import-revision-proposals", by_label["导入结构化润色提案"])
        self.assertIn(proposal_path, by_label["导入结构化润色提案"])
        self.assertIn("--corpus-manifest", by_label["导入结构化润色提案"])
        self.assertIn(corpus_manifest_path, by_label["导入结构化润色提案"])

    def test_review_confirmation_templates_require_an_explicit_token(self):
        commands = build_cli_commands(
            python_exe="python", batch_script_path="gemini_translate_batch.py",
            manifest_path="review/manifest.json",
            manifest={"mode": "final_review", "execution_strategy": "sync"},
        )
        for key in ("final-review-run-sync", "project-analysis-generate"):
            templates = [item.command for item in commands if key in item.command]
            self.assertTrue(any("--retry-unknown" not in command for command in templates))
            self.assertTrue(any("--retry-unknown" in command and "<CONFIRMATION_TOKEN>" in command
                                for command in templates))

    def test_local_final_review_candidates_omit_cloud_submit(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\logs\batch_jobs\local-review\manifest.json",
            manifest={"mode": "revision", "submit_disabled": True},
        )
        labels = [command.label for command in commands]
        self.assertNotIn("提交订正任务", labels)
        self.assertIn("预览订正结果", labels)
        self.assertIn("写回订正（预览确认后）", labels)
    def test_applied_revision_manifest_omits_revision_apply_command(self):
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=r"C:\logs\batch_jobs\rev1\manifest.json",
            manifest={
                "mode": "revision",
                "job_name": "batches/rev",
                "revision_applied_at": "2026-06-25T20:00:00",
            },
        )

        labels = [command.label for command in commands]
        self.assertIn("预览订正结果", labels)
        self.assertNotIn("写回订正（预览确认后）", labels)

    def test_keyword_manifest_commands_use_export_keywords_flow(self):
        manifest_path = r"C:\logs\batch_jobs\kw1\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=manifest_path,
            manifest={"mode": "keyword_extraction", "job_name": "batches/kw"},
        )

        by_label = {command.label: command.command for command in commands}
        self.assertIn("查询关键词状态", by_label)
        self.assertIn("导出关键词报告", by_label)
        self.assertNotIn("检查翻译结果", by_label)
        self.assertNotIn("写回翻译（仅可写回）", by_label)
        self.assertIn("export-keywords", by_label["导出关键词报告"])
        self.assertIn("usage-import", by_label["导入当前结果用量"])
        self.assertIn("usage-report", by_label["查看项目模型用量"])
        self.assertIn(manifest_path, by_label["导出关键词报告"])

    def test_keyword_manifest_with_export_includes_merge_glossary_commands(self):
        manifest_path = r"C:\logs\batch_jobs\kw1\manifest.json"
        commands = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path=manifest_path,
            manifest={
                "mode": "keyword_extraction",
                "job_name": "batches/kw",
                "keyword_export": {
                    "jsonl_path": r"C:\logs\batch_jobs\kw1\keyword_candidates.jsonl",
                },
            },
        )

        by_label = {command.label: command.command for command in commands}
        self.assertIn("合并候选到 glossary（预览）", by_label)
        self.assertIn("合并候选到 glossary", by_label)
        self.assertIn("merge-keywords-to-glossary", by_label["合并候选到 glossary（预览）"])
        self.assertIn("--dry-run", by_label["合并候选到 glossary（预览）"])
        self.assertIn(manifest_path, by_label["合并候选到 glossary"])

    def test_build_diagnostics_context_idle_without_manifest(self):
        context = build_diagnostics_context(
            latest_manifest_path=None,
            manifest=None,
            batch_script_path="gemini_translate_batch.py",
            logs_dir=r"C:\logs\batch_jobs",
        )
        self.assertEqual(context.status, idle_diagnostics_context().status)
        command_labels = [command.label for command in context.commands]
        self.assertIn("查看项目模型用量", command_labels)
        self.assertEqual(len([c for c in context.commands if "model_config_migration.py" in c.command]), 3)

    def test_build_diagnostics_context_idle_when_latest_path_suppressed(self):
        context = build_diagnostics_context(
            latest_manifest_path=None,
            manifest=None,
            batch_script_path="gemini_translate_batch.py",
            logs_dir=r"C:\logs\batch_jobs",
            path_exists=lambda _path: True,
        )
        self.assertEqual(context.status, "idle")
        self.assertEqual(context.heading, idle_diagnostics_context().heading)

    def test_build_diagnostics_context_warns_when_latest_path_without_manifest(self):
        context = build_diagnostics_context(
            latest_manifest_path=r"C:\logs\batch_jobs\job1\manifest.json",
            manifest=None,
            batch_script_path="gemini_translate_batch.py",
            logs_dir=r"C:\logs\batch_jobs",
            path_exists=lambda _path: True,
        )
        self.assertEqual(context.status, "warning")
        self.assertIn("无法读取任务记录", context.heading)

    def test_migration_templates_are_available_without_a_batch_manifest(self):
        from providers.model_config_migration import build_parser
        contexts = [
            idle_diagnostics_context(batch_script_path="/tool dir/gemini_translate_batch.py"),
            sync_diagnostics_context(sync_script_path="/tool dir/gemini_translate.py"),
        ]
        groups = [context.commands for context in contexts]
        groups.append(build_cli_commands(python_exe="python", batch_script_path="/tool dir/gemini_translate_batch.py",
                                         manifest_path="", manifest={}))
        for commands in groups:
            selected = [c for c in commands if "providers/model_config_migration.py" in c.command]
            self.assertEqual(len(selected), 3)
            for entry in selected:
                parts = shlex.split(entry.command)
                self.assertEqual(parts[1], "/tool dir/providers/model_config_migration.py")
                args = build_parser().parse_args(parts[2:])
                self.assertEqual(str(args.config), "<CONFIG_COPY>")
                if args.action == "migrate":
                    self.assertTrue(args.stage_only)
                    self.assertEqual(args.expected_fingerprint, "<SOURCE_FINGERPRINT>")

    def test_migration_templates_run_outside_tool_directory(self):
        repo_root = Path(__file__).resolve().parents[3]
        commands = model_config_migration_commands(
            python_exe=Path(sys.executable).as_posix(),
            script_path=(repo_root / "gemini_translate_batch.py").as_posix(),
        )
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        environment["PYTHONIOENCODING"] = "utf-8"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config_path = directory / "config copy.json"
            original = (repo_root / "tests/fixtures/model_routing_legacy/gemini_batch.json").read_bytes()
            config_path.write_bytes(original)
            replacements = {"<CONFIG_COPY>": str(config_path)}
            reports = []
            for command in commands:
                command_text = command.command
                for placeholder, value in replacements.items():
                    command_text = command_text.replace(placeholder, quote_cli_arg(value))
                arguments = command_text if os.name == "nt" else shlex.split(command_text)
                completed = subprocess.run(
                    arguments, cwd=directory, env=environment,
                    capture_output=True, text=True, encoding="utf-8", timeout=30,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                report = json.loads(completed.stdout)
                reports.append(report)
                if len(reports) == 1:
                    self.assertEqual(config_path.read_bytes(), original)
                    replacements["<SOURCE_FINGERPRINT>"] = report["source_fingerprint"]
                elif len(reports) == 2:
                    self.assertIn("model_routing", json.loads(config_path.read_bytes()))
                    replacements["<MIGRATION_REPORT>"] = report["report_path"]
            self.assertEqual(len(reports), 3)
            self.assertEqual(config_path.read_bytes(), original)

    def test_sync_diagnostics_context_shows_sync_command(self):
        context = sync_diagnostics_context(
            sync_script_path=r"C:\tools\gemini_translate.py",
            python_exe=r"C:\Python\python.exe",
        )

        self.assertEqual(context.status, "ready")
        self.assertIn("同步翻译上下文", context.heading)
        self.assertEqual(len(context.commands), 4)
        self.assertIn("gemini_translate.py", context.commands[0].command)
        self.assertEqual(context.manifest_json_preview, "")

    def test_sync_diagnostics_context_shows_preview_plan_and_paths(self):
        manifest_path = r"C:\logs\sync_runs\run1\manifest.json"
        report_path = r"C:\logs\sync_runs\run1\preview.diff"
        context = sync_diagnostics_context(
            sync_script_path=r"C:\tools\gemini_translate.py",
            preview_manifest_path=manifest_path,
            preview_manifest={
                "translation_plan": {
                    "plan_fingerprint": "sync-fp",
                    "request_summaries": [{"request_id": "r1"}],
                },
                "translation_plan_diagnostics": {"request_count": 1},
                "report_path": "preview.diff",
            },
            path_exists=lambda path: path in {manifest_path, report_path},
        )
        self.assertEqual(context.status, "ready")
        self.assertTrue(any("sync-fp" in fact for fact in context.facts))
        self.assertEqual(len(context.paths), 2)
        self.assertIn("translation_plan", context.manifest_json_preview)

    def test_sync_diagnostics_context_warns_for_legacy_preview(self):
        context = sync_diagnostics_context(
            sync_script_path="gemini_translate.py",
            preview_manifest_path="manifest.json",
            preview_manifest={"report_path": "preview.diff"},
            path_exists=lambda _path: False,
        )
        self.assertEqual(context.status, "warning")
        self.assertIn("旧版兼容模式", context.message)

    def test_build_diagnostics_context_ready_with_manifest(self):
        manifest_path = r"C:\logs\batch_jobs\job1\manifest.json"
        package_dir = r"C:\logs\batch_jobs\job1"
        manifest = {
            "_manifest_path": manifest_path,
            "mode": "translation",
            "job_name": "batches/123",
            "job_state": "JOB_STATE_SUCCEEDED",
            "last_check_summary": {"safety_level": "safe"},
            "display_name": "demo-batch",
        }

        def path_exists(path: str) -> bool:
            return path in {
                manifest_path,
                join_directory_file(package_dir, "requests.jsonl"),
                join_directory_file(r"C:\logs\batch_jobs", "latest_manifest.txt"),
            }

        context = build_diagnostics_context(
            latest_manifest_path=manifest_path,
            manifest=manifest,
            batch_script_path="gemini_translate_batch.py",
            logs_dir=r"C:\logs\batch_jobs",
            path_exists=path_exists,
        )
        self.assertEqual(context.status, "ready")
        self.assertTrue(any("任务记录：" in fact for fact in context.facts))
        self.assertTrue(any("最近检查：可写回" in fact for fact in context.facts))
        self.assertTrue(any(entry.label == "批量请求" for entry in context.paths))
        self.assertTrue(context.commands)
        command_labels = {entry.label for entry in context.commands}
        self.assertIn("导入当前结果用量", command_labels)
        self.assertIn("查看项目模型用量", command_labels)
        self.assertIn('"mode": "translation"', context.manifest_json_preview)

    def test_build_diagnostics_context_warns_when_latest_differs(self):
        manifest_path = r"C:\logs\batch_jobs\job1\manifest.json"
        latest_path = r"C:\logs\batch_jobs\job2\manifest.json"
        context = build_diagnostics_context(
            latest_manifest_path=latest_path,
            manifest={"_manifest_path": manifest_path, "mode": "translation"},
            batch_script_path="gemini_translate_batch.py",
            logs_dir=r"C:\logs\batch_jobs",
            path_exists=lambda _path: True,
        )
        self.assertEqual(context.status, "warning")

    def test_collect_existing_report_paths_deduplicates_equivalent_windows_paths(self):
        package_dir = r"C:\logs\batch_jobs\job1"

        entries = collect_existing_report_paths(
            package_dir,
            {"last_check_report_path": r"c:/logs/batch_jobs/job1/check_failures.jsonl"},
            path_exists=lambda path: path.lower().endswith("check_failures.jsonl"),
        )
        duplicate_labels = [
            entry.label
            for entry in entries
            if entry.label in {"检查失败明细", "最近检查报告"}
        ]
        self.assertEqual(len(duplicate_labels), 1)

    def test_build_diagnostics_context_ready_when_latest_paths_equivalent(self):
        manifest_path = r"C:\logs\batch_jobs\job1\manifest.json"
        context = build_diagnostics_context(
            latest_manifest_path=r"c:/logs/batch_jobs/job1/manifest.json",
            manifest={"_manifest_path": manifest_path, "mode": "translation"},
            batch_script_path="gemini_translate_batch.py",
            logs_dir=r"C:\logs\batch_jobs",
            path_exists=lambda _path: True,
        )
        self.assertEqual(context.status, "ready")

    def test_isolated_renpy_run_commands_shown_only_for_renpy_without_apply(self):
        idle = idle_diagnostics_context(batch_script_path="gemini_translate_batch.py", engine="renpy")
        sync = sync_diagnostics_context(
            sync_script_path="gemini_translate.py",
            batch_script_path="gemini_translate_batch.py",
            engine="renpy",
        )
        built = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path="",
            manifest={},
            engine="renpy",
        )
        for group in (idle.commands, sync.commands, built):
            joined = "\n".join(item.command for item in group)
            self.assertIn("project-run-config", joined)
            self.assertIn("--project-root", joined)
            self.assertIn("--run-config", joined)
            for item in group:
                if any(flag in item.command for flag in ("--run-config", "--project-id", "--project-root")):
                    self.assertNotIn(" apply ", item.command)

        mv_idle = idle_diagnostics_context(batch_script_path="gemini_translate_batch.py", engine="rpgmaker_mv")
        sc_idle = idle_diagnostics_context(batch_script_path="gemini_translate_batch.py", engine="sugarcube")
        for ctx in (mv_idle, sc_idle):
            joined = "\n".join(item.command for item in ctx.commands)
            self.assertNotIn("project-run-config", joined)
            self.assertNotIn("--run-config", joined)

    def test_queue_commands_shown_only_for_renpy_without_apply(self):
        idle = idle_diagnostics_context(batch_script_path="gemini_translate_batch.py", engine="renpy")
        sync = sync_diagnostics_context(
            sync_script_path="gemini_translate.py",
            batch_script_path="gemini_translate_batch.py",
            engine="renpy",
        )
        built = build_cli_commands(
            python_exe="python",
            batch_script_path="gemini_translate_batch.py",
            manifest_path="",
            manifest={},
            engine="renpy",
        )
        for group in (idle.commands, sync.commands, built):
            joined = "\n".join(item.command for item in group)
            for cmd in ("queue-create", "queue-prepare", "queue-translate", "queue-check", "queue-start", "queue-status", "queue-pause", "queue-resume", "queue-stop", "queue-reorder", "queue-skip", "queue-retry"):
                self.assertIn(cmd, joined)
            for item in group:
                if "queue-" in item.command:
                    self.assertNotIn(" apply ", item.command)

        mv_idle = idle_diagnostics_context(batch_script_path="gemini_translate_batch.py", engine="rpgmaker_mv")
        sc_idle = idle_diagnostics_context(batch_script_path="gemini_translate_batch.py", engine="sugarcube")
        for ctx in (mv_idle, sc_idle):
            joined = "\n".join(item.command for item in ctx.commands)
            self.assertNotIn("queue-create", joined)
            self.assertNotIn("queue-prepare", joined)
            self.assertNotIn("queue-translate", joined)
            self.assertNotIn("queue-check", joined)


if __name__ == "__main__":
    unittest.main()
