import unittest

from foundation import doctor_recommendations as doctor_rec

from gui_qt.user_copy import (
    QUALITY_DELIVERY_NOTICE,
    QUALITY_REPORT_EXPORT_LABEL,
    TRANSLATION_PREFLIGHT_COPY,
    LITELLM_CACHE_COPY,
    MODEL_ROUTING_RUNTIME_COPY,
    REVISION_CORPUS_COPY,
    REVISION_PROPOSAL_COPY,
    check_status_label,
    doctor_mode_label,
    format_bootstrap_fact,
    format_final_review_failure_reasons,
    format_manifest_path_fact,
    format_quality_gate_fact,
    job_state_label,
    manifest_mode_label,
    quality_gate_label,
    recommendation_requires_attention,
    safety_level_label,
    translate_doctor_warning,
)


class GuiUserCopyTests(unittest.TestCase):
    def test_preflight_copy_includes_summary_placeholders(self):
        body = TRANSLATION_PREFLIGHT_COPY["body"]
        self.assertIn("{cost}", body)
        self.assertIn("{coverage}", body)
        self.assertIn("{quality}", body)
        self.assertEqual(TRANSLATION_PREFLIGHT_COPY["command_label"], "翻译预检")

    def test_revision_proposal_copy_covers_staged_selection_actions(self):
        self.assertIn("明确勾选", REVISION_PROPOSAL_COPY["selection_hint"])
        self.assertEqual(REVISION_PROPOSAL_COPY["selection_select_all"], "全选筛选中有效")
        self.assertEqual(REVISION_PROPOSAL_COPY["selection_clear"], "清空选择")

    def test_revision_corpus_copy_explains_read_only_gates_and_actions(self):
        self.assertIn("只读", REVISION_CORPUS_COPY["tooltip"])
        self.assertIn("环境检查", REVISION_CORPUS_COPY["gate_doctor"])
        self.assertIn("重新运行环境检查", REVISION_CORPUS_COPY["gate_doctor_stale"])
        self.assertIn("打开输出目录", REVISION_CORPUS_COPY["open_output_dir"])
        self.assertIn("复制路径", REVISION_CORPUS_COPY["copy_paths"])

    def test_safety_level_label_maps_known_values(self):
        self.assertEqual(safety_level_label("safe"), "可写回")
        self.assertEqual(safety_level_label("warn"), "需处理")
        self.assertEqual(safety_level_label("block"), "禁止写回")

    def test_check_status_label_distinguishes_applyable_from_deliverable(self):
        self.assertEqual(check_status_label("ready"), "可写回（无质量报警）")
        self.assertEqual(check_status_label("ready_with_warnings"), "可写回，有质量报警")
        self.assertEqual(check_status_label("blocked"), "禁止写回")

    def test_quality_gate_labels_and_facts(self):
        self.assertEqual(quality_gate_label("pass"), "无质量报警")
        self.assertEqual(quality_gate_label("needs_review"), "需人工复核")
        self.assertIn("报警 3", format_quality_gate_fact(
            {"decision": "needs_review", "warning_count": 3, "blocker_count": 1}
        ))
        self.assertIn("未确认 2", format_quality_gate_fact(
            {
                "decision": "needs_review",
                "warning_count": 3,
                "blocker_count": 1,
                "acknowledged_count": 1,
            }
        ))
        self.assertIn("可写回 ≠ 可交付", QUALITY_DELIVERY_NOTICE)
        self.assertEqual(QUALITY_REPORT_EXPORT_LABEL, "导出 HTML 报告")

    def test_safety_level_label_case_insensitive(self):
        self.assertEqual(safety_level_label("Safe"), "可写回")
        self.assertEqual(safety_level_label("WARN"), "需处理")
        self.assertEqual(safety_level_label("Block"), "禁止写回")

    def test_doctor_mode_label_maps_known_values(self):
        self.assertEqual(doctor_mode_label("can_generate_template"), "可生成翻译模板")
        self.assertEqual(doctor_mode_label("existing_tl_only"), "已有翻译模板")
        self.assertEqual(doctor_mode_label("blocked_missing_template"), "缺少模板且无法生成")

    def test_job_state_label_maps_known_values(self):
        self.assertEqual(job_state_label("JOB_STATE_SUCCEEDED"), "已完成")
        self.assertEqual(job_state_label("JOB_STATE_FAILED"), "失败")
        self.assertEqual(job_state_label("JOB_STATE_CANCELLED"), "已取消")
        self.assertEqual(job_state_label("JOB_STATE_EXPIRED"), "已过期")
        self.assertEqual(job_state_label("JOB_STATE_PENDING"), "排队中")
        self.assertEqual(job_state_label("JOB_STATE_RUNNING"), "处理中")

    def test_format_manifest_path_fact_uses_chinese_label(self):
        self.assertEqual(
            format_manifest_path_fact(r"C:\jobs\manifest.json"),
            r"任务记录：C:\jobs\manifest.json",
        )

    def test_translate_doctor_warning_maps_known_message(self):
        translated = translate_doctor_warning(
            "old/new line counts differ; string translation blocks may be malformed."
        )
        self.assertIn("界面字符串块", translated)

    def test_translate_doctor_warning_maps_model_routing_preflight(self):
        translated = translate_doctor_warning(
            "Model routing preflight [MODEL_PROFILE_INVALID] "
            "(sync/translation): invalid profile"
        )
        self.assertIn("模型路由启动前检查失败", translated)
        self.assertIn("MODEL_PROFILE_INVALID", translated)
        self.assertIn("sync", translated)
        self.assertIn("translation", translated)
        self.assertIn("invalid profile", translated)

    def test_manifest_mode_label_falls_back_for_empty_and_unknown(self):
        self.assertEqual(manifest_mode_label(""), "未知")
        self.assertEqual(manifest_mode_label("custom_mode"), "custom_mode")

    def test_format_bootstrap_fact_passthrough_unknown_key(self):
        self.assertEqual(format_bootstrap_fact("unknown_key", "42"), "unknown_key：42")  # noqa: RUF001

    def test_optional_doctor_recommendations_do_not_require_attention(self):
        optional_codes = [
            doctor_rec.BOOTSTRAP_RAG_OR_WARM_ON_BUILD,
            doctor_rec.ENABLE_RAG_FOR_CONSISTENCY,
            doctor_rec.ENABLE_SOURCE_INDEX_FOR_NEW_PROJECT,
        ]

        for code in optional_codes:
            with self.subTest(code=code):
                self.assertFalse(recommendation_requires_attention([code]))
        self.assertTrue(
            recommendation_requires_attention([doctor_rec.BOOTSTRAP_SOURCE_INDEX])
        )

    def test_ready_doctor_recommendation_codes_do_not_require_attention(self):
        ready_codes = [
            doctor_rec.START_INCREMENTAL_BATCH,
            doctor_rec.START_PENDING_BATCH,
            doctor_rec.SUBSTANTIALLY_COMPLETE,
            doctor_rec.NO_PENDING_LINES,
        ]
        for code in ready_codes:
            with self.subTest(code=code):
                self.assertFalse(recommendation_requires_attention([code]))

    def test_workflow_state_messages_match_primary_recommendation_copy(self):
        from gui_qt.user_copy import (
            DOCTOR_RECOMMENDATION_PRIMARY_MESSAGES,
            DOCTOR_WORKFLOW_STATE_MESSAGES,
        )

        for code, message in DOCTOR_WORKFLOW_STATE_MESSAGES.items():
            with self.subTest(code=code):
                self.assertEqual(message, DOCTOR_RECOMMENDATION_PRIMARY_MESSAGES[code])

    def test_coverage_unconfirmed_workflow_copy_is_not_a_completion_claim(self):
        from gui_qt.user_copy import DOCTOR_WORKFLOW_STATE_MESSAGES

        message = DOCTOR_WORKFLOW_STATE_MESSAGES[doctor_rec.COVERAGE_UNCONFIRMED]
        self.assertIn("覆盖未确认", message)
        self.assertIn("不能视为翻译完成", message)

    def test_model_routing_runtime_hint_states_frozen_route_exception(self):
        hint = MODEL_ROUTING_RUNTIME_COPY["settings_hint"]
        self.assertIn("新任务", hint)
        self.assertIn("冻结路由", hint)
        self.assertIn("不会改写", hint)

    def test_litellm_cache_copy_covers_fallback_and_failure_wording(self):
        reason = LITELLM_CACHE_COPY["fallback_reason"].format(
            directory="C:/Temp/renpy-translation-lab"
        )
        self.assertIn("回退到临时目录", reason)
        self.assertIn("C:/Temp/renpy-translation-lab", reason)
        self.assertIn("重启后可能不会保留", LITELLM_CACHE_COPY["save_status"])
        self.assertIn("写入失败", LITELLM_CACHE_COPY["save_failed_status"])
        failed_log = LITELLM_CACHE_COPY["save_failed_log"].format(
            error="denied"
        )
        self.assertIn("denied", failed_log)
        self.assertIn("缓存失败", failed_log)

    def test_final_review_failure_reason_copy_maps_stable_codes(self):
        text = format_final_review_failure_reasons(
            {"schema": 2, "duplicate_item": 1, "unknown_code": 1, "ignored": 0}
        )
        self.assertEqual(text, "同一词条重复 finding×1、结果 schema 不符×2、unknown_code×1")
        self.assertEqual(format_final_review_failure_reasons(None), "")
        self.assertEqual(format_final_review_failure_reasons({"schema": 0}), "")

    def test_user_copy_glossary_covers_canonical_and_near_synonym_terms(self):
        import gui_qt.user_copy as user_copy

        doc = user_copy.__doc__ or ""
        for term in (
            "批量翻译",
            "同步翻译",
            "翻译包",
            "任务记录",
            "复用结果新建任务",
            "诊断与运行日志",
            "订正",
            "润色提案",
            "修补",
            "补译",
        ):
            with self.subTest(term=term):
                self.assertIn(term, doc)

    def test_no_legacy_diagnostics_tab_label_in_gui_qt(self):
        import ast
        from pathlib import Path

        gui_root = Path(__file__).resolve().parents[3] / "gui_qt"
        legacy = "诊断与工具"
        hits = []
        for path in sorted(gui_root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            docstring_nodes: set[int] = set()
            if (
                tree.body
                and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Constant)
                and isinstance(tree.body[0].value.value, str)
            ):
                docstring_nodes.add(id(tree.body[0].value))
            for node in ast.walk(tree):
                if id(node) in docstring_nodes:
                    continue
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if legacy in node.value:
                        hits.append(f"{path.relative_to(gui_root)}:{getattr(node, 'lineno', 0)}")
        self.assertEqual(hits, [])

    def test_mv_and_sync_copy_avoid_raw_internal_jargon(self):
        from gui_qt.user_copy import DURABLE_SYNC_COPY, DURABLE_SYNC_RUN_COPY, MV_PROJECT_COPY

        forbidden = ("schema 1", "typed JSON path", "approved 行", "派生新运行")
        for mapping_name, mapping in (
            ("MV_PROJECT_COPY", MV_PROJECT_COPY),
            ("DURABLE_SYNC_COPY", DURABLE_SYNC_COPY),
            ("DURABLE_SYNC_RUN_COPY", DURABLE_SYNC_RUN_COPY),
        ):
            for key, value in mapping.items():
                values = value.values() if isinstance(value, dict) else (value,)
                for text in values:
                    if not isinstance(text, str):
                        continue
                    for term in forbidden:
                        self.assertNotIn(
                            term,
                            text,
                            msg=f"{mapping_name}[{key!r}] leaked internal term {term!r}",
                        )

    def test_workflows_alias_user_copy_and_avoid_inline_chinese_copy(self):
        import ast
        from pathlib import Path

        from gui_qt.user_copy import SYNC_TRANSLATION_STEP_COPY, TRANSLATION_WORKFLOW_STEP_COPY
        from gui_qt.workflows import sync_translation_workflow, translation_workflow

        self.assertIs(translation_workflow.STEP_TEXT, TRANSLATION_WORKFLOW_STEP_COPY)
        self.assertIs(sync_translation_workflow.STEP_COPY, SYNC_TRANSLATION_STEP_COPY)

        wf_path = Path(translation_workflow.__file__)
        tree = ast.parse(wf_path.read_text(encoding="utf-8"), filename=str(wf_path))
        docstring_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_nodes.add(id(node.body[0].value))

        inline_chinese: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if id(node) in docstring_nodes:
                continue
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if any("\u4e00" <= ch <= "\u9fff" for ch in node.value):
                    inline_chinese.append((getattr(node, "lineno", 0), node.value))
        self.assertEqual(inline_chinese, [])


if __name__ == "__main__":
    unittest.main()
