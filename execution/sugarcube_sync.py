"""Freeze SugarCube scene requests for durable Sync and render offline HTML previews."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from engine_adapters import SugarCubeAdapter, ValidatedTranslation
from engine_adapters.contracts import CandidateInventory, ProjectDiscovery
from engine_adapters.sugarcube_requests import (
    SugarCubeRequestBudget,
    build_sugarcube_request_preview,
)
from execution.sync_retry_policy import ExecutorPolicy
from execution.sync_run_contracts import LineageKind, RunStatus, payload_sha256
from execution.sync_run_service import (
    ProductionSyncBackendAdapter,
    SyncRunService,
    default_freshness_report,
)
from execution.sync_run_store import SyncRunStore
from quality_review import translation_plan as plans
from quality_review.translation_core import build_response_json_schema


_PROMPT_VERSION = 1
_RESPONSE_SCHEMA = build_response_json_schema()
_RESPONSE_SCHEMA_CHARS = len(plans.canonical_json(_RESPONSE_SCHEMA))


def _output_estimate(rows):
    return len(plans.canonical_json({
        "translations": [
            {"id": row["occurrence_id"], "translation": row["text"]} for row in rows
        ],
    }))


def _input_estimate(instruction, prompt):
    return plans.estimate_context_tokens(instruction, prompt) + _RESPONSE_SCHEMA_CHARS


def _bounded_payload(payload, expected_ids, instruction, input_limit):
    """Keep target rows, then admit whole context entries by scene relevance."""
    expected = set(expected_ids)
    targets = [row for row in payload["texts"] if row["occurrence_id"] in expected]
    context = [row for row in payload["texts"] if row["occurrence_id"] not in expected]
    actions = {(row["passage_id"], row["action"]) for row in targets if row["action"] is not None}
    references = payload["references"]
    selected = {**payload, "expected_ids": list(expected_ids), "texts": targets, "references": []}
    if _input_estimate(instruction, plans.canonical_json(selected)) > input_limit:
        return None
    if _input_estimate(
        instruction, plans.canonical_json({**payload, "expected_ids": list(expected_ids)})
    ) <= input_limit:
        return {**payload, "expected_ids": list(expected_ids)}

    def priority(entry):
        _, row = entry
        action = (row.get("source_passage_id", row["passage_id"]), row["action"])
        return (
            0 if row["kind"] in ("macro_label", "wiki_label", "wiki_bare") and action in actions
            else 1 if row["kind"] == "caller" or action in actions
            else 2
        )

    entries = [("texts", row) for row in context] + [("references", ref) for ref in references]
    for key, entry in sorted(entries, key=priority):
        selected[key].append(entry)
        if _input_estimate(instruction, plans.canonical_json(selected)) > input_limit:
            selected[key].pop()
    source_order = {row["occurrence_id"]: i for i, row in enumerate(payload["texts"])}
    selected["texts"].sort(key=lambda row: source_order[row["occurrence_id"]])
    selected["references"].sort(key=references.index)
    return selected


def _fit_request(payload, expected_ids, instruction, input_limit, max_output_tokens):
    expected = set(expected_ids)
    targets = [row for row in payload["texts"] if row["occurrence_id"] in expected]
    output = _output_estimate(targets)
    if output <= max_output_tokens:
        selected = _bounded_payload(payload, expected_ids, instruction, input_limit)
        if selected is not None:
            yield selected, output
            return
    if len(expected_ids) == 1:
        raise ValueError("sugarcube.sync.target_exceeds_token_budget")
    mid = len(expected_ids) // 2
    groups = [
        (row["passage_id"], "action", row["action"]) if row["action"] is not None
        else (row["passage_id"], "branch", row["branches"]) if row["branches"]
        else (row["passage_id"], "text", row["offset"])
        for row in targets
    ]
    boundaries = [index for index in range(1, len(groups)) if groups[index - 1] != groups[index]]
    if boundaries:
        mid = min(boundaries, key=lambda index: abs(index - mid))
    for group in (expected_ids[:mid], expected_ids[mid:]):
        yield from _fit_request(payload, group, instruction, input_limit, max_output_tokens)


def _fingerprint(request):
    request.prompt_fingerprint, request.request_fingerprint = plans.recompute_request_fingerprints(
        request
    )
    return request


def _derive_request(
    parent: Mapping[str, Any],
    expected_ids: Sequence[str],
    suffix: str,
    kind: LineageKind,
) -> dict[str, Any]:
    """Narrow the frozen return set while retaining every scene row and reference."""
    request = plans.TranslationRequest.from_dict(parent)
    payload = json.loads(request.user_prompt)
    selected = set(expected_ids)
    if not selected or list(expected_ids) != [
        item for item in request.expected_ids if item in selected
    ]:
        raise ValueError("sugarcube.sync.invalid_retry_scope")
    payload["expected_ids"] = list(expected_ids)
    prompt = plans.canonical_json(payload)
    return _fingerprint(replace(
        request,
        request_id=request.request_id + suffix,
        chunk_id=request.chunk_id + suffix,
        expected_ids=list(expected_ids),
        user_prompt=prompt,
        capability_requirements={
            **request.capability_requirements,
            "context_budget_tokens": _input_estimate(request.system_instruction, prompt),
        },
        transport_metadata={
            **request.transport_metadata,
            "retry_parent_request_id": request.request_id,
            "retry_parent_chunk_id": request.chunk_id,
            "retry_lineage_kind": kind.value,
            "retry_item_ids": list(expected_ids),
        },
    )).to_dict()


class SugarCubeSync:
    """Bind the approved source snapshot for planning, resume and read-only rendering."""

    def __init__(
        self,
        adapter: SugarCubeAdapter,
        project: ProjectDiscovery,
        inventory: CandidateInventory,
        approved_ids: Sequence[str],
        *,
        material_identity: Mapping[str, Any] | None = None,
    ):
        self.adapter = adapter
        self.project = project
        self.inventory = inventory
        self.approved_ids = tuple(approved_ids)
        self.occurrences = {
            row.occurrence_id: row
            for row in adapter.extract_occurrences(project, inventory, self.approved_ids)
        }
        self.source_identity = plans.SourceIdentity(
            engine=project.engine,
            adapter_version=project.adapter_version,
            project_identity_digest=project.project_snapshot_fingerprint,
            source_snapshot_fingerprint=project.source_fingerprint,
            file_digests={doc.file_rel_path: doc.sha256 for doc in project.source_documents},
            material_identity=dict(material_identity or {}),
        ).to_dict()

    def build_plan(
        self,
        *,
        context_window_tokens: int,
        max_output_tokens: int,
        input_budget_tokens: int | None = None,
        scene_budget: SugarCubeRequestBudget = SugarCubeRequestBudget(),
        request_grouping: str = "scene",
        model_profile_snapshot: Mapping[str, Any] | None = None,
    ) -> plans.PlanBuild:
        """Freeze prompts with the selected grouping and input and output budgets."""
        if (
            type(context_window_tokens) is not int
            or type(max_output_tokens) is not int
            or not 0 < max_output_tokens < context_window_tokens
            or (input_budget_tokens is not None
                and (type(input_budget_tokens) is not int or input_budget_tokens <= 0))
        ):
            raise ValueError("sugarcube.sync.invalid_token_budget")
        input_limit = context_window_tokens - max_output_tokens
        if input_budget_tokens is not None:
            input_limit = min(input_limit, input_budget_tokens)
        preview = build_sugarcube_request_preview(
            self.adapter, self.project, self.inventory, self.approved_ids, budget=scene_budget,
            grouping=request_grouping,
        )
        if preview.deferred:
            raise ValueError("sugarcube.sync.target_exceeds_scene_budget")
        if not preview.requests:
            raise ValueError("sugarcube.sync.no_targets")
        instruction = (
            f"Translate the SugarCube text into {self.project.target_language}. Return a JSON "
            "object with a translations array, one id and translation for each expected_ids "
            "entry. All other rows and references are read-only. Use the branch paths, "
            "trigger labels and literal assignments to keep each choice consistent with its own "
            "outcome. Preserve every placeholder and its exact spelling. Do not add markup."
        )
        policy = {
            "prompt_version": _PROMPT_VERSION,
            "context_window_tokens": context_window_tokens,
            "max_output_tokens": max_output_tokens,
            "scene_budget": asdict(scene_budget),
            "request_grouping": request_grouping,
        }
        if input_budget_tokens is not None:
            policy["input_budget_tokens"] = input_budget_tokens
        profile = plans.redact_sensitive(dict(model_profile_snapshot or {}))
        config_fingerprint = plans.short_fingerprint(plans.canonical_json(policy))
        plan_id = "sugarcube:" + plans.short_fingerprint(plans.canonical_json([
            self.source_identity, policy, profile, [scene.request_id for scene in preview.requests],
        ]))
        chunks, requests = [], []
        doc = self.project.source_documents[0]
        for scene in preview.requests:
            payload = scene.to_dict()
            for key in ("request_id", "retry_of", "context_omitted"):
                payload.pop(key)
            # The ID list alone determines which rows can be returned. This lets
            # a durable child change its targets without altering frozen rows.
            for row in payload["texts"]:
                row.pop("role")
            for selected, output_estimate in _fit_request(
                payload, scene.expected_ids, instruction, input_limit, max_output_tokens
            ):
                expected = selected["expected_ids"]
                units = [self.occurrences[item].unit for item in expected]
                chunk_index = len(chunks) + 1
                chunk_id = plans.build_chunk_id(doc.file_rel_path, chunk_index)
                prompt = plans.canonical_json(selected)
                input_estimate = _input_estimate(instruction, prompt)
                chunks.append(plans.PlanChunk(
                    chunk_id, chunk_index, doc.file_rel_path, doc.file_path,
                    [unit.line for unit in units], expected, sum(len(unit.text) for unit in units),
                    {
                        "passage_id": selected["passage_id"],
                        "scene": selected["scene"],
                        "input_token_estimate": input_estimate,
                        "output_token_estimate": output_estimate,
                        "scene_context_omitted": scene.context_omitted,
                        "token_context_omitted": len(payload["texts"]) + len(payload["references"])
                        - len(selected["texts"]) - len(selected["references"]),
                    },
                ))
                requests.append(_fingerprint(plans.TranslationRequest(
                    plans.build_request_id(plan_id, chunk_id, expected), plan_id, chunk_id,
                    instruction, prompt, build_response_json_schema(), expected,
                    capability_requirements={
                        "structured_output": True,
                        "context_budget_tokens": input_estimate,
                        "estimate_method": plans.CONTEXT_TOKEN_ESTIMATE_METHOD,
                    },
                    generation_config={
                        **plans.default_generation_config(),
                        "max_output_tokens": max_output_tokens,
                    },
                )))
        plan = plans.TranslationPlan(
            plans.PLAN_SCHEMA_VERSION, plan_id, "", self.source_identity, config_fingerprint,
            profile, plans.STRATEGY_SYNC, asdict(scene_budget), policy, chunks,
            [request.summary() for request in requests],
        )
        plan.plan_fingerprint = plans.refresh_plan_fingerprint(plan.to_dict())["plan_fingerprint"]
        return plans.PlanBuild(plan, requests)

    def _check_plan_scope(self, store):
        plan = store.get_plan(verify_hash=True)["plan"]
        plans.validate_plan_fingerprint(plan)
        if (
            plan["execution_strategy"] != plans.STRATEGY_SYNC
            or plan["context_policy"].get("prompt_version") != _PROMPT_VERSION
        ):
            raise ValueError("sugarcube.sync.incompatible_plan")
        if plan["source_identity"] != self.source_identity:
            raise ValueError("sugarcube.sync.stale_source")
        targets = [item for chunk in plan["chunks"] for item in chunk["unit_ids"]]
        if len(targets) != len(self.occurrences) or set(targets) != self.occurrences.keys():
            raise ValueError("sugarcube.sync.approval_scope_changed")

    def _live_documents(self):
        try:
            live = self.adapter.read_live_documents(self.project)
        except (OSError, ValueError) as exc:
            raise ValueError("sugarcube.sync.stale_source") from exc
        if live != self.project.source_documents:
            raise ValueError("sugarcube.sync.stale_source")
        return live

    def _freshness(self, store):
        report = default_freshness_report(store)
        try:
            self._check_plan_scope(store)
            self._live_documents()
        except ValueError as exc:
            reason = str(exc)
            field = "source" if reason == "sugarcube.sync.stale_source" else "config"
            return {**report, "resume_allowed": False, field: "stale", "reasons": [reason]}
        return report

    def service(
        self,
        root_dir: str | Path,
        generate_once: Callable[[Mapping[str, Any], float], Mapping[str, Any]],
        *,
        model_profile_snapshot: Mapping[str, Any] | None = None,
        game_root: str | Path | None = None,
        pricing_config: Mapping[str, Any] | None = None,
        default_policy: ExecutorPolicy | None = None,
    ) -> SyncRunService:
        """Use the shared durable queue with an injected single-call model transport."""
        def resolve_items(_request, expected_ids):
            return [
                {"id": item, "text": self.occurrences[item].unit.text}
                for item in expected_ids
            ]

        def validate(item, translation):
            result = self.adapter.validate_translation(self.occurrences[item["id"]], translation)
            return result.status == "pass", next(iter(result.reason_codes), "")

        def validate_reuse(item_id, translation):
            return (item_id in self.occurrences and isinstance(translation, str)
                    and bool(translation.strip()) and validate({"id": item_id}, translation)[0])

        def freshness(store):
            report = self._freshness(store)
            if (report["resume_allowed"] and model_profile_snapshot is not None
                    and store.get_plan()["plan"]["model_profile_snapshot"]
                    != plans.redact_sensitive(model_profile_snapshot)):
                return {**report, "resume_allowed": False, "profile": "stale",
                        "reasons": ["model_profile_changed"]}
            return report

        return SyncRunService(
            root_dir,
            backend_factory=lambda _store: ProductionSyncBackendAdapter(
                generate_once, resolve_items, translation_validator=validate,
            ),
            derived_builder_factory=lambda _store: _derive_request,
            freshness_reporter=freshness,
            game_root=game_root,
            pricing_config=pricing_config,
            reuse_validator=validate_reuse,
            default_policy=default_policy,
        )

    def validated_results(self, store: SyncRunStore) -> list[ValidatedTranslation]:
        """Return only complete, source-bound and structurally valid translations."""
        if store.get_run()["status"] != RunStatus.COMPLETED.value:
            raise ValueError("sugarcube.sync.run_incomplete")
        self._check_plan_scope(store)
        self._live_documents()
        if store.verify_integrity():
            raise ValueError("sugarcube.sync.run_integrity")
        results = {item["item_id"]: item for item in store.list_item_results()}
        if results.keys() != self.occurrences.keys():
            raise ValueError("sugarcube.sync.result_scope_changed")
        validated = []
        for item, occurrence in self.occurrences.items():
            row = results[item]
            translation = json.loads(row["translation_payload_json"])
            if (
                not isinstance(translation, str) or not translation.strip()
                or payload_sha256(translation) != row["translation_digest"]
            ):
                raise ValueError("sugarcube.sync.invalid_result")
            validation = self.adapter.validate_translation(occurrence, translation)
            if validation.status != "pass":
                raise ValueError("sugarcube.sync.invalid_result")
            validated.append(ValidatedTranslation(occurrence, translation, validation))
        return validated

    def render_preview(self, store: SyncRunStore) -> bytes:
        """Recheck a complete run against its original HTML and return preview bytes."""
        validated = self.validated_results(store)
        return self.adapter.render_html(self.project, validated, self._live_documents())
