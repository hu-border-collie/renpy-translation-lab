"""Freeze SugarCube scene requests for durable Sync and render offline HTML previews."""

import json
from dataclasses import asdict, dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from engine_adapters import SugarCubeAdapter, ValidatedTranslation
from engine_adapters.contracts import CandidateInventory, ProjectDiscovery
from engine_adapters.project_config import (
    DEFAULT_SUGARCUBE_GLOSSARY_INPUT_BUDGET,
    DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET,
)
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
from quality_review import glossary_matching
from quality_review import translation_plan as plans
from quality_review.translation_core import build_response_json_schema, partition_prompt_rows


_PROMPT_VERSION = 3
_RESPONSE_SCHEMA = build_response_json_schema()
_RESPONSE_SCHEMA_CHARS = len(plans.canonical_json(_RESPONSE_SCHEMA))
_BASE_REQUEST_DIGEST = "sugarcube_request_before_project_context_sha256"


@dataclass
class SugarCubePlanBuild(plans.PlanBuild):
    """Keep ordinary rows needed to apply fresh project context on derivation."""

    baseline_texts: dict[str, list]


@dataclass(frozen=True)
class _MacroSetting:
    text: str
    budget: int

    @cached_property
    def required_units(self):
        return macro_setting_budget(self.text, self.budget)["required_units_per_request"]


@dataclass
class _BlockFit:
    included: int
    used: int
    over_budget: list
    over_input: list
    cross_passage_rows_evicted: int
    same_passage_rows_evicted: int


def _context_units(context):
    return len(plans.canonical_json({"project_context": context})) - 1 if context else 0


def _macro_budget_fields(required, budget):
    return {"budget_per_request": budget, "required_units_per_request": required,
            "over_budget_units": max(0, required - budget)}


def macro_setting_budget(text: str, budget: int) -> dict[str, int]:
    """Use the translation preflight's exact serialized Setting cost before building a plan."""
    return _macro_budget_fields(_context_units({"setting": [text]}) if text else 0, budget)


def _output_estimate(rows):
    return len(plans.canonical_json({
        "translations": [
            {"id": row["occurrence_id"], "translation": row["text"]} for row in rows
        ],
    }))


def _input_estimate(instruction, prompt):
    return plans.estimate_context_tokens(instruction, prompt) + _RESPONSE_SCHEMA_CHARS


def _request_prompt(payload):
    """Project ordered scene rows to a provider payload with IDs only on targets."""
    rows = [{**row, "source_order": index} for index, row in enumerate(payload["texts"])]
    targets, context = partition_prompt_rows(rows, payload["expected_ids"], output_id_key="occurrence_id")
    references = [
        {
            **{key: value for key, value in ref.items() if key not in {"trigger_id", "texts"}},
            "texts": [
                {key: value for key, value in row.items() if key not in {"occurrence_id", "role"}}
                for row in ref.get("texts", ())
            ],
        }
        for ref in payload["references"]
    ]
    return plans.canonical_json({
        **{key: value for key, value in payload.items() if key not in {"texts", "references"}},
        "targets": targets, "context": context, "references": references,
    })


def _bounded_payload(payload, expected_ids, instruction, input_limit):
    """Keep target rows, then admit whole context entries by scene relevance."""
    expected = set(expected_ids)
    targets = [row for row in payload["texts"] if row["occurrence_id"] in expected]
    context = [row for row in payload["texts"] if row["occurrence_id"] not in expected]
    actions = {(row["passage_id"], row["action"]) for row in targets if row["action"] is not None}
    references = payload["references"]
    selected = {**payload, "expected_ids": list(expected_ids), "texts": targets, "references": []}
    if _input_estimate(instruction, _request_prompt(selected)) > input_limit:
        return None
    if _input_estimate(
        instruction, _request_prompt({**payload, "expected_ids": list(expected_ids)})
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
        if _input_estimate(instruction, _request_prompt(selected)) > input_limit:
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


def _ordinary_context_by_distance(payload):
    """Order removable rows by distance, starting outside all target passages."""
    rows = payload["texts"]
    expected = set(payload["expected_ids"])
    targets = [(i, row) for i, row in enumerate(rows) if row.get("occurrence_id") in expected]
    passages = {row["passage_id"] for _, row in targets}
    actions = {(row["passage_id"], row[key]) for _, row in targets
               for key in ("action", "trigger") if row[key] is not None}
    branches = {(row["passage_id"], arm["group"], arm["arm"])
                for _, row in targets for arm in row["branches"]}
    protected = {i for i, _ in targets}
    for index, target in targets:
        pid = target["passage_id"]
        for neighbours in (range(index - 1, -1, -1), range(index + 1, len(rows))):
            adjacent = next((i for i in neighbours if rows[i]["passage_id"] == pid), None)
            if adjacent is not None:
                protected.add(adjacent)

    ordinary = []
    for index, row in enumerate(rows):
        pid = row["passage_id"]
        if (index in protected
                or any((pid, row[key]) in actions for key in ("action", "trigger"))
                or any((pid, arm["group"], arm["arm"]) in branches for arm in row["branches"])):
            continue
        cross_passage = pid not in passages
        distance = (
            min(abs(index - i) for i, _ in targets) if cross_passage
            else min(abs(row["offset"] - target["offset"]) for _, target in targets
                     if target["passage_id"] == pid)
        )
        ordinary.append((cross_passage, distance, index))
    return sorted(ordinary, reverse=True)


def _fit_priority_context(payload, instruction, input_limit, blocks):
    """Admit complete high-priority entries before consuming ordinary context.

    Blocks are ordered by priority. An entry that cannot fit never displaces a
    row. Targets, references, and protected local rows stay fixed.
    """
    removable = _ordinary_context_by_distance(payload)
    context, details = {}, {}
    selected = payload
    evicted_indices = set()
    evicted = 0
    for name, (entries, budget) in blocks.items():
        admitted, over_budget, over_input = [], [], []
        used = 0
        prior_cost = _context_units(context)
        before_eviction = evicted
        for entry in entries:
            trial_block = [*admitted, entry]
            trial_context = {**context, name: trial_block}
            # The serialized delta includes JSON keys, delimiters and escaping.
            cost = _context_units(trial_context) - prior_cost
            if cost > budget:
                over_budget.append(entry)
                continue
            trial = {**selected, "project_context": trial_context}
            removed_indices = set()
            for _, _, index in removable[evicted:]:
                if _input_estimate(instruction, _request_prompt(trial)) <= input_limit:
                    break
                removed_indices.add(index)
                trial["texts"] = [
                    row for i, row in enumerate(payload["texts"])
                    if i not in removed_indices and i not in evicted_indices
                ]
            if _input_estimate(instruction, _request_prompt(trial)) > input_limit:
                over_input.append(entry)
                continue
            selected, context, admitted, used = trial, trial_context, trial_block, cost
            evicted_indices.update(removed_indices)
            evicted += len(removed_indices)
        cross = sum(row[0] for row in removable[before_eviction:evicted])
        details[name] = _BlockFit(
            len(admitted), used, over_budget, over_input, cross, evicted - before_eviction - cross,
        )
    return selected, details


def glossary_preflight(plan, budget):
    """Aggregate request-level match counts, omitted terms and input use."""
    fields = ("matched", "included", "estimated_units", "cross_passage_rows_evicted",
              "same_passage_rows_evicted", "truncated_by_budget", "truncated_by_input")
    totals = dict.fromkeys(fields, 0)
    omitted = set()
    for chunk in plan.chunks:
        if detail := chunk.context_window_spec.get("glossary"):
            for field in fields:
                totals[field] += detail[field]
            omitted.update(detail["omitted_terms"])
    return {"budget_per_request": budget, **totals, "omitted_terms": sorted(omitted)}


def macro_setting_preflight(plan, budget, file_status):
    """Summarize admission of the whole setting without exposing its text."""
    fields = ("included_requests", "estimated_units", "cross_passage_rows_evicted",
              "same_passage_rows_evicted", "over_budget_requests", "over_input_requests")
    summary = dict.fromkeys(fields, 0)
    required = 0
    for chunk in plan.chunks:
        if detail := chunk.context_window_spec.get("macro_setting"):
            for field in fields:
                summary[field] += detail[field]
            required = max(required, detail["required_units_per_request"])
    status = file_status
    if file_status == "ready":
        status = ("disabled" if budget == 0 else "over_budget" if summary["over_budget_requests"]
                  else "input_limited" if summary["over_input_requests"] else "included")
    return {
        "status": status, **_macro_budget_fields(required, budget),
        **summary,
    }


def _target_texts(payload):
    wanted = set(payload["expected_ids"])
    return [row for row in payload["texts"] if row.get("occurrence_id") in wanted]


def _fit_project_context(payload, instruction, input_limit, glossary, glossary_budget, macro):
    blocks = {}
    hits = []
    if glossary:
        hits = plans.retrieve_lexical_glossary_hits(
            _target_texts(payload), normalize_map=glossary.get("normalize_map"),
            preserve_terms=glossary.get("preserve_terms"),
            non_translatable_exact=glossary.get("non_translatable_exact"),
            case_sensitive=glossary.get("case_sensitive"),
        )
    if hits:
        hits.sort(key=lambda hit: (hit["kind"] == "normalize", hit["source"]))
        blocks["glossary"] = hits, glossary_budget
    if macro.text and macro.budget >= macro.required_units:
        blocks["setting"] = [macro.text], macro.budget
    selected, fit = _fit_priority_context(payload, instruction, input_limit, blocks) if blocks else (payload, {})
    diagnostics = {}
    if terms := fit.get("glossary"):
        diagnostics["glossary"] = {
            "matched": len(hits), "included": terms.included, "estimated_units": terms.used,
            "cross_passage_rows_evicted": terms.cross_passage_rows_evicted,
            "same_passage_rows_evicted": terms.same_passage_rows_evicted,
            "truncated_by_budget": len(terms.over_budget), "truncated_by_input": len(terms.over_input),
            "omitted_terms": [hit["source"] for hit in (*terms.over_budget, *terms.over_input)],
        }
    if macro.text:
        setting = fit.get("setting", _BlockFit(0, 0, [], [], 0, 0))
        diagnostics["macro_setting"] = {
            "included_requests": setting.included, "estimated_units": setting.used,
            "required_units_per_request": macro.required_units,
            "cross_passage_rows_evicted": setting.cross_passage_rows_evicted,
            "same_passage_rows_evicted": setting.same_passage_rows_evicted,
            "over_budget_requests": int(0 < macro.budget < macro.required_units),
            "over_input_requests": len(setting.over_input),
        }
    return selected, diagnostics


def _project_context_reuse_match(saved, current):
    """Match the exact pre-context roots while allowing refreshed project guidance."""
    def base_digest(request):
        return (request.get("transport_metadata", {}).get(_BASE_REQUEST_DIGEST)
                or payload_sha256(dict(request)))

    return base_digest(saved) == base_digest(current)


def _derive_request(
    parent: Mapping[str, Any],
    expected_ids: Sequence[str],
    suffix: str,
    kind: LineageKind,
    *,
    glossary=None,
    glossary_budget=DEFAULT_SUGARCUBE_GLOSSARY_INPUT_BUDGET,
    input_limit=None,
    baseline_texts=None,
    macro=None,
) -> dict[str, Any]:
    """Project a new child from frozen context without exposing demoted target IDs."""
    request = plans.TranslationRequest.from_dict(parent)
    payload = json.loads(request.user_prompt)
    selected = set(expected_ids)
    if not selected or list(expected_ids) != [
        item for item in request.expected_ids if item in selected
    ]:
        raise ValueError("sugarcube.sync.invalid_retry_scope")
    if "targets" in payload:
        payload["texts"] = sorted(
            [*payload.pop("targets"), *payload.pop("context")], key=lambda row: row["source_order"],
        )
    payload["expected_ids"] = list(expected_ids)
    if "project_context" in payload and glossary is None and macro is None:
        # Retries can only use entries present in the immutable parent prompt.
        target_text = "\n".join(row["text"] for row in _target_texts(payload))
        context = payload["project_context"]
        saved_hits = context.pop("glossary", [])
        if request.transport_metadata.get(plans.GLOSSARY_MATCHING_VERSION_KEY):
            overrides = request.transport_metadata.get("glossary_case_sensitive", {})
            terms = [glossary_matching.GlossaryTerm(
                hit["source"], hit["target"], hit["kind"], overrides.get(hit["source"]),
            ) for hit in saved_hits]
            glossary_hits = [term.as_hit() for term in glossary_matching.matched_terms(target_text, terms)]
        else:
            glossary_hits = [hit for hit in saved_hits if hit["source"] in target_text]
        if glossary_hits:
            context["glossary"] = glossary_hits
        if not context:
            payload.pop("project_context")
    if glossary is not None or macro is not None:
        payload.pop("project_context", None)
        if baseline_texts and parent["request_id"] in baseline_texts:
            payload["texts"] = baseline_texts[parent["request_id"]]
        payload, _ = _fit_project_context(
            payload, request.system_instruction, input_limit, glossary, glossary_budget, macro or _MacroSetting("", 0),
        )
    prompt = _request_prompt(payload)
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
        glossary: Mapping[str, Any] | None = None,
        glossary_input_budget: int = DEFAULT_SUGARCUBE_GLOSSARY_INPUT_BUDGET,
        macro_setting: str = "",
        macro_setting_input_budget: int = DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET,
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
            "object with a translations array, one id and translation for each row in targets. "
            "Copy its occurrence_id into id; the IDs must match expected_ids. Use context and "
            "references as read-only guidance. Translate a choice label using its own text; use "
            "destination prose only to understand the choice. Use branch paths, trigger labels "
            "and literal assignments to keep choices consistent with their outcomes. "
            "Preserve all placeholders verbatim and in order. Do not add markup. "
            "Adapt ordinary body punctuation naturally, e.g. the baker's \"note\" → 面包师的“便条”."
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
        macro = _MacroSetting(macro_setting, macro_setting_input_budget)
        baseline_texts = {}
        doc = self.project.source_documents[0]
        for scene in preview.requests:
            payload = scene.to_dict()
            for key in ("request_id", "retry_of", "context_omitted"):
                payload.pop(key)
            for row in payload["texts"]:
                row.pop("role")
            for selected, output_estimate in _fit_request(
                payload, scene.expected_ids, instruction, input_limit, max_output_tokens
            ):
                expected = selected["expected_ids"]
                units = [self.occurrences[item].unit for item in expected]
                chunk_index = len(chunks) + 1
                chunk_id = plans.build_chunk_id(doc.file_rel_path, chunk_index)
                prompt = _request_prompt(selected)
                input_estimate = _input_estimate(instruction, prompt)
                request = _fingerprint(plans.TranslationRequest(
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
                ))
                baseline = selected
                selected, diagnostics = _fit_project_context(
                    selected, instruction, input_limit, glossary, glossary_input_budget, macro,
                )
                if selected is not baseline:
                    if selected["texts"] != baseline["texts"]:
                        baseline_texts[request.request_id] = baseline["texts"]
                    prompt = _request_prompt(selected)
                    input_estimate = _input_estimate(instruction, prompt)
                    hits = selected.get("project_context", {}).get("glossary", [])
                    glossary_metadata = {}
                    if hits:
                        overrides = glossary_matching.case_overrides((glossary or {}).get("case_sensitive"))
                        glossary_metadata = {
                            plans.GLOSSARY_MATCHING_VERSION_KEY: glossary_matching.VERSION,
                            "glossary_case_sensitive": {hit["source"]: overrides[hit["source"]]
                                                       for hit in hits if hit["source"] in overrides},
                        }
                    request = _fingerprint(replace(
                        request, user_prompt=prompt,
                        capability_requirements={
                            **request.capability_requirements, "context_budget_tokens": input_estimate,
                        },
                        transport_metadata={_BASE_REQUEST_DIGEST: payload_sha256(request.to_dict()), **glossary_metadata},
                    ))
                chunks.append(plans.PlanChunk(
                    chunk_id, chunk_index, doc.file_rel_path, doc.file_path,
                    [unit.line for unit in units], expected, sum(len(unit.text) for unit in units),
                    {
                        "passage_id": selected["passage_id"], "scene": selected["scene"],
                        "input_token_estimate": input_estimate, "output_token_estimate": output_estimate,
                        "scene_context_omitted": scene.context_omitted,
                        "token_context_omitted": len(payload["texts"]) + len(payload["references"])
                        - len(selected["texts"]) - len(selected["references"]),
                        **diagnostics,
                    },
                ))
                requests.append(request)
        plan = plans.TranslationPlan(
            plans.PLAN_SCHEMA_VERSION, plan_id, "", self.source_identity, config_fingerprint,
            profile, plans.STRATEGY_SYNC, asdict(scene_budget), policy, chunks,
            [request.summary() for request in requests],
        )
        plan.plan_fingerprint = plans.refresh_plan_fingerprint(plan.to_dict())["plan_fingerprint"]
        return SugarCubePlanBuild(plan, requests, baseline_texts)

    def for_targets(self, ids):
        """Plan a subset of the reviewed source while preserving its identity."""
        if not ids or not set(ids) <= self.occurrences.keys():
            raise ValueError("SugarCube supplement targets are outside the reviewed scope.")
        subset = SugarCubeSync(self.adapter, self.project, self.inventory,
                              [row.candidate_id for key, row in self.occurrences.items() if key in ids],
                              material_identity=self.source_identity["material_identity"])
        if subset.occurrences.keys() != set(ids):
            raise ValueError("SugarCube supplement target identity changed.")
        return subset

    def matches_source_identity(self, frozen, *, allow_output_change=False):
        """Allow a different release path only for local review and export."""
        if allow_output_change:
            frozen = {**frozen, "material_identity": {
                **frozen["material_identity"], "output_html": self.source_identity["material_identity"]["output_html"],
            }}
        return frozen == self.source_identity

    def _check_plan_scope(self, store, *, allow_output_change=False):
        plan = store.get_plan(verify_hash=True)["plan"]
        plans.validate_plan_fingerprint(plan)
        if (
            plan["execution_strategy"] != plans.STRATEGY_SYNC
            or plan["context_policy"].get("prompt_version") not in (1, 2, _PROMPT_VERSION)
        ):
            raise ValueError("sugarcube.sync.incompatible_plan")
        if not self.matches_source_identity(plan["source_identity"], allow_output_change=allow_output_change):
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
        glossary: Mapping[str, Any] | None = None,
        glossary_input_budget: int = DEFAULT_SUGARCUBE_GLOSSARY_INPUT_BUDGET,
        baseline_texts: Mapping[str, list] | None = None,
        macro_setting: str | None = None,
        macro_setting_input_budget: int = DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET,
        dispatch_guard=None,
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
            if report["resume_allowed"] and dispatch_guard is not None:
                dispatch_guard()
            if (report["resume_allowed"] and model_profile_snapshot is not None
                    and store.get_plan()["plan"]["model_profile_snapshot"]
                    != plans.redact_sensitive(model_profile_snapshot)):
                return {**report, "resume_allowed": False, "profile": "stale",
                        "reasons": ["model_profile_changed"]}
            return report

        def reuse_child_builder(store):
            policy = store.get_plan()["plan"]["context_policy"]
            available = policy["context_window_tokens"] - policy["max_output_tokens"]
            return partial(
                _derive_request, glossary=glossary, glossary_budget=glossary_input_budget,
                input_limit=min(available, policy.get("input_budget_tokens", available)),
                baseline_texts=baseline_texts,
                macro=_MacroSetting(macro_setting, macro_setting_input_budget) if macro_setting is not None else None,
            )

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
            reuse_request_matcher=_project_context_reuse_match,
            reuse_child_builder_factory=reuse_child_builder,
            default_policy=default_policy,
        )

    def validated_results(self, store: SyncRunStore) -> list[ValidatedTranslation]:
        """Return only complete, source-bound and structurally valid translations."""
        if store.get_run()["status"] != RunStatus.COMPLETED.value:
            raise ValueError("sugarcube.sync.run_incomplete")
        return self.validated_winners(store, require_complete=True)

    def validated_winners(self, store, *, require_complete=False):
        """Read only integrity-checked winners, including those in a partial run."""
        return self.validate_stored_translations(self.stored_translations(store, require_complete=require_complete))

    def stored_translations(self, store, *, require_complete=False, allow_output_change=False):
        """Read provider winners without changing their provenance or applying manual edits."""
        self._check_plan_scope(store, allow_output_change=allow_output_change)
        self._live_documents()
        if store.verify_integrity():
            raise ValueError("sugarcube.sync.run_integrity")
        results = {item["item_id"]: item for item in store.list_item_results()}
        if not results.keys() <= self.occurrences.keys() or (
            require_complete and results.keys() != self.occurrences.keys()
        ):
            raise ValueError("sugarcube.sync.result_scope_changed")
        translations = {}
        for item, row in results.items():
            translation = json.loads(row["translation_payload_json"])
            if (
                not isinstance(translation, str) or not translation.strip()
                or payload_sha256(translation) != row["translation_digest"]
            ):
                raise ValueError("sugarcube.sync.invalid_result")
            translations[item] = translation
        return translations

    def validate_stored_translations(self, translations):
        """Run adapter structure validation on the effective text for each stored target."""
        validated = []
        for item, occurrence in self.occurrences.items():
            if item not in translations:
                continue
            translation = translations[item]
            validation = self.adapter.validate_translation(occurrence, translation)
            if validation.status != "pass":
                raise ValueError(f"sugarcube.sync.invalid_result: {occurrence.candidate_id} "
                                 f"({', '.join(validation.reason_codes)})")
            validated.append(ValidatedTranslation(occurrence, translation, validation))
        return validated

    def render_preview(self, store: SyncRunStore) -> bytes:
        """Recheck a complete run against its original HTML and return preview bytes."""
        validated = self.validated_results(store)
        return self.adapter.render_html(self.project, validated, self._live_documents())
