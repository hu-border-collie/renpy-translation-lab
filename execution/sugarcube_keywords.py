"""Project reviewed SugarCube occurrences into the offline term screener."""

from engine_adapters.sugarcube_markup import placeholder_spans
from execution.sugarcube_codex import CodexExportResult, extract_codex_candidates
from quality_review.offline_keywords import ScreeningText, screen_terms

__all__ = ["CodexExportResult", "extract_codex_candidates", "screen_candidates"]


def _mask_placeholders(text):
    result = list(text)
    for start, stop in placeholder_spans(text):
        result[start:stop] = "\0" * (stop - start)
    return "".join(result)


def screen_candidates(occurrences):
    """Map reviewed occurrences to passage groups and serialize ranked candidates."""
    rows = tuple(occurrences)
    terms = screen_terms(
        ScreeningText(
            text=row.unit.text,
            group_id=row.locator.locator["passage_id"],
            scan_text=_mask_placeholders(row.unit.text),
        )
        for row in rows
    )
    candidates = []
    for term in terms:
        evidence_rows, locations, excerpts = [], [], []
        for evidence in term.evidence:
            row = rows[evidence.line_index]
            evidence_rows.append(row)
            location = row.locator.locator
            locations.append({"occurrence_id": row.occurrence_id, "source_locator": row.locator.to_dict(),
                              "passage_id": location["passage_id"], "passage_name": location["passage_name"]})
            excerpts.append(f"{location['passage_name']} · {evidence.excerpt}")
        candidates.append({
            "source": term.source, "suggested_target": "", "decision": "pending",
            "category": "other", "confidence": 0.0,
            "occurrences": term.occurrences, "passage_count": term.group_count,
            "evidence": " / ".join(excerpts), "evidence_items": excerpts, "source_locations": locations,
            "source_files": list(dict.fromkeys(row.unit.file_rel_path for row in evidence_rows)),
            "source_item_ids": [row.occurrence_id for row in evidence_rows],
        })
    return candidates
