"""Shared Qt widget renderer for task-page and host progress displays."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from gui_qt.reports.progress_display import (
    ProgressIdentity,
    UnifiedProgressSnapshot,
    coerce_progress_snapshot,
    format_progress_accessible_name,
    format_progress_bar_text,
    format_progress_fact_lines,
    matches_progress_identity,
    progress_bar_range_and_value,
    progress_visual_state,
)


def apply_progress_to_widgets(
    progress_bar: Any,
    state: object | None,
    *,
    label_widget: Any = None,
    facts_widget: Any = None,
    base_facts: Sequence[str] = (),
    expected_identity: ProgressIdentity | None = None,
) -> UnifiedProgressSnapshot | None:
    """Render one progress snapshot onto target Qt (or fake test) widgets.

    Returns the coerced snapshot if applied, or ``None`` if ignored due to an
    identity mismatch or cleared.
    """
    snapshot = coerce_progress_snapshot(state)
    if (
        expected_identity is not None
        and snapshot is not None
        and not matches_progress_identity(expected_identity, snapshot.identity)
    ):
        return None

    if snapshot is None or not snapshot.visible:
        progress_bar.setVisible(False)
        if label_widget is not None:
            label_widget.setVisible(False)
        if facts_widget is not None and base_facts:
            facts = [str(x).strip() for x in base_facts if str(x).strip()]
            if facts:
                facts_widget.setText("\n".join(facts))
        return snapshot

    min_v, max_v, val = progress_bar_range_and_value(snapshot)
    if hasattr(progress_bar, "setRange"):
        progress_bar.setRange(min_v, max_v)
    if max_v > 0 and hasattr(progress_bar, "setValue"):
        progress_bar.setValue(val)

    bar_text = format_progress_bar_text(snapshot)
    if hasattr(progress_bar, "setFormat"):
        progress_bar.setFormat(bar_text)
    if hasattr(progress_bar, "setAccessibleName"):
        progress_bar.setAccessibleName(format_progress_accessible_name(snapshot))

    if hasattr(progress_bar, "setProperty") and hasattr(progress_bar, "property"):
        visual_state = progress_visual_state(snapshot)
        changed = False
        if progress_bar.property("unifiedProgress") is not True:
            progress_bar.setProperty("unifiedProgress", True)
            changed = True
        if progress_bar.property("progressState") != visual_state:
            progress_bar.setProperty("progressState", visual_state)
            changed = True
        if changed:
            style_fn = getattr(progress_bar, "style", None)
            style = style_fn() if callable(style_fn) else None
            if style is not None:
                style.unpolish(progress_bar)
                style.polish(progress_bar)

    if label_widget is not None:
        label_widget.setText(bar_text)
        label_widget.setVisible(True)
    progress_bar.setVisible(True)

    if facts_widget is not None:
        fact_lines = format_progress_fact_lines(snapshot, base_facts=base_facts)
        facts_widget.setText("\n".join(fact_lines))

    return snapshot
