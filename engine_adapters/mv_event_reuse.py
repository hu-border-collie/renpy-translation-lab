"""Conservative MV click-event equivalence, independent of provider scheduling."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import re

from .coverage import digest_json


@dataclass(frozen=True)
class EventReuse:
    """Selected primary IDs only. Mirrors remain owned by their choice."""

    members: dict[str, tuple[str, ...]]
    event_groups: int
    page_groups: int
    map_count: int
    conflicts: int

    def binding(self):
        """Include canonical membership in the shared plan fingerprint."""
        return {"version": 1, "members": {k: list(v) for k, v in self.members.items()}}


def _event_key(event, index):
    # Never strip user-supplied identifiers or treat dynamic event-relative
    # scripts, self switches and implicit bubble targets as interchangeable.
    if (event.get("id") != index or event.get("name") != f"EV{index:03d}"
            or event.get("note") or not event.get("pages")):
        return None
    for page in event["pages"]:
        if page.get("conditions", {}).get("selfSwitchValid"):
            return None
        for cmd in page["list"]:
            code, params = cmd["code"], cmd["parameters"]
            if code not in {0, 101, 102, 108, 117, 122, 201, 230, 231, 232, 235, 242, 246,
                            250, 251, 355, 356, 401, 402, 403, 404}:
                return None
            if code == 355 and (not params or not isinstance(params[0], str) or not re.fullmatch(
                    r"""OrangeGreenworks\.activateAchievement\(['"]\w+['"]\);?""", params[0])):
                return None
            if code == 356 and (not params or not isinstance(params[0], str)
                                or params[0].partition(" ")[0] not in {
                                    "pic_camera", "createFilter", "setFilter", "CanvasFilter"}):
                return None
            if code == 122 and (len(params) < 5 or params[3] != 0):
                return None
            if code in (401, 102, 356) and any(
                    re.search(r"\\(?:pop\[(?![1-9]\d*\])|[vnp]\[)|_eventId|thisEvent", t, re.I)
                    for t in (params[0] if code == 102 else [params[0]])):
                return None
    return digest_json({k: v for k, v in event.items() if k not in {"id", "name", "x", "y"}})


def _existing_text(target, row):
    # A split predecessor may legitimately have written other offsets of
    # only one member when the user's explicit scope was asymmetric.
    values = [row.unit.current_translation]
    for path in row.locator.locator.get("mirror_paths", ()):
        value = target
        for component in path:
            value = value[component]
        values.append(value)
    return tuple(values)


def group_events(project, selected):
    """Compare complete source events before grouping matching selected offsets.

    Group identity depends on source and selection, never on pending status:
    after a split part commits, subsequent parts must retain the same map.
    """
    by_file = defaultdict(list)
    for row in selected:
        path = row.locator.locator["json_path"]
        if path[:1] == ["events"] and path[2:3] == ["pages"]:
            by_file[row.unit.file_rel_path].append(row)
    members = {}
    events, pages, maps = set(), set(), set()
    conflicts = 0
    targets = {d.file_rel_path: d for d in project.target_documents}
    for doc in project.source_documents:
        name = doc.file_rel_path
        if name not in by_file:
            continue
        source = json.loads(doc.content.decode("utf-8-sig"))["events"]
        target = json.loads(targets[name].content.decode("utf-8-sig"))
        keys = {}
        buckets = defaultdict(list)
        for row in by_file[name]:
            path = row.locator.locator["json_path"]
            index, page_index = path[1], path[3]
            event = source[index]
            page = event["pages"][page_index]
            first = page["list"][0]
            if (page.get("trigger") != 0 or first["code"] != 108
                    or first["parameters"] != ["click_activate!"]):
                continue
            if index not in keys:
                keys[index] = _event_key(event, index)
            if keys[index]:
                buckets[keys[index], tuple(path[2:])].append((index, row.unit.id, _existing_text(target, row)))
        for (key, offset), rows in buckets.items():
            if len(rows) < 2:
                continue
            rows.sort()
            if len({text for _, _, text in rows}) != 1:
                conflicts += 1
            members[rows[0][1]] = tuple(item for _, item, _ in rows[1:])
            events.add((name, key))
            pages.add((name, key, offset[1]))
            maps.add(name)
    return EventReuse(members, len(events), len(pages), len(maps), conflicts)
