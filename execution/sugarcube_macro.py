"""Draft and publish a project-local SugarCube macro setting offline."""

from dataclasses import dataclass
from datetime import datetime
import difflib
from hashlib import sha256
from pathlib import Path
import re

import translator_runtime as runtime
from engine_adapters.coverage import default_coverage_review_path
from engine_adapters.project_config import (
    DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET, read_sugarcube_project_config,
)
from engine_adapters.sugarcube_markup import placeholder_spans
from execution.sugarcube_product import build_snapshot
from execution.sugarcube_sync import macro_setting_budget
from foundation import atomic_io
from foundation.config_store import read_json_object
from quality_review import keyword_glossary_merge, translation_plan


DEFAULT_MACRO_DRAFT_PATH = 'translation_context/sugarcube_macro_setting.draft.md'
_PUBLISH_TRANSACTION = 'sugarcube_macro_publish'
_PASSAGE_LIMIT = 3
_SENTENCE = re.compile(r'(?<=[.!?。！？])\s+')
_VOICE = re.compile(r'^["“「『]|^[\w][\w .’\'-]{0,32}:\s|\b(?:said|asked|whispered|replied|shouted|muttered|yelled)\b', re.I)
_FACT = re.compile(
    r'^(?!(?:He|Here|I|It|Overhead|She|That|There|They|This|We|You)\b)'
    r'[A-Z][\w’\'-]+(?:\s+[A-Z][\w’\'-]+){0,3}\s+(?:is|are|was|were)\s+'
    r'(?P<relation>the|a|an|known as|located|founded|home to)\b'
)
_DEFINITION = re.compile(
    r'^\s+(?:(?!(?:to|of|from|you|with|and|for|in|as|the)\b)[\w-]+\s+){0,3}'
    r'(?:entrance|station|ship|home|port|hub|capital|city|town|planet|colony|moon|district|headquarters|'
    r'kingdom|federation|species|company|organization|agency|leader|captain|commander|owner|'
    r'engineer|doctor|officer|pilot|member)\b', re.I,
)
_QUOTES = frozenset('"“”「」『』')
_SECTIONS = ('角色称呼与术语', '口吻线索（原句）', '世界观（原文明示，需核对）')


@dataclass(frozen=True)
class MacroWorkspace:
    """Validated draft, published file and budget for one project."""

    draft: Path
    target: Path
    glossary: Path
    budget: int


def macro_workspace(config, config_file, draft_path=None):
    """Resolve workspace assets without loading credentials or the translation runtime."""
    settings = read_sugarcube_project_config(config, config_file)
    root = settings.root
    if not root.is_dir():
        raise ValueError('SugarCube project directory does not exist.')
    sync = config.get('sync')
    configured = sync.get('macro_setting_file') if isinstance(sync, dict) else None
    if not isinstance(configured, str) or not configured.strip():
        configured = runtime.DEFAULT_SYNC_MACRO_SETTING_FILE
    target = Path(runtime.resolve_sync_macro_setting_path(root, configured))
    draft = Path(runtime.resolve_sync_macro_setting_path(root, draft_path or DEFAULT_MACRO_DRAFT_PATH))
    glossary = Path(keyword_glossary_merge.resolve_glossary_path_from_config(config, game_root=str(root))).resolve()
    reserved = {Path(config_file).resolve(), settings.source_html, settings.output_html,
                Path(default_coverage_review_path(root)).resolve(), glossary, root}
    if target == draft or target in reserved or draft in reserved or draft.suffix.casefold() != '.md':
        raise ValueError('Choose a separate project-local Markdown draft and a dedicated sync.macro_setting_file.')
    if any(path.exists() and not path.is_file() for path in (draft, target)):
        raise ValueError('The SugarCube macro draft and published setting must be regular files.')
    return MacroWorkspace(draft, target, glossary, settings.macro_setting_input_budget)


def _text(content):
    return content.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')


def _read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _digest(content):
    return sha256(content).hexdigest() if content is not None else None


def _lock(path):
    return atomic_io.exclusive_file_lock(path.with_name(path.name + '.lock'), timeout=0.5)


def save_macro_draft(workspace, text, expected_sha256):
    """Save edits only if the draft is still the version the caller opened."""
    with _lock(workspace.draft):
        if _digest(_read(workspace.draft)) != expected_sha256:
            raise ValueError('The macro draft changed or already exists. Reopen it or choose a new draft path.')
        atomic_io.atomic_write_text(workspace.draft, text.strip() + '\n' if text.strip() else '')


def _evidence(name, texts):
    voice, facts = [], []
    for text in texts:
        spoken = _VOICE.search(text)
        if spoken and len(text) <= 112 and len(voice) < 2 and not placeholder_spans(text):
            voice.append(f'[{name}] {text}')
        if spoken or _QUOTES.intersection(text):
            continue
        for sentence in _SENTENCE.split(text):
            if len(sentence) > 112 or placeholder_spans(sentence):
                continue
            claim = _FACT.match(sentence)
            if claim and len(facts) < 2 and (
                claim['relation'] in {'known as', 'located', 'founded', 'home to'}
                or _DEFINITION.match(sentence[claim.end():])
            ):
                facts.append(f'[{name}] {sentence}')
        if len(voice) == len(facts) == 2:
            break
    return voice, facts


def _sample(snapshot, glossary, requested_passages):
    passages = {}
    for row in snapshot.sync.occurrences.values():
        location = row.locator.locator
        pid = location['passage_id']
        if pid not in passages:
            passages[pid] = (location['passage_name'], [], [])
        _, texts, body = passages[pid]
        text = ' '.join(row.unit.text.split())
        texts.append({'text': text})
        if location['kind'] == 'body':
            body.append(text)
    requested = tuple(dict.fromkeys(requested_passages))
    if len(requested) > _PASSAGE_LIMIT:
        raise ValueError(f'Choose at most {_PASSAGE_LIMIT} reviewed passages.')
    selected = []
    for value in requested:
        pid = value if value in passages else next((key for key, rows in passages.items() if rows[0] == value), None)
        if pid is None:
            raise ValueError(f'No approved visible text for SugarCube passage {value!r}.')
        if pid not in selected:
            selected.append(pid)
    pool = selected or list(passages)
    evidence = {}
    for pid in pool:
        name, texts, body = passages[pid]
        hits = translation_plan.retrieve_lexical_glossary_hits(texts, **glossary)
        voice, facts = _evidence(name, body)
        evidence[pid] = (hits, voice, facts)
    if not selected:
        ranked = sorted(pool, key=lambda pid: -sum(bool(items) for items in evidence[pid]))
        for column in range(len(_SECTIONS)):
            pid = next((key for key in ranked if evidence[key][column]), None)
            if pid is not None and pid not in selected:
                selected.append(pid)
        selected.extend(pid for pid in ranked if pid not in selected)
        selected = selected[:_PASSAGE_LIMIT]
    return [(pid, passages[pid][0], evidence[pid]) for pid in selected]


def _render(sections):
    blocks = ['# Macro Setting']
    for title, lines in zip(_SECTIONS, sections):
        blocks.append('\n'.join([f'## {title}', *(f'- {line}' for line in lines)]))
    blocks.append('## 翻译要求\n- 沿用审定称呼，按原文判断口吻，保留变量、占位符和换行。')
    return '\n\n'.join(blocks) + '\n'


def build_macro_draft(config, config_file, workspace, *, passages=()):
    """Build an editable setting from reviewed visible text and approved glossary entries."""
    if workspace.draft.exists():
        raise ValueError('The macro draft already exists. Reopen it or choose a new draft path.')
    snapshot = build_snapshot(config, config_file, require_review=False)
    if snapshot.review_error:
        raise ValueError(f'SugarCube macro drafting requires a current coverage review. {snapshot.review_error}')
    glossary = (keyword_glossary_merge.normalize_glossary_data(read_json_object(workspace.glossary, 'glossary'))
                if workspace.glossary.is_file() else {})
    lexicon = {key: glossary.get(key) for key in ('normalize_map', 'preserve_terms', 'non_translatable_exact', 'case_sensitive')}
    sample = _sample(snapshot, lexicon, passages)
    if not sample:
        raise ValueError('The reviewed scope contains no visible text for a macro draft.')
    lines = [[], [], []]
    for _, _, (hits, _, _) in sample:
        for hit in hits:
            target = hit['target'] if hit['kind'] == 'normalize' else '保留原文'
            lines[0].append(f'{hit["source"]} → {target}')
    for position in range(2):
        for _, _, (_, voice, facts) in sample:
            lines[1].extend(voice[position:position + 1])
            lines[2].extend(facts[position:position + 1])
    limits = (4, 2, 2)
    choices = [list(dict.fromkeys(items))[:limit] for items, limit in zip(lines, limits)]
    sections = [[], [], []]
    limit = workspace.budget or DEFAULT_SUGARCUBE_MACRO_SETTING_INPUT_BUDGET
    for position in range(max(limits)):
        for items, section in zip(choices, sections):
            if position >= len(items):
                continue
            section.append(items[position])
            if macro_setting_budget(_render(sections).strip(), limit)['over_budget_units']:
                section.pop()
    save_macro_draft(workspace, _render(sections), None)
    return {
        'draft_path': str(workspace.draft),
        'sampled_passages': [{'passage_id': pid, 'passage_name': name} for pid, name, _ in sample],
        'evidence_counts': dict(zip(('terms', 'tone', 'world'), map(len, sections))),
    }


def review_macro_text(text, published, budget):
    """Live diff and exact preflight units for the bytes translation will read."""
    text = text.strip()
    published = published.strip()
    usage = macro_setting_budget(text, budget)
    diff = ''.join(difflib.unified_diff(
        (published + '\n' if published else '').splitlines(keepends=True),
        (text + '\n' if text else '').splitlines(keepends=True),
        fromfile='已发布', tofile='草稿',
    ))
    status = ('empty' if not text else 'disabled' if not budget else
              'over_budget' if usage['over_budget_units'] else 'ready')
    return {'status': status, 'can_publish': status == 'ready', 'budget': usage, 'diff': diff}


def _preview(workspace):
    draft = _read(workspace.draft)
    if draft is None:
        raise ValueError('Macro setting draft is missing. Generate it before opening a preview.')
    before = _read(workspace.target)
    text = _text(draft)
    published = _text(before) if before is not None else ''
    result = review_macro_text(text, published, workspace.budget)
    binding = {'draft_path': str(workspace.draft), 'target_path': str(workspace.target),
               'draft_sha256': _digest(draft), 'target_sha256': _digest(before), 'budget': workspace.budget}
    return text, published, before, {
        **result, **{key: binding[key] for key in ('draft_path', 'target_path', 'draft_sha256')},
        'target_exists': before is not None,
        'review_sha256': atomic_io.sha256_text(translation_plan.canonical_json(binding)),
    }


def preview_macro_draft(workspace):
    """Return a review receipt bound to the current draft, destination and preflight budget."""
    text, published, _, result = _preview(workspace)
    return {**result, 'draft': text, 'published': published}


def publish_macro_draft(workspace, review_sha256):
    """Revalidate the reviewed diff and retain the existing bytes before the atomic write."""
    with _lock(workspace.target):
        journal = workspace.target.with_name(workspace.target.name + '.publish.json')
        atomic_io.recover_atomic_write_transaction(journal, expected_transaction_kind=_PUBLISH_TRANSACTION,
                                                   verify_targets=True)
        text, published, before, result = _preview(workspace)
        if result['review_sha256'] != review_sha256:
            raise ValueError('Macro draft, destination or budget changed. Preview it again before publishing.')
        if not result['can_publish']:
            budget = result['budget']
            raise ValueError(f"Macro draft cannot be published ({result['status']}): requires "
                             f"{budget['required_units_per_request']} units, budget {budget['budget_per_request']}, "
                             f"over by {budget['over_budget_units']} units.")
        changed = text.strip() != published.strip()
        backup = ''
        if changed:
            writes = []
            expected = {workspace.target: _digest(before)}
            if before is not None:
                timestamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
                backup = workspace.target.with_name(f'{workspace.target.name}.bak-{timestamp}')
                writes.append((backup, before))
                expected[backup] = None
            writes.append((workspace.target, (text.strip() + '\n').encode('utf-8')))
            atomic_io.atomic_write_many_bytes(writes, journal_path=journal, transaction_kind=_PUBLISH_TRANSACTION,
                                              expected_preimages=expected)
        return {**result, 'status': 'published' if changed else 'unchanged', 'backup_path': str(backup)}
