"""Offline project and binding checks for MV duplicate click areas."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from execution.mv_sync import build_snapshot, material_identity, require_material_fresh
from tests.support.mv_project import duplicate_hotspots, make_mv_project, write_mv_scope


class MvEventReuseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.file, self.config, self.rows = make_mv_project(self.root)
        duplicate_hotspots(self.config, self.file, self.rows)
        self.options = self.config['rpgmaker_mv']

    def snapshot(self):
        return build_snapshot(self.config, self.file, require_review=False)

    def test_binding_disabled_invalid_and_drift(self):
        snap = self.snapshot()
        self.assertEqual(snap.reuse_summary, dict(selected_positions=22, pending_positions=22,
            dispatch_items=14, reused_positions=8, event_groups=1, page_groups=2,
            map_count=1, conflict_groups=0))
        current = material_identity(snap)
        changed = deepcopy(current)
        changed['event_reuse']['members'].popitem()
        with self.assertRaisesRegex(ValueError, 'event_reuse'):
            require_material_fresh(changed, current)
        self.options['reuse_duplicate_events'] = False
        self.assertEqual(self.snapshot().pending_task_count, 22)
        self.assertNotIn('event_reuse', material_identity(self.snapshot()))
        self.options['reuse_duplicate_events'] = 'false'
        with self.assertRaisesRegex(ValueError, 'boolean'):
            self.snapshot()

    def test_scope_only_groups_selected_offsets(self):
        scope = self.root / 'scope.json'
        self.options['occurrence_scope_file'] = str(scope)
        first = self.rows[0]
        second = next(r for r in self.rows if r['path'][1] == 2 and r['source'] == first['source'])
        write_mv_scope(scope, self.root / 'source', [second])
        self.assertFalse(self.snapshot().member_ids)
        write_mv_scope(scope, self.root / 'source', [second, first, self.rows[1]])
        snap = self.snapshot()
        self.assertEqual(len(snap.member_ids), 1)
        self.assertEqual(snap.pending_task_count, 2)

    def test_map_boundary_and_partial_target_independence(self):
        for root in ('source', 'target'):
            data = self.root / root / 'data'
            (data / 'Map003.json').write_bytes((data / 'Map001.json').read_bytes())
        snap = self.snapshot()
        self.assertEqual(snap.reuse.map_count, 2)
        self.assertEqual(len(snap.reuse.members), 16)
        files = {r.unit.id: r.unit.file_rel_path for r in snap.selected_occurrences}
        for rep, ids in snap.reuse.members.items():
            self.assertEqual([files[rep]], [files[x] for x in ids])

        scope = self.root / 'scope.json'
        self.options['occurrence_scope_file'] = str(scope)
        write_mv_scope(scope, self.root / 'source', [self.rows[0], self.rows[14]])
        path = self.root / 'target/data/Map001.json'
        target = json.loads(path.read_text(encoding='utf-8'))
        target['events'][1]['pages'][0]['list'][3]['parameters'][0] = '范围外现译'
        path.write_text(json.dumps(target), encoding='utf-8')
        self.assertEqual(self.snapshot().pending_task_count, 1)

    def test_different_complete_event_preserves_independent_positions(self):
        paths = [self.root / d / 'data/Map001.json' for d in ('source', 'target')]
        original = json.loads(paths[0].read_text(encoding='utf-8'))
        for change in (
            lambda e: e.update(note='other'),
            lambda e: e.update(name='named'),
            lambda e: e['pages'].reverse(),
            lambda e: e['pages'][1]['conditions'].update(switch1Id=2),
            lambda e: e['pages'][1]['list'][3].update(parameters=['different']),
            lambda e: e['pages'][0]['list'][2].update(parameters=[r'\c[3]Hello.\C[0]']),
            lambda e: e['pages'][0]['image'].update(characterIndex=2),
        ):
            with self.subTest(change=change):
                data = deepcopy(original)
                change(data['events'][2])
                for path in paths:
                    path.write_text(json.dumps(data), encoding='utf-8')
                self.assertEqual(self.snapshot().pending_task_count, 22)

    def test_conflicting_member_target_is_never_overwritten(self):
        path = self.root / 'target/data/Map001.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['events'][2]['pages'][0]['list'][3]['parameters'][0] = '已有译文'
        path.write_text(json.dumps(data), encoding='utf-8')
        snap = self.snapshot()
        self.assertGreater(snap.reuse_summary['conflict_groups'], 0)
        self.assertIsNone(snap.reuse_summary['dispatch_items'])
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            _ = snap.pending_tasks_by_file
