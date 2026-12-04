import json
import os
import tempfile
import unittest
from pathlib import Path

from quality_review import translation_quality as quality


def subject(**overrides):
    value = {
        'item_id': 'item-1',
        'file_rel_path': 'script.rpy',
        'line': 4,
        'line_number': 5,
        'start': 10,
        'end': 20,
        'source': 'Hello Sir',
        'translation': '你好，Sir。',
        'speaker_id': 'ck',
        'speaker_name': 'Church Knight',
    }
    value.update(overrides)
    return value


class QualityPolicyTests(unittest.TestCase):
    def test_legacy_policy_snapshot_and_digest_stay_byte_compatible(self):
        # Captured with the pre-#513 implementation, not computed as a new baseline.
        self.assertEqual(
            quality.policy_digest(quality.normalize_policy(None)),
            '298ef7bbec8d7f66582b589f05a0d6b08a857cf6839637fd173441f251873e80',
        )
        legacy = {
            'rules': {'suspicious_english_residue': 'warning'},
            'allowed_latin_tokens': ['Alice'],
        }
        frozen = quality.normalize_policy(legacy)
        self.assertNotIn(quality.LANGUAGE_ALLOWED_TOKENS, frozen)
        self.assertNotIn(quality.TYPOGRAPHY_EXEMPT_TOKENS, frozen)
        self.assertEqual(
            quality.policy_digest(frozen),
            'd4b92dc79cf7467178baf623ad4a1556e45284dfe75a6eb806574f73cb10d2e7',
        )
        self.assertEqual(quality.effective_policy({'quality_policy': frozen}), frozen)
        self.assertEqual(
            quality.manifest_quality_policy_fields({'quality_policy': frozen}),
            {'quality_policy': frozen},
        )
        alice = subject(source='My name is Alice.', translation='我叫Alice。', speaker_name='')
        self.assertEqual(quality.check_subject(alice, policy=frozen), [])

    def test_scoped_lists_normalize_and_freeze_independently(self):
        configured = {
            'allowed_latin_tokens': ['Alice', 'Alice'],
            quality.LANGUAGE_ALLOWED_TOKENS: [' Alice ', 'alice', 'Bob', 42, None],
            quality.TYPOGRAPHY_EXEMPT_TOKENS: ['BOB', 'bob', '', {}],
        }
        policy = quality.normalize_policy(configured)
        self.assertEqual(policy[quality.LANGUAGE_ALLOWED_TOKENS], ['Alice', 'Bob'])
        self.assertEqual(policy[quality.TYPOGRAPHY_EXEMPT_TOKENS], ['BOB'])
        self.assertEqual(policy['allowed_latin_tokens'][-1], 'Alice')
        frozen = quality.manifest_quality_policy_fields(runtime_policy=policy)['quality_policy']
        self.assertEqual(frozen, policy)
        self.assertNotEqual(quality.policy_digest(frozen), quality.policy_digest(
            quality.normalize_policy({'allowed_latin_tokens': ['Alice']})
        ))
        self.assertNotEqual(quality.policy_digest(frozen), quality.policy_digest(
            quality.normalize_policy({**configured, quality.TYPOGRAPHY_EXEMPT_TOKENS: []})
        ))
        for raw in (None, 'Bob', 7, {'name': 'Bob'}, [None, 7, False]):
            with self.subTest(raw=raw):
                invalid = quality.normalize_policy({quality.LANGUAGE_ALLOWED_TOKENS: raw})
                self.assertEqual(invalid[quality.LANGUAGE_ALLOWED_TOKENS], [])
        self.assertNotIn(quality.LANGUAGE_ALLOWED_TOKENS, quality.normalize_policy({}))
        self.assertEqual(
            quality.normalize_policy({'allowed_latin_tokens': 'Alice'})['allowed_latin_tokens'],
            list(quality.DEFAULT_ALLOWED_LATIN_TOKENS),
        )
        legacy_values = quality.normalize_policy({'allowed_latin_tokens': [7, 'Alice', 'Alice', 'alice']})
        self.assertEqual(legacy_values['allowed_latin_tokens'][-3:], ['7', 'Alice', 'alice'])

    def test_scoped_policy_digest_uses_effective_values_without_changing_legacy_hashes(self):
        raw = {
            quality.LANGUAGE_ALLOWED_TOKENS: [' Alice ', 'alice'],
            quality.TYPOGRAPHY_EXEMPT_TOKENS: None,
        }
        canonical = quality.normalize_policy(raw)
        self.assertEqual(quality.policy_digest(raw), quality.policy_digest(canonical))
        self.assertEqual(
            quality.policy_digest(quality.normalize_policy({
                quality.LANGUAGE_ALLOWED_TOKENS: ['Alice'],
            })),
            '082e3ed2fdc8c105b64cb8346fd387d40973d08fa8cf0919ae73bbbd07373f87',
        )
        self.assertEqual(
            quality.policy_digest({'allowed_latin_tokens': ['Alice']}),
            '14e14e1bad7c41e32ee356f83d3c09b7a1671b3fddeea585a7821c154ad605c2',
        )

    def test_normalize_policy_defaults_high_noise_language_rules_to_off(self):
        policy = quality.normalize_policy(None)

        self.assertTrue(policy['enabled'])
        self.assertEqual(policy['rules']['english_suffix_adjacent'], quality.DISPOSITION_OFF)
        self.assertEqual(policy['rules']['suspicious_english_residue'], quality.DISPOSITION_OFF)
        self.assertTrue(
            all(
                disposition == quality.DISPOSITION_WARNING
                for rule, disposition in policy['rules'].items()
                if rule not in {'english_suffix_adjacent', 'suspicious_english_residue'}
            )
        )
        self.assertIn('Ren\'Py', policy['allowed_latin_tokens'])

    def test_normalize_policy_accepts_short_rule_keys_and_blockers(self):
        policy = quality.normalize_policy(
            {
                'enabled': True,
                'rules': {
                    'renpy_wait_inside_cjk': 'blocker',
                    quality.REASON_CJK_LATIN_SPACING: 'off',
                    'unknown_rule': 'blocker',
                },
                'allowed_latin_tokens': ['Nier'],
            }
        )

        self.assertEqual(
            policy['rules']['renpy_wait_inside_cjk'],
            quality.DISPOSITION_BLOCKER,
        )
        self.assertEqual(
            policy['rules']['cjk_latin_spacing'],
            quality.DISPOSITION_OFF,
        )
        self.assertIn('Nier', policy['allowed_latin_tokens'])

    def test_empty_allowed_latin_tokens_keeps_builtin_allowlist(self):
        policy = quality.normalize_policy({'allowed_latin_tokens': []})

        self.assertIn('HP', policy['allowed_latin_tokens'])

    def test_policy_digest_changes_with_disposition(self):
        base = quality.normalize_policy(None)
        changed = quality.normalize_policy(
            {'rules': {'renpy_wait_inside_cjk': 'blocker'}}
        )

        self.assertNotEqual(quality.policy_digest(base), quality.policy_digest(changed))

    def test_example_config_matches_calibrated_default_dispositions(self):
        example_path = Path(__file__).parents[2] / 'translator_config.example.json'
        with example_path.open('r', encoding='utf-8') as handle:
            configured = json.load(handle)['batch']['quality_gate']['rules']

        self.assertEqual(configured, quality.DEFAULT_RULE_DISPOSITIONS)

    def test_effective_policy_prefers_manifest_snapshot(self):
        manifest_policy = quality.normalize_policy(
            {'rules': {'known_garbled_phrase': 'off'}}
        )
        policy = quality.effective_policy({'quality_policy': manifest_policy})

        self.assertEqual(
            policy['rules']['known_garbled_phrase'],
            quality.DISPOSITION_OFF,
        )


class QualityRuleTests(unittest.TestCase):
    def test_alice_scopes_split_language_and_typography(self):
        alice = subject(source='My name is Alice.', translation='我叫Alice。', speaker_name='')
        base = {'rules': {'suspicious_english_residue': 'warning'}}
        language = quality.REASON_SUSPICIOUS_ENGLISH_RESIDUE
        typography = quality.REASON_CJK_LATIN_SPACING
        cases = (
            ({}, {language, typography}),
            ({'allowed_latin_tokens': ['Alice']}, set()),
            ({quality.LANGUAGE_ALLOWED_TOKENS: ['Alice']}, {typography}),
            ({quality.TYPOGRAPHY_EXEMPT_TOKENS: ['Alice']}, {language}),
            ({quality.LANGUAGE_ALLOWED_TOKENS: ['ALICE'],
              quality.TYPOGRAPHY_EXEMPT_TOKENS: ['alice']}, set()),
        )
        for additions, expected in cases:
            with self.subTest(additions=additions):
                policy = quality.normalize_policy({**base, **additions})
                codes = {finding['reason_code'] for finding in quality.check_subject(alice, policy=policy)}
                self.assertEqual(codes, expected)

    def test_builtin_legacy_tokens_still_exempt_both_scopes(self):
        item = subject(source='HP', translation='当前HP为100', speaker_name='')
        policy = quality.normalize_policy({
            'rules': {'suspicious_english_residue': 'warning'},
            quality.LANGUAGE_ALLOWED_TOKENS: [],
            quality.TYPOGRAPHY_EXEMPT_TOKENS: [],
        })
        codes = {finding['reason_code'] for finding in quality.check_subject(item, policy=policy)}
        self.assertNotIn(quality.REASON_SUSPICIOUS_ENGLISH_RESIDUE, codes)
        self.assertNotIn(quality.REASON_CJK_LATIN_SPACING, codes)

    def test_scoped_lists_cover_suffix_and_speaker_without_cross_suppression(self):
        suffix = subject(source='ping', translation='迷踪步ping', speaker_name='')
        speaker = subject(source='Hello', translation='你好。', speaker_name='City Guard')
        base = {'rules': {'english_suffix_adjacent': 'warning'}}
        for candidate, key in (
            (suffix, 'ping'),
            (speaker, 'Guard'),
        ):
            with self.subTest(key=key):
                baseline = {f['reason_code'] for f in quality.check_subject(
                    candidate, policy=quality.normalize_policy(base)
                )}
                target = (quality.REASON_ENGLISH_SUFFIX_ADJACENT if key == 'ping'
                          else quality.REASON_SPEAKER_LABEL_UNTRANSLATED)
                self.assertIn(target, baseline)
                language = {f['reason_code'] for f in quality.check_subject(
                    candidate, policy=quality.normalize_policy({
                        **base, quality.LANGUAGE_ALLOWED_TOKENS: [key],
                    })
                )}
                typography = {f['reason_code'] for f in quality.check_subject(
                    candidate, policy=quality.normalize_policy({
                        **base, quality.TYPOGRAPHY_EXEMPT_TOKENS: [key],
                    })
                )}
                self.assertNotIn(target, language)
                self.assertIn(target, typography)

    def test_wait_tag_inside_cjk_is_reported(self):
        findings = quality.check_subject(
            subject(translation='你{w=0.5}好'),
        )

        codes = {finding['reason_code'] for finding in findings}
        self.assertIn(quality.REASON_WAIT_TAG_INSIDE_CJK, codes)

    def test_unclosed_delimiters_are_reported(self):
        findings = quality.check_subject(
            subject(translation='你好 {w=0.5'),
        )

        self.assertIn(
            quality.REASON_UNCLOSED_DELIMITERS,
            {finding['reason_code'] for finding in findings},
        )

    def test_escaped_square_brackets_and_whitespace_tags_are_not_broken(self):
        for translation in (
            '你好[[世界]]',
            '你好 {image=bg room} 世界',
            '按 {{ 打开菜单 }}',
        ):
            with self.subTest(translation=translation):
                findings = quality.check_subject(subject(translation=translation))
                self.assertNotIn(
                    quality.REASON_UNCLOSED_DELIMITERS,
                    {finding['reason_code'] for finding in findings},
                )

    def test_english_suffix_adjacent_reports_ping_and_s(self):
        policy = quality.normalize_policy(
            {'rules': {'english_suffix_adjacent': 'warning'}}
        )
        for translation in ('迷踪步ping', '残片s'):
            with self.subTest(translation=translation):
                findings = quality.check_subject(
                    subject(translation=translation),
                    policy=policy,
                )
                self.assertIn(
                    quality.REASON_ENGLISH_SUFFIX_ADJACENT,
                    {finding['reason_code'] for finding in findings},
                )

    def test_calibrated_default_suppresses_proper_name_language_noise(self):
        findings = quality.check_subject(subject(translation='Aster走了过来'))
        codes = {finding['reason_code'] for finding in findings}

        self.assertNotIn(quality.REASON_ENGLISH_SUFFIX_ADJACENT, codes)
        self.assertNotIn(quality.REASON_SUSPICIOUS_ENGLISH_RESIDUE, codes)
        self.assertIn(quality.REASON_CJK_LATIN_SPACING, codes)

    def test_suspicious_english_residue_excludes_allowlisted_tokens(self):
        allowed = quality.check_subject(
            subject(translation='当前HP为100'),
            policy=quality.normalize_policy(
                {'rules': {'suspicious_english_residue': 'warning'}}
            ),
        )
        self.assertNotIn(
            quality.REASON_SUSPICIOUS_ENGLISH_RESIDUE,
            {finding['reason_code'] for finding in allowed},
        )

        flagged = quality.check_subject(
            subject(translation='迷踪步ping'),
            policy=quality.normalize_policy(
                {
                    'rules': {'suspicious_english_residue': 'warning'},
                    'allowed_latin_tokens': [],
                }
            ),
        )
        self.assertIn(
            quality.REASON_SUSPICIOUS_ENGLISH_RESIDUE,
            {finding['reason_code'] for finding in flagged},
        )

    def test_suspicious_english_residue_masks_both_engines_and_keeps_visible_offsets(self):
        from engine_adapters.sugarcube_markup import quality_placeholder_spans

        policy = quality.normalize_policy({'rules': {'suspicious_english_residue': 'blocker'}})
        cases = (
            ('积分：$credits，?credits。', True),
            ('积分：[credits]，%(credits)d。', False),
        )
        for visible, sugarcube in cases:
            for text in (visible, visible + '还有 credits。'):
                with self.subTest(text=text):
                    item = subject(translation=text)
                    if sugarcube:
                        item['file_rel_path'] = 'source.html'
                        item['translation_placeholder_spans'] = quality_placeholder_spans(text)
                    findings = [
                        json.loads(row['evidence']) for row in quality.check_subject(item, policy=policy)
                        if row['reason_code'] == quality.REASON_SUSPICIOUS_ENGLISH_RESIDUE
                    ]
                    expected = [] if text == visible else [
                        {'token': 'credits', 'span': [text.rindex('credits'), text.rindex('credits') + len('credits')]},
                    ]
                    self.assertEqual(findings, expected)

    def test_cjk_latin_spacing_reports_adjacent_token(self):
        findings = quality.check_subject(subject(translation='这是iPhone手机'))

        matching = [
            finding
            for finding in findings
            if finding['reason_code'] == quality.REASON_CJK_LATIN_SPACING
        ]
        self.assertTrue(matching)
        self.assertIn('iPhone', matching[0]['evidence'])

    def test_markup_stripped_evidence_spans_still_point_at_original_text(self):
        translation = '中文{w}iPhone'
        findings = quality.check_subject(
            subject(translation=translation),
            policy=quality.normalize_policy(
                {'rules': {'suspicious_english_residue': 'warning'}}
            ),
        )

        residue = [
            finding
            for finding in findings
            if finding['reason_code'] == quality.REASON_SUSPICIOUS_ENGLISH_RESIDUE
        ]
        self.assertTrue(residue)
        evidence = json.loads(residue[0]['evidence'])
        start, end = evidence['span']
        self.assertEqual(translation[start:end], evidence['token'])

    def test_cjk_latin_spacing_ignores_renpy_tags(self):
        for translation in ('好的{w}', '他{b}突然{/b}说', '你好{color=#ff0000}'):
            with self.subTest(translation=translation):
                findings = quality.check_subject(subject(translation=translation))
                self.assertNotIn(
                    quality.REASON_CJK_LATIN_SPACING,
                    {finding['reason_code'] for finding in findings},
                )

    def test_english_suffix_adjacent_honors_allowlist(self):
        policy = quality.normalize_policy(
            {
                'rules': {'english_suffix_adjacent': 'warning'},
                'allowed_latin_tokens': ['cos'],
            }
        )
        findings = quality.check_subject(
            subject(translation='中文cos'),
            policy=policy,
        )

        self.assertNotIn(
            quality.REASON_ENGLISH_SUFFIX_ADJACENT,
            {finding['reason_code'] for finding in findings},
        )

    def test_halfwidth_punctuation_and_ascii_ellipsis(self):
        findings = quality.check_subject(subject(translation='你好,世界...'))

        codes = {finding['reason_code'] for finding in findings}
        self.assertIn(quality.REASON_HALFWIDTH_PUNCTUATION, codes)
        self.assertIn(quality.REASON_ASCII_ELLIPSIS, codes)

    def test_glossary_short_term_does_not_match_inside_other_words(self):
        findings = quality.check_subject(
            subject(
                source='The art room is open.',
                translation='心脏在跳动。',
            ),
            glossary_map={'art': '艺术'},
        )

        self.assertNotIn(
            quality.REASON_GLOSSARY_TERM_NOT_APPLIED,
            {finding['reason_code'] for finding in findings},
        )

        findings = quality.check_subject(
            subject(
                source='The art room is open.',
                translation='art 房间开着。',
            ),
            glossary_map={'art': '艺术'},
        )
        self.assertIn(
            quality.REASON_GLOSSARY_TERM_NOT_APPLIED,
            {finding['reason_code'] for finding in findings},
        )

    def test_glossary_relative_path_resolves_against_base_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'project'
            (base / 'nested').mkdir(parents=True)
            glossary_path = base / 'nested' / 'glossary.json'
            glossary_path.write_text(
                json.dumps(
                    {'normalize_map': {'Church Knight': '教会骑士'}},
                    ensure_ascii=False,
                ),
                encoding='utf-8',
            )
            loaded = quality.load_glossary_map(
                'nested/glossary.json',
                base_dir=str(base),
            )

        self.assertEqual(loaded['Church Knight'], '教会骑士')

    def test_glossary_rule_flags_visible_source_term(self):
        with tempfile.TemporaryDirectory() as tmp:
            glossary_path = Path(tmp) / 'glossary.json'
            glossary_path.write_text(
                json.dumps(
                    {'normalize_map': {'Church Knight': '教会骑士'}},
                    ensure_ascii=False,
                ),
                encoding='utf-8',
            )
            findings = quality.check_subject(
                subject(
                    source='Church Knight says hello.',
                    translation='Church Knight说你好。',
                ),
                glossary_map={'Church Knight': '教会骑士'},
            )

        self.assertIn(
            quality.REASON_GLOSSARY_TERM_NOT_APPLIED,
            {finding['reason_code'] for finding in findings},
        )

    def test_speaker_label_rule_reports_visible_occupation_hint(self):
        findings = quality.check_subject(
            subject(
                source='Welcome.',
                translation='欢迎，Church Knight。',
                speaker_name='Church Knight',
            )
        )

        matching = [
            finding
            for finding in findings
            if finding['reason_code'] == quality.REASON_SPEAKER_LABEL_UNTRANSLATED
        ]
        self.assertTrue(matching)
        self.assertIn('Church Knight', matching[0]['evidence'])

    def test_untranslated_speaker_label_reports_even_with_chinese_body(self):
        findings = quality.check_subject(
            subject(
                source='Welcome.',
                translation='欢迎。',
                speaker_name='Church Knight',
            )
        )

        matching = [
            finding
            for finding in findings
            if finding['reason_code'] == quality.REASON_SPEAKER_LABEL_UNTRANSLATED
        ]
        self.assertTrue(matching)
        self.assertIn('Church Knight', matching[0]['evidence'])

    def test_translated_speaker_label_evidence_suppresses_rule(self):
        findings = quality.check_subject(
            subject(
                source='Welcome.',
                translation='欢迎。',
                speaker_name='Church Knight',
                speaker_name_translation='教会骑士',
            )
        )

        self.assertNotIn(
            quality.REASON_SPEAKER_LABEL_UNTRANSLATED,
            {finding['reason_code'] for finding in findings},
        )

    def test_single_word_speaker_label_rule_is_not_missed(self):
        findings = quality.check_subject(
            subject(
                source='Welcome.',
                translation='欢迎，Bouncer。',
                speaker_name='Bouncer',
            )
        )

        matching = [
            finding
            for finding in findings
            if finding['reason_code'] == quality.REASON_SPEAKER_LABEL_UNTRANSLATED
        ]
        self.assertTrue(matching)
        self.assertIn('Bouncer', matching[0]['evidence'])

    def test_interjection_rule_reports_unchanged_short_interjection(self):
        findings = quality.check_subject(
            subject(source='Oh!', translation='Oh!')
        )

        self.assertIn(
            quality.REASON_INTERJECTION_UNTRANSLATED,
            {finding['reason_code'] for finding in findings},
        )

    def test_configured_garbled_phrase_is_reported(self):
        policy = quality.normalize_policy({'garbled_phrases': ['迷踪步ping']})
        findings = quality.check_subject(
            subject(translation='这是迷踪步ping吗'),
            policy=policy,
        )

        self.assertIn(
            quality.REASON_KNOWN_GARBLED_PHRASE,
            {finding['reason_code'] for finding in findings},
        )

    def test_disabled_rule_produces_no_finding(self):
        policy = quality.normalize_policy({'rules': {'renpy_wait_inside_cjk': 'off'}})
        findings = quality.check_subject(
            subject(translation='你{w=0.5}好'),
            policy=policy,
        )

        self.assertNotIn(
            quality.REASON_WAIT_TAG_INSIDE_CJK,
            {finding['reason_code'] for finding in findings},
        )

    def test_blocker_disposition_is_preserved(self):
        policy = quality.normalize_policy({'rules': {'unclosed_delimiters': 'blocker'}})
        findings = quality.check_subject(
            subject(translation='你好 {w=0.5'),
            policy=policy,
        )

        blocker = next(
            finding
            for finding in findings
            if finding['reason_code'] == quality.REASON_UNCLOSED_DELIMITERS
        )
        self.assertEqual(blocker['disposition'], quality.DISPOSITION_BLOCKER)
        self.assertEqual(blocker['severity'], 'high')

    def test_multiple_hits_for_same_rule_on_same_line_are_both_reported(self):
        subjects = [
            subject(translation='你{w=0.5}好，他{w=0.2}们')
        ]

        findings = quality.check_quality(subjects)
        wait_findings = [
            finding
            for finding in findings
            if finding['reason_code'] == quality.REASON_WAIT_TAG_INSIDE_CJK
        ]

        self.assertEqual(len(wait_findings), 2)
        self.assertNotEqual(wait_findings[0]['finding_id'], wait_findings[1]['finding_id'])

    def test_finding_contract_fields_are_present(self):
        findings = quality.check_subject(subject(translation='你{w=0.5}好'))

        finding = findings[0]
        for field in (
            'finding_id',
            'reason_code',
            'severity',
            'disposition',
            'item_id',
            'file',
            'line',
            'source',
            'translation',
            'evidence',
            'suggestion',
            'rule_version',
            'schema_version',
        ):
            self.assertIn(field, finding)
        self.assertEqual(finding['file'], 'script.rpy')
        self.assertEqual(finding['line'], 5)


class QualityGateTests(unittest.TestCase):
    def test_quality_gate_warning_counts_and_decision(self):
        findings = quality.check_subject(subject(translation='你{w=0.5}好'))

        gate = quality.summarize_quality_gate(findings)

        self.assertEqual(gate['decision'], quality.GATE_NEEDS_REVIEW)
        self.assertTrue(gate['has_warnings'])
        self.assertGreater(gate['warning_count'], 0)
        self.assertEqual(gate['blocker_count'], 0)

    def test_acknowledged_blocker_does_not_consume_warning_budget(self):
        findings = [
            {
                'finding_id': 'warning-1',
                'disposition': quality.DISPOSITION_WARNING,
            },
            {
                'finding_id': 'blocker-1',
                'disposition': quality.DISPOSITION_BLOCKER,
            },
        ]

        gate = quality.summarize_quality_gate(
            findings,
            acknowledged_ids=['warning-1', 'blocker-1'],
        )

        self.assertEqual(gate['acknowledged_count'], 1)
        self.assertEqual(gate['blocker_count'], 1)
        self.assertEqual(gate['decision'], quality.GATE_NEEDS_REVIEW)

    def test_resolve_quality_findings_path_prefers_apply_then_check_summary(self):
        self.assertEqual(
            quality.resolve_quality_findings_path(
                {
                    'last_revision_preview': {
                        'quality_findings_path': 'preview/quality_findings.jsonl',
                    },
                    'revision_apply_summary': {
                        'quality_findings_path': 'apply/quality_findings.apply.jsonl',
                    },
                }
            ),
            'apply/quality_findings.apply.jsonl',
        )
        self.assertEqual(
            quality.resolve_quality_findings_path(
                {
                    'last_check_summary': {
                        'quality_findings_path': 'check/quality_findings.jsonl',
                    }
                }
            ),
            'check/quality_findings.jsonl',
        )

    def test_prune_acknowledged_finding_ids_drops_stale_and_blocker_ids(self):
        findings = [
            {'finding_id': 'w2', 'disposition': quality.DISPOSITION_WARNING},
            {'finding_id': 'b1', 'disposition': quality.DISPOSITION_BLOCKER},
        ]

        self.assertEqual(
            quality.prune_acknowledged_finding_ids(
                ['w1', 'w2', 'b1', ''],
                findings,
            ),
            ['w2'],
        )

    def test_stale_acknowledged_ids_do_not_count_after_findings_change(self):
        findings = [
            {
                'finding_id': 'warning-2',
                'disposition': quality.DISPOSITION_WARNING,
            },
        ]

        gate = quality.summarize_quality_gate(
            findings,
            acknowledged_ids=['warning-1'],
        )

        self.assertEqual(gate['acknowledged_count'], 0)
        self.assertEqual(gate['warning_count'], 1)
        self.assertEqual(gate['decision'], quality.GATE_NEEDS_REVIEW)

    def test_quality_blocker_counts_as_blocker(self):
        policy = quality.normalize_policy({'rules': {'unclosed_delimiters': 'blocker'}})
        findings = quality.check_subject(
            subject(translation='你好 {w=0.5'),
            policy=policy,
        )

        gate = quality.summarize_quality_gate(findings)

        self.assertEqual(gate['blocker_count'], 1)
        self.assertEqual(gate['decision'], quality.GATE_NEEDS_REVIEW)

    def test_overall_status_matrix(self):
        self.assertEqual(
            quality.overall_check_status(
                {'can_apply': True},
                {'has_warnings': False},
            ),
            quality.GATE_READY,
        )
        self.assertEqual(
            quality.overall_check_status(
                {'can_apply': True},
                {'has_warnings': True},
            ),
            quality.GATE_READY_WITH_WARNINGS,
        )
        self.assertEqual(
            quality.overall_check_status(
                {'can_apply': False},
                {'has_warnings': True},
            ),
            quality.GATE_BLOCKED,
        )

    def test_apply_manifest_quality_acknowledgement_updates_gate(self):
        manifest = {
            'last_check_summary': {
                'check_status': 'ready_with_warnings',
                'writeback_gate': {
                    'decision': 'allow',
                    'can_apply': True,
                    'blocker_count': 0,
                    'quality_blocker_count': 0,
                },
            },
            'quality_acknowledged_finding_ids': [],
        }
        findings = [
            {'finding_id': 'w1', 'disposition': 'warning'},
            {'finding_id': 'w2', 'disposition': 'warning'},
            {'finding_id': 'b1', 'disposition': 'blocker'},
        ]

        applied = quality.apply_manifest_quality_acknowledgement(
            manifest,
            findings,
            finding_ids=['w1', 'missing'],
        )

        self.assertEqual(
            applied['manifest']['quality_acknowledged_finding_ids'],
            ['w1'],
        )
        self.assertEqual(applied['quality_gate']['acknowledged_count'], 1)
        self.assertEqual(applied['quality_gate']['decision'], quality.GATE_NEEDS_REVIEW)
        self.assertEqual(applied['selected_ids'], {'w1'})
        self.assertEqual(applied['unmatched'], ['missing'])
        summary = applied['manifest']['last_check_summary']
        self.assertEqual(summary['quality_gate']['acknowledged_count'], 1)
        self.assertEqual(summary['check_status'], 'ready_with_warnings')
        self.assertEqual(summary['writeback_gate']['decision'], 'allow')

    def test_apply_manifest_quality_unacknowledgement_never_unblocks_blocker(self):
        manifest = {
            'last_check_summary': {},
            'quality_acknowledged_finding_ids': ['w1', 'b1'],
        }
        findings = [
            {'finding_id': 'w1', 'disposition': 'warning'},
            {'finding_id': 'b1', 'disposition': 'blocker'},
        ]

        applied = quality.apply_manifest_quality_acknowledgement(
            manifest,
            findings,
            finding_ids=['w1'],
            unack=True,
        )

        self.assertEqual(
            applied['manifest']['quality_acknowledged_finding_ids'],
            [],
        )
        self.assertEqual(applied['quality_gate']['blocker_count'], 1)
        self.assertEqual(applied['quality_gate']['decision'], quality.GATE_NEEDS_REVIEW)


if __name__ == '__main__':
    unittest.main()
