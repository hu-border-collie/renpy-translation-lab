"""Screen a plain dialogue transcript grouped by conversation."""

import unittest

from quality_review.offline_keywords import ScreeningText, screen_terms


class OfflineKeywordTests(unittest.TestCase):
    def test_transcript_groups_rank_and_keep_original_evidence(self):
        lines = (
            ScreeningText('I told Mira to watch the Amber Gate. I saw Rowan too.', 'call-1'),
            ScreeningText('Then I asked Sable to wait while I called Sable again.', 'call-1'),
            ScreeningText('We met Rowan and Mira near the Cinder Hall. Then we called Rowan.', 'call-2'),
            ScreeningText('At Cinder Hall we heard about the Amber Gate.', 'call-3'),
            ScreeningText('I checked in with Mira.', 'call-3'),
            ScreeningText('Then Mira called.', 'call-4'),
        )

        terms = screen_terms(iter(lines))

        self.assertEqual(
            [(term.source, term.group_count, term.occurrences) for term in terms],
            [('Mira', 4, 4), ('Rowan', 2, 3), ('Amber Gate', 2, 2), ('Cinder Hall', 2, 2)],
        )
        self.assertEqual([evidence.line_index for evidence in terms[0].evidence], [0, 2, 4])
        self.assertEqual([evidence.excerpt for evidence in terms[0].evidence], [lines[i].text for i in (0, 2, 4)])
