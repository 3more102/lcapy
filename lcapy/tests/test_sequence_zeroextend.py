"""Regression tests for sparse sequence printing and zero extension."""
import unittest
from lcapy import nseq
from lcapy.nseq import DiscreteTimeDomainSequence


class SequenceZeroextendTest(unittest.TestCase):
    def test_sparse_support_is_preserved(self):
        for indices in ((2, 4), (-4, -2), (-2, 2), (-2, 0, 2)):
            with self.subTest(indices=indices):
                values = list(range(1, len(indices) + 1))
                original = nseq(values, ni=indices)
                expected = dict(zip(indices, values))
                extended = original.zeroextend()
                span = list(range(min(0, min(indices)), max(0, max(indices)) + 1))
                self.assertEqual(extended.n, span)
                self.assertEqual(extended.vals, [expected.get(i, 0) for i in span])
                self.assertEqual(original.n, list(indices))
                self.assertEqual(original.vals, values)

    def test_printed_sequence_keeps_sample_positions(self):
        for indices in ((2, 4), (-4, -2), (-2, 2), (-2, 0, 2)):
            with self.subTest(indices=indices):
                original = nseq(list(range(1, len(indices) + 1)), ni=indices)
                restored = nseq(str(original))
                self.assertEqual(restored.n, original.zeroextend().n)
                for i in range(-5, 6):
                    self.assertEqual(restored[i], original[i])

    def test_contiguous_controls_and_display_flags(self):
        for indices in ((0, 1), (-2, -1), (1, 2), (-1, 0, 1)):
            with self.subTest(indices=indices):
                values = list(range(1, len(indices) + 1))
                original = DiscreteTimeDomainSequence(
                    values, ni=indices, start_trunc=True, end_trunc=True)
                extended = original.zeroextend()
                span = list(range(min(0, min(indices)), max(0, max(indices)) + 1))
                self.assertIs(type(extended), type(original))
                self.assertEqual(extended.n, span)
                self.assertEqual(extended.vals,
                                 [dict(zip(indices, values)).get(i, 0) for i in span])
                self.assertTrue(extended.start_trunc)
                self.assertTrue(extended.end_trunc)
