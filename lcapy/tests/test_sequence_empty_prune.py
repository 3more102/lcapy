from lcapy import nseq, kseq, zseq
import unittest


class EmptySequenceTests(unittest.TestCase):

    def test_prune_empty_is_idempotent(self):
        for make in (nseq, kseq, zseq):
            with self.subTest(make=make.__name__):
                empty = make([])
                self.assertTrue(empty.prune().isempty)
                self.assertIs(type(empty.prune()), type(empty))
                self.assertEqual(empty, empty.prune())

    def test_all_zero_sequence_compares_with_empty(self):
        for make in (nseq, kseq, zseq):
            for origin in (-3, 0, 4):
                with self.subTest(make=make.__name__, origin=origin):
                    zeros = make([0, 0, 0], origin=origin)
                    empty = make([])
                    self.assertTrue(zeros.prune().isempty)
                    self.assertEqual(zeros.prune().n, [])
                    self.assertEqual(zeros, empty)
                    self.assertEqual(empty, zeros)

    def test_nonzero_sequence_pruning_preserves_samples_and_indices(self):
        for make in (nseq, kseq, zseq):
            with self.subTest(make=make.__name__):
                sequence = make([0, 1, 0, -2, 0], origin=3)
                original = sequence.prune()
                self.assertEqual(original.vals, [1, 0, -2])
                self.assertEqual(original.n, [-2, -1, 0])
                self.assertEqual(original.prune(), original)
                self.assertNotEqual(original, make([]))
