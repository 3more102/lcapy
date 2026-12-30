import unittest

from lcapy import n, seq, ui


class SequenceExtentTest(unittest.TestCase):
    def test_sparse_sequence_uses_physical_indices(self):
        for indices, samples, expected in (
            ([-5, 0, 12], [2, 0, 3], 18),
            ([-30, -10, 2, 8], [0, 4, -5, 0], 13),
            ([10, 13, 40], [0, 3, 0], 1),
            ([-15, -3, 8], [0, 0, 0], 0),
            ([0, 1, 2], [1, 0, 1], 3),
            ([0, 1, 2], [0, 1, 1], 2),
        ):
            with self.subTest(indices=indices, samples=samples):
                self.assertEqual(seq(samples, ni=indices).extent, expected)

    def test_discrete_time_expression_extent(self):
        x = 2 * ui(n + 2) + 3 * ui(n - 3)
        for lo, hi, expected in ((-5,5,6),(-2,3,6),(-1,4,1),(0,2,0)):
            with self.subTest(lo=lo, hi=hi):
                self.assertEqual(x.extent(lo, hi), expected)
