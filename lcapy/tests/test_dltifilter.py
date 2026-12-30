from lcapy import *
import unittest


class LcapyTester(unittest.TestCase):

    """Unit tests for lcapy

    """

    def test_DLTIFilter(self):

        fil = DLTIFilter([1] * 2, [1])

        self.assertEqual(fil.impulse_response(), UnitImpulse(
            n) + UnitImpulse(n - 1), "impulse_response")
        self.assertEqual(fil.transfer_function(),
                         (z + 1) / z, "transfer_function")
        self.assertEqual(fil.difference_equation(), DifferenceEquation(
            expr('y(n)'), expr('x(n) + x(n - 1)')), "difference_equation")

    def test_response_pre_zero_index_windows(self):
        fil = DLTIFilter([1], [1, -2, 1])
        values = {-2: 5, -1: 4, 0: 4, 1: 6, 2: 11}
        for start, stop in [(-6, -4), (-5, -3), (-4, -2), (-4, -1),
                            (-2, -2), (-2, -1), (-1, -1), (-3, 2), (1, 2)]:
            for ni in ((start, stop), list(range(start, stop + 1))):
                with self.subTest(ni=ni):
                    result = fil.response([1, 2, 3], ic=[4, 5], ni=ni)
                    expected = [values.get(i, 0) for i in range(start, stop + 1)]
                    self.assertEqual(result.n, list(range(start, stop + 1)))
                    self.assertEqual(result.vals, expected)
                    self.assertEqual(len(result), len(result.n))
