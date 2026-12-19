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

    def test_moving_average_frequency_response_has_finite_dc_gain(self):
        fil = DLTIFilter([2, 2, 2], [3])
        H = fil.frequency_response()
        self.assertEqual(H.subs(f, 0).sympy, 2)
        self.assertEqual(H.subs(f, 1 / dt).sympy, 2)

    def test_moving_average_frequency_response_matches_direct_tap_sum(self):
        import cmath
        from math import pi

        for taps, a0 in (([1, 1], 2), ([2, 2, 2], 3), ([1] * 5, 2)):
            H = DLTIFilter(taps, [a0]).frequency_response()
            for eighths in (1, 2, 3, 4, 5):
                x = eighths / 8
                expected = sum(b * cmath.exp(-2j * pi * x * k)
                               for k, b in enumerate(taps)) / a0
                actual = complex(H.subs(f, eighths / (8 * dt)).sympy.evalf())
                with self.subTest(taps=taps, eighths=eighths):
                    self.assertAlmostEqual(actual, expected)

    def test_moving_average_frequency_response_accepts_normalized_domain(self):
        fil = DLTIFilter([1, 1], [2])
        H = fil.frequency_response(F)
        self.assertEqual(H.var, F.var)
        self.assertEqual(H.subs(F, 0).sympy, 1)
        self.assertEqual(H.subs(F, 0.5).sympy, 0)

    def test_asymmetric_taps_not_moving_average(self):
        fil = DLTIFilter([1, 1, 2], [1])
        self.assertFalse(fil.is_moving_average)
        self.assertEqual(fil.frequency_response().subs(f, 0).sympy, 4)
