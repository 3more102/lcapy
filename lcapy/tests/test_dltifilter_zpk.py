"""Check z-plane gain and delay in the public zero-pole-gain constructor."""

import unittest

import sympy

from lcapy import DLTIFilter, n, z


class DLTIFilterZPKTest(unittest.TestCase):
    def test_first_order_all_pole_has_a_one_sample_delay(self):
        filt = DLTIFilter.from_ZPK((), sympy.Rational(1, 2), 3)
        impulse = filt.impulse_response()
        self.assertEqual([impulse.subs(n, k).sympy for k in range(4)],
                         [0, 3, sympy.Rational(3, 2), sympy.Rational(3, 4)])

    def test_strictly_proper_filter_matches_z_plane_product(self):
        zeros = (-1,)
        poles = (sympy.Rational(1, 2), sympy.Rational(1, 4),
                 -sympy.Rational(1, 8))
        result = DLTIFilter.from_ZPK(zeros, poles, 2).transfer_function()
        for point in (2, 3, sympy.I, -sympy.I):
            with self.subTest(point=point):
                expected = 2 * (point + 1) / sympy.prod(
                    point - pole for pole in poles)
                actual = result.subs(z, point).sympy
                self.assertEqual(sympy.simplify(actual - expected), 0)

    def test_equal_degree_keeps_feedthrough(self):
        filt = DLTIFilter.from_ZPK(0, sympy.Rational(1, 2), 2)
        self.assertEqual(filt.impulse_response().subs(n, 0).sympy, 2)

    def test_constant_and_zero_gain_are_preserved(self):
        self.assertEqual(DLTIFilter.from_ZPK((), (), 3)
                         .transfer_function().sympy, 3)
        self.assertEqual(DLTIFilter.from_ZPK((), (1, 2), 0)
                         .transfer_function().sympy.simplify(), 0)
