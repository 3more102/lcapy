"""Check ABCD shunt blocks against neutral-node current balance."""
import unittest

from lcapy import Circuit
from lcapy.polytwoport import Polytwoport
from sympy import Matrix, eye, symbols, zeros


class TestPolyphaseShunt(unittest.TestCase):

    def test_floating_shunt_has_two_terminal_series_equivalent(self):
        # The neutral floats: looking between terminals, 1/2 + 1/3 ohm.
        expected = Matrix([[6, -6], [-6, 6]]) / 5
        self.assertEqual(Polytwoport.shunt(2, 3).C, expected)

    def test_floating_shunt_has_zero_common_mode_current(self):
        ya, yb, yc = symbols('ya yb yc', positive=True)
        c = Polytwoport.shunt(ya, yb, yc).C
        self.assertEqual((c * Matrix([1, 1, 1])).applyfunc(
            lambda value: value.cancel()), zeros(3, 1))
        self.assertEqual(c, c.T)

    def test_grounded_star_matches_independent_circuit_mna(self):
        circuit = Circuit('''V1 a 0 dc 11
V2 b 0 dc -2
V3 c 0 dc 3
R1 a x 0.5
R2 b x {1/3}
R3 c x 0.2
R4 x 0 {1/7}''')
        star = Polytwoport.star(2, 3, 5, 7)
        currents = Matrix([circuit[name].I.dc.sympy
                           for name in ('R1', 'R2', 'R3')])
        self.assertEqual(star.C * Matrix([11, -2, 3]), currents)
        self.assertEqual(sum(currents), circuit['R4'].I.dc.sympy)
        self.assertEqual(star.A, eye(3))
        self.assertEqual(star.D, eye(3))
        self.assertEqual(star.B, zeros(3))

    def test_open_ground_leg_agrees_with_floating_star(self):
        ya, yb, yc = symbols('ya yb yc', positive=True)
        self.assertEqual(Polytwoport.star(ya, yb, yc, 0).C,
                         Polytwoport.shunt(ya, yb, yc).C)

    def test_singular_neutral_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'neutral admittance'):
            Polytwoport.shunt(1, -1)
        with self.assertRaisesRegex(ValueError, 'neutral admittance'):
            Polytwoport.star(1, 2, 3, -6)
