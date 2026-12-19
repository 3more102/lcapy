"""Discrete-time circuit stability and independent energy sums."""
import unittest
import numpy as np
from sympy import I, Rational, Symbol

from lcapy import Circuit, StateSpace
from lcapy.dtstatespace import DTStateSpace
from lcapy.sym import dt


def sampled_rc():
    circuit = Circuit('V1 1 0\nR1 1 2 1\nC1 2 0 1')
    ss = StateSpace.from_circuit(circuit, node_voltages=['2'],
                                 branch_currents=[])
    return ss.discretize('forward_euler').subs(dt, Rational(1, 2))


class TestDiscreteGramians(unittest.TestCase):
    def test_sampled_rc_analytic_energy(self):
        ss = sampled_rc()
        self.assertEqual(ss.A[0, 0], Rational(1, 2))
        self.assertEqual(ss.B[0, 0], Rational(1, 2))
        np.testing.assert_allclose(ss.Wc.evaluate(), [[1 / 3]])
        np.testing.assert_allclose(ss.Wo.evaluate(), [[4 / 3]])

    def test_sampled_rc_balances_and_keeps_transfer(self):
        ss = sampled_rc()
        ssb = ss.balance()
        np.testing.assert_allclose(ssb.Wc.evaluate(), [[2 / 3]])
        np.testing.assert_allclose(ssb.Wo.evaluate(), [[2 / 3]])
        np.testing.assert_allclose(ssb.G[0].evaluate(2), ss.G[0].evaluate(2))

    def test_nonnormal_complex_model_matches_energy_sum(self):
        ss = DTStateSpace([[I / 2, 1], [0, Rational(1, 3)]],
                          [[1], [I]], [[1, -I]], [[0]])
        A, B, C = [m.evaluate() for m in (ss.A, ss.B, ss.C)]
        power = np.eye(2, dtype=complex)
        wc = np.zeros((2, 2), dtype=complex)
        wo = np.zeros((2, 2), dtype=complex)
        for _ in range(96):
            reach = power @ B
            observe = C @ power
            wc += reach @ reach.conj().T
            wo += observe.conj().T @ observe
            power = power @ A
        np.testing.assert_allclose(ss.Wc.evaluate(), wc, atol=1e-12)
        np.testing.assert_allclose(ss.Wo.evaluate(), wo, atol=1e-12)
        self.assertTrue(np.all(np.linalg.eigvalsh(wc) > 0))
        self.assertTrue(np.all(np.linalg.eigvalsh(wo) > 0))

    def test_discrete_stability_is_strictly_inside_unit_circle(self):
        for pole, stable in [(0, True), (Rational(1, 2), True),
                             (-Rational(3, 2), False), (-1, False),
                             (I, False), (I / 2, True)]:
            with self.subTest(pole=pole):
                ss = DTStateSpace([[pole]], [[1]], [[1]], [[0]])
                self.assertIs(ss.is_stable, stable)
        unbound = DTStateSpace([[Symbol('a')]], [[1]], [[1]], [[0]])
        self.assertIsNone(unbound.is_stable)

    def test_nondecaying_mode_has_no_infinite_horizon_gramian(self):
        ss = DTStateSpace([[-Rational(3, 2)]], [[1]], [[1]], [[0]])
        with self.assertRaisesRegex(ValueError, 'stable'):
            _ = ss.Wc
        with self.assertRaisesRegex(ValueError, 'stable'):
            _ = ss.Wo
