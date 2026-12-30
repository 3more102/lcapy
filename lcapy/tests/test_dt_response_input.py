"""Regression for explicit discrete state-space inputs."""
import unittest
import sympy as sym
from lcapy import DTStateSpace, unitimpulse, n
from lcapy.nmatrix import DiscreteTimeDomainMatrix


class TestDiscreteStateResponse(unittest.TestCase):
    def test_explicit_impulse(self):
        model = DTStateSpace([[0]], [[2]], [[3]], [[4]])
        impulse = unitimpulse(n)
        expected = (4*unitimpulse(n) + 6*unitimpulse(n - 1)).sympy
        for value in ([impulse], DiscreteTimeDomainMatrix([impulse])):
            with self.subTest(value=value):
                result = model.zero_state_response(value)[0].sympy
                self.assertEqual(sym.simplify(result - expected), 0)

    def test_explicit_multi_input_and_stored(self):
        impulse = unitimpulse(n)
        u = DiscreteTimeDomainMatrix([impulse, 2 * impulse])
        model = DTStateSpace([[0]], [[2, 3]], [[4]], [[5, 7]], u=u)
        expected = (19*unitimpulse(n) + 32*unitimpulse(n - 1)).sympy
        self.assertEqual(sym.simplify(model.zero_state_response()[0].sympy - expected), 0)
        self.assertEqual(sym.simplify(model.zero_state_response(u)[0].sympy - expected), 0)
