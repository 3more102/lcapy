"""Nonzero-initial-state finite-horizon minimum energy regression tests."""
from unittest import TestCase
from sympy import Rational, Matrix as SMatrix
from lcapy import DTStateSpace, Matrix


class MinimumEnergyInitialStateTests(TestCase):

    def test_passive_single_state_initial_term(self):
        system = DTStateSpace([[Rational(1, 2)]], [[1]], [[1]], [[0]])
        initial = [4]
        target = [3]
        # x[2] = x[0]/4 + u[0]/2 + u[1].
        self.assertEqual(system.minimum_energy_input(2, Matrix(target), initial),
                         Matrix([Rational(4, 5), Rational(8, 5)]))
        self.assertEqual(system.minimum_energy(2, Matrix(target), initial),
                         Rational(16, 5))

    def test_list_target_matches_documented_api(self):
        system = DTStateSpace([[Rational(1, 2)]], [[1]], [[1]], [[0]])
        self.assertEqual(system.minimum_energy_input(2, [3], [4]),
                         Matrix([Rational(4, 5), Rational(8, 5)]))
        self.assertEqual(system.minimum_energy(2, [3], [4]), Rational(16, 5))

    def test_two_passive_states_reach_target(self):
        A = SMatrix([[Rational(1, 2), 0], [0, Rational(1, 3)]])
        B = SMatrix([1, 2])
        initial = SMatrix([4, -3])
        target = SMatrix([2, 1])
        sys = DTStateSpace(A, B, [[1, 0]], [[0]])
        u = sys.minimum_energy_input(3, Matrix(target), Matrix(initial))
        state = initial
        for ui in u:
            state = A * state + B * ui.sympy
        self.assertEqual(state, target)
        # Norm of the actual selected control equals reported energy.
        energy = sum(ui.sympy ** 2 for ui in u)
        self.assertEqual(sys.minimum_energy(3, Matrix(target), Matrix(initial)),
                         energy)

    def test_zero_initial_state_control(self):
        system = DTStateSpace([[Rational(1, 2)]], [[1]], [[1]], [[0]])
        self.assertEqual(system.minimum_energy_input(2, Matrix([5]), [0]),
                         Matrix([2, 4]))
        self.assertEqual(system.minimum_energy(2, Matrix([5]), [0]), 20)
