"""Regression checks for coupled three-port source transformations."""

import unittest

import sympy as sym

from lcapy import Circuit, s
from lcapy.smatrix import LaplaceDomainCurrentMatrix, LaplaceDomainVoltageMatrix
from lcapy.threeport import ThreePort, ZMatrix3


NETWORK_A = """R1a 1 0 1
R2a 2 0 1
R3a 3 0 1
R12a 1 2 1
R23a 2 3 1
R13a 1 3 2
I1a 1 0 step 1
I2a 2 0 step -2
I3a 3 0 step 3
"""

NETWORK_B = """R1b 1 0 2
R2b 2 0 4
R3b 3 0 5
R12b 1 2 2
R23b 2 3 4
R13b 1 3 2
I1b 1 0 step -1
I2b 2 0 step 1
I3b 3 0 step 2
"""

HALF = sym.Rational(1, 2)
QUARTER = sym.Rational(1, 4)
Y_A = sym.Matrix(((5 * HALF, -1, -HALF),
                  (-1, 3, -1),
                  (-HALF, -1, 5 * HALF)))
Y_B = sym.Matrix(((3 * HALF, -HALF, -HALF),
                  (-HALF, 1, -QUARTER),
                  (-HALF, -QUARTER, sym.Rational(19, 20))))


def nodal_open_voltages(netlist):
    circuit = Circuit(netlist)
    return LaplaceDomainVoltageMatrix(
        [circuit[k].V.laplace().sympy for k in (1, 2, 3)])


def nodal_short_currents(netlist):
    circuit = Circuit(netlist + "Vsc1 1 0 0\nVsc2 2 0 0\nVsc3 3 0 0\n")
    return LaplaceDomainCurrentMatrix(
        [circuit["Vsc%d" % k].I.laplace().sympy for k in (1, 2, 3)])


class TestThreePortSourceConversion(unittest.TestCase):

    def assertMatrixEquivalent(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        for lhs, rhs in zip(actual.sympy, expected.sympy):
            self.assertEqual(sym.simplify(lhs - rhs), 0)

    def test_coupled_short_circuit_matches_three_zero_volt_probes(self):
        port = ThreePort(ZMatrix3(Y_A.inv()), nodal_open_voltages(NETWORK_A))
        expected = nodal_short_currents(NETWORK_A)
        self.assertIsInstance(port.Isc, LaplaceDomainCurrentMatrix)
        self.assertMatrixEquivalent(port.Isc, expected)

    def test_parallel_matches_explicit_nodal_superposition(self):
        one = ThreePort(ZMatrix3(Y_A.inv()), nodal_open_voltages(NETWORK_A))
        two = ThreePort(ZMatrix3(Y_B.inv()), nodal_open_voltages(NETWORK_B))
        both = one.parallel(two)

        self.assertEqual(both.Y, Y_A + Y_B)
        self.assertIsInstance(both.Voc, LaplaceDomainVoltageMatrix)
        self.assertMatrixEquivalent(both.Voc,
                                    nodal_open_voltages(NETWORK_A + NETWORK_B))
        self.assertMatrixEquivalent(both.Isc,
                                    nodal_short_currents(NETWORK_A + NETWORK_B))

    def test_parallel_identical_active_ports_keep_terminal_voltages(self):
        one = ThreePort(ZMatrix3(Y_A.inv()), nodal_open_voltages(NETWORK_A))
        double = one.parallel(one)
        self.assertMatrixEquivalent(double.Voc, one.Voc)
        self.assertMatrixEquivalent(double.Isc, 2 * one.Isc)

    def test_diagonal_control_retains_current_sign_and_scaling(self):
        port = ThreePort(ZMatrix3(sym.diag(2, 3, 6)),
                         LaplaceDomainVoltageMatrix((4, -9, 3)))
        self.assertMatrixEquivalent(port.Isc,
                                    LaplaceDomainCurrentMatrix((2, -3, HALF)))
        self.assertMatrixEquivalent(port.parallel(port).Voc, port.Voc)

    def test_symbolic_nonsymmetric_port_keeps_transfer_direction(self):
        z = ZMatrix3(((2, s.sympy, 0), (0, 3, 0), (0, 0, 5)))
        port = ThreePort(z, LaplaceDomainVoltageMatrix((4, 6, 0)))
        self.assertMatrixEquivalent(
            port.Isc, LaplaceDomainCurrentMatrix((2 - s, 2, 0)))
