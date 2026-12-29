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

    def test_left_input_history_long_numerator(self):
        # A zero current input still leaves the previous two input samples
        # in a length-three FIR delay line.
        fil = DLTIFilter([1, 2, 3], [2])
        self.assertEqual(fil.zdomain_initial_response(ic=[], xic=[4, 5]),
                         (23 + 12 / z) / 2)
        self.assertEqual(fil.zdomain_initial_response(ic=[], xic=[]), 0)
        # Mixed numerator and denominator history.
        fil = DLTIFilter([1, 2, 3], [2, 1])
        self.assertEqual(fil.zdomain_initial_response(ic=[6], xic=[4, 5]),
                         (17 + 12 / z) / (2 + 1 / z))
        # Legacy shorter history means no older input samples.
        self.assertEqual(fil.zdomain_initial_response(ic=[6], xic=[4]),
                         (2 + 12 / z) / (2 + 1 / z))

    def test_left_input_history_control(self):
        fil = DLTIFilter([1, 2], [2, 1])
        self.assertEqual(fil.zdomain_initial_response(ic=[6], xic=[4]),
                         2 / (2 + 1 / z))
        with self.assertRaises(ValueError):
            fil.zdomain_initial_response(ic=[], xic=[4])
