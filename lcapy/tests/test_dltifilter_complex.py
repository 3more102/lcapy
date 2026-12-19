"""Regression tests for complex coefficients in numerical filter responses."""

import unittest

import numpy as np

from lcapy import DLTIFilter, j


class DLTIFilterComplexTest(unittest.TestCase):
    def test_complex_fir_coefficients(self):
        filt = DLTIFilter([1, j], [1])
        actual = filt.response(np.array([1, 2, 0], dtype=float))
        np.testing.assert_array_equal(actual, [1, 2 + 1j, 2j])

    def test_complex_pole_rotates_impulse_response(self):
        filt = DLTIFilter([1], [1, -j / 2])
        actual = filt.response(np.array([1, 0, 0, 0], dtype=float))
        np.testing.assert_array_equal(actual, [1, 0.5j, -0.25, -0.125j])

    def test_small_imaginary_coefficient_is_not_discarded(self):
        filt = DLTIFilter([1 + j / 10**17], [1])
        actual = filt.response(np.ones(1))
        self.assertEqual(actual[0].imag, 1e-17)

    def test_real_filter_preserves_real_output_and_complex_input(self):
        filt = DLTIFilter([1], [1, -0.5])
        actual = filt.response(np.array([1, 0, 0], dtype=float))
        self.assertTrue(np.isrealobj(actual))
        np.testing.assert_array_equal(actual, [1, 0.5, 0.25])
        actual = filt.response(np.array([1j, 0, 0]))
        np.testing.assert_array_equal(actual, [1j, 0.5j, 0.25j])
