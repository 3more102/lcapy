import unittest

import numpy as np
import sympy as sp

from lcapy import seq


class TestSequenceComplexValues(unittest.TestCase):
    def test_small_imaginary_components(self):
        x = seq((2 + sp.I / 10**10, -sp.I / 10**12, 4), ni=(-2, 0, 3))
        expected = np.array([2 + 1e-10j, -1e-12j, 4])
        np.testing.assert_array_equal(x.as_array(), expected)
        np.testing.assert_array_equal(x.evaluate(), expected)
        np.testing.assert_array_equal(x.evaluate([0, 3, -2, 4]),
                                      expected[[1, 2, 0, 2]] * [1, 1, 1, 0])
        self.assertEqual(x.evaluate(-2), 2 + 1e-10j)
        self.assertEqual(x.evaluate(0), -1e-12j)

    def test_real_outputs_remain_real(self):
        x = seq((1, -2), ni=(-1, 2))
        self.assertFalse(np.iscomplexobj(x.as_array()))
        self.assertFalse(np.iscomplexobj(x.evaluate((-1, 0, 2))))
        self.assertFalse(np.iscomplexobj(x.evaluate(2)))

    def test_large_imaginary_components(self):
        x = seq((1 + 2 * sp.I, -sp.I))
        np.testing.assert_array_equal(x.as_array(), [1 + 2j, -1j])
        self.assertEqual(x.evaluate(1), -1j)
