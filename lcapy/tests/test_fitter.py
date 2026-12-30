import unittest

import numpy as np

from lcapy import expr
from lcapy.fitter import fit


class LcapyFitterTester(unittest.TestCase):

    def test_single_parameter_brute_grid(self):
        x = np.array([0.25, 0.5, 1, 2, 4])
        for model, y in [('a*t', 3*x), ('a/(1+j*f)', 3/(1+1j*x))]:
            for finish in ('none', 'fmin'):
                with self.subTest(model=model, finish=finish):
                    result = fit(expr(model), x, y, ranges={'a': (1, 5)},
                                 method='brute', Ns=5, finish=finish)
                    self.assertAlmostEqual(result.params['a'], 3)
                    np.testing.assert_allclose(result(x), y, atol=1e-10)

    def test_multiple_parameter_brute_grid(self):
        x = np.array([0.25, 0.5, 1, 2, 4])
        y = 3*x + 2
        result = fit(expr('a*t+b'), x, y,
                     ranges={'a': (1, 5), 'b': (0, 4)},
                     method='brute', Ns=5, finish='none')
        self.assertAlmostEqual(result.params['a'], 3)
        self.assertAlmostEqual(result.params['b'], 2)
        np.testing.assert_allclose(result(x), y, atol=1e-10)
