"""Use different default parameter bounds without mutating explicit bounds."""
import unittest

import numpy as np
from lcapy import expr


class EstimateBoundsReuseTests(unittest.TestCase):

    def test_reuse_partial_bounds_with_new_defaults(self):
        # Synthetic affine sensor response; each original coefficient is
        # identifiable from these noiseless samples independently.
        law = expr('a*t + b')
        x = np.arange(1., 7.)
        bounds = {'a': (0., 5.)}
        first = law.estimate(x, 2*x + 1, ranges=bounds,
                             param_min=0., param_max=2.)
        self.assertAlmostEqual(first.params['a'], 2., places=6)
        self.assertAlmostEqual(first.params['b'], 1., places=6)
        second = law.estimate(x, 2*x + 6, ranges=bounds,
                              param_min=0., param_max=10.)
        self.assertAlmostEqual(second.params['a'], 2., places=6)
        self.assertAlmostEqual(second.params['b'], 6., places=6)
        self.assertEqual(bounds, {'a': (0., 5.)})

    def test_explicit_bounds_are_unchanged(self):
        x = np.arange(1., 7.)
        bounds = {'a': (0., 5.), 'b': (0., 10.)}
        original = bounds.copy()
        result = expr('a*t + b').estimate(x, 2*x+6, ranges=bounds,
                                           param_max=1.)
        self.assertAlmostEqual(result.params['a'], 2., places=6)
        self.assertAlmostEqual(result.params['b'], 6., places=6)
        self.assertEqual(bounds, original)


if __name__ == '__main__':
    unittest.main()
