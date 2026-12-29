import unittest
from lcapy import nseq, zseq, z


class SequenceZTransformIndicesTests(unittest.TestCase):

    def test_ztransform_preserves_shift(self):
        for origin in (-3, 1, 3):
            with self.subTest(origin=origin):
                samples = nseq([1, -2, 3], origin=origin)
                transformed = samples.ZT()
                self.assertEqual(transformed.n, samples.n)
                self.assertEqual(
                    transformed.vals,
                    [coef * z**(-index) for coef, index in zip([1, -2, 3], samples.n)])
                self.assertEqual(transformed.IZT(), samples)

    def test_inverse_explicit_sparse_indices(self):
        indices = [-3, 0, 4]
        transformed = zseq([2 * z**3, 4, 7 / z**4], ni=indices)
        actual = transformed.IZT()
        self.assertEqual(actual.n, indices)
        self.assertEqual(actual.vals, [2, 4, 7])
        self.assertEqual(actual.ZT(), transformed)

    def test_origin_zero_control(self):
        samples = nseq([2, -3, 4])
        self.assertEqual(samples.ZT(), zseq([2, -3 / z, 4 / z**2]))
        self.assertEqual(samples.ZT().IZT(), samples)
