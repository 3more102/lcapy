import unittest

from sympy import I, Integer
from lcapy.valueformatter import value_formatter


class TestValueFormatter(unittest.TestCase):

    def test_unit_imaginary_coefficient(self):
        for style in ('eng', 'spice', 'sci', 'ratfun'):
            formatter = value_formatter(style)
            for unit in ('V', 'A', 'ohm', ''):
                for method, j in ((formatter.str, 'j'),
                                  (formatter.latex, r'\mathrm{j}')):
                    scalar = method(Integer(1), '')
                    with_unit = method(Integer(1), unit)
                    suffix = with_unit[len(scalar):]
                    with self.subTest(style=style, unit=unit, method=method):
                        self.assertEqual(method(I, unit), j + suffix)
                        self.assertEqual(method(2 + I, unit),
                                         method(Integer(2), '') + ' + ' + j
                                         + suffix)
