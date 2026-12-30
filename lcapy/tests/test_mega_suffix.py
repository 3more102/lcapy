import pytest
from sympy import Rational

from lcapy import Circuit
from lcapy.valueparser import value_parser


@pytest.mark.parametrize('magnitude, expected', [('2', 2000000),
                                                 ('4.7', 4700000),
                                                 ('0.125', 125000)])
def test_meg_resistor(magnitude, expected):
    assert value_parser(magnitude + 'Meg') == expected
    cct = Circuit('V1 1 0 5\nR1 1 0 %sMeg' % magnitude)
    assert cct.R1.I.dc.expr == Rational(5, expected)


@pytest.mark.parametrize('token, expected', [('2M', 2000000),
                                             ('2m', 0.002),
                                             ('7k', 7000),
                                             ('7K', 7000),
                                             ('myMeg', 'myMeg')])
def test_other_suffixes(token, expected):
    assert value_parser(token) == expected
