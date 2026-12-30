"""Bessel polynomial coefficients must not round through binary64."""
from math import prod
import sympy as sym
import pytest
from lcapy.ltifilter import LTIFilter


def exact_coefficients(n, w):
    # Independent recurrence generated from c0=(2*n-1)!!.
    coeff=[sym.Integer(prod(range(1,2*n,2)))]
    for k in range(n):
        coeff.append(coeff[-1] * sym.Rational(2*(n-k),(k+1)*(2*n-k)))
    return [coeff[k] / sym.Integer(w)**k for k in range(n,-1,-1)]


@pytest.mark.parametrize('n,w', [(16,1),(20,1),(24,2),(18,3),(3,2),(1,3)])
def test_bessel_exact_coefficient_vector(n,w):
    f=LTIFilter.bessel(n,w)
    expected=exact_coefficients(n,w)
    assert list(f.a.sympy)==expected
    assert list(f.b.sympy)==[expected[-1]]


@pytest.mark.parametrize('n,w', [(1,2),(2,3),(3,2)])
def test_highpass_transfer_preserves_standard_transform(n,w):
    s=sym.Symbol('s')
    coeff=exact_coefficients(n,w)
    low=sum(a*s**(n-i) for i,a in enumerate(coeff))
    expected=coeff[-1]/low.subs(s,sym.Integer(w)**2/s)
    actual=LTIFilter.bessel(n,w,btype='highpass').transfer_function().sympy
    # Lcapy carries domain assumptions on its internal symbol.
    actual=actual.subs(next(iter(actual.free_symbols)),s)
    assert sym.simplify(actual-expected)==0
