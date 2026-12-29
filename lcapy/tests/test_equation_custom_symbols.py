import unittest

from lcapy import difference_equation, expr
from lcapy.differentialequation import DifferentialEquation


class EquationCustomSymbolTests(unittest.TestCase):

    def test_discrete_separate_keeps_named_ports(self):
        equation = difference_equation(
            'out(n)+inp(n-1)', '2*inp(n)+out(n-1)/2',
            inputsym='inp', outputsym='out')
        separated = equation.separate()
        self.assertEqual(separated.inputsym, 'inp')
        self.assertEqual(separated.outputsym, 'out')
        self.assertEqual(separated.lhs, expr('out(n)-out(n-1)/2'))
        self.assertEqual(separated.rhs, expr('2*inp(n)-inp(n-1)'))
        self.assertEqual(separated.lhs-separated.rhs, equation.lhs-equation.rhs)

    def test_continuous_separate_keeps_named_ports(self):
        equation = DifferentialEquation(
            'Derivative(out(t),t)+inp(t)', '2*inp(t)+out(t)/2',
            inputsym='inp', outputsym='out')
        separated = equation.separate()
        self.assertEqual(separated.inputsym, 'inp')
        self.assertEqual(separated.outputsym, 'out')
        self.assertEqual(separated.lhs, expr('Derivative(out(t),t)-out(t)/2'))
        self.assertEqual(separated.rhs, expr('inp(t)'))
        self.assertEqual(separated.lhs-separated.rhs, equation.lhs-equation.rhs)

    def test_default_ports_remain_compatible(self):
        for equation in (
                difference_equation('y(n)+x(n-1)', 'x(n)+y(n-1)/2'),
                DifferentialEquation('Derivative(y(t),t)+x(t)', '2*x(t)+y(t)/2')):
            with self.subTest(equation=type(equation).__name__):
                separated = equation.separate()
                self.assertEqual(separated.inputsym, 'x')
                self.assertEqual(separated.outputsym, 'y')
                self.assertEqual(separated.transfer_function(), equation.transfer_function())
