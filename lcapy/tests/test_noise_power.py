"""Stationary noise power must be independent of spectral phase."""
import unittest

import numpy as np
from sympy import I, pi, simplify, sqrt

from lcapy import Circuit
from lcapy.noisefexpr import FourierNoiseDomainVoltage
from lcapy.noiseomegaexpr import AngularFourierNoiseDomainVoltage
from lcapy.sym import fsym, omegasym


class TestNoisePower(unittest.TestCase):
    def test_hz_rc_closed_form_power_and_rms(self):
        noise = FourierNoiseDomainVoltage(2 / (1 + I * fsym), nid='nrc')
        # Integral_0^inf 4 / (1 + f**2) df = 2*pi.
        psd = noise.psd()
        self.assertEqual(simplify(psd.sympy - 4 / (1 + fsym**2)), 0)
        self.assertEqual(psd.nid, 'nrc')
        self.assertEqual(simplify(noise.rms().sympy - sqrt(2 * pi)), 0)

    def test_angular_rms_is_same_as_equivalent_hz_model(self):
        hz = FourierNoiseDomainVoltage(2 / (1 + 2 * pi * I * fsym))
        angular = AngularFourierNoiseDomainVoltage(2 / (1 + I * omegasym))
        self.assertEqual(simplify(angular.rms().sympy - 1), 0)
        self.assertEqual(simplify(hz.rms().sympy - angular.rms().sympy), 0)

    def test_seeded_netlist_sample_scales_linearly_with_source_asd(self):
        def samples(asd):
            circuit = Circuit('V1 1 0 noise %s\nR1 1 2 1\nC1 2 0 1' % asd)
            return circuit.C1.V.n.sample(np.arange(1024) / 20.0, seed=83)

        np.testing.assert_allclose(samples(6), 3 * samples(2),
                                   rtol=1e-12, atol=1e-12)

    def test_phase_only_rotation_keeps_seeded_autopower(self):
        wave = FourierNoiseDomainVoltage(2 / (1 + I * fsym))
        rotation = FourierNoiseDomainVoltage(2 * I / (1 + I * fsym))
        t = np.arange(1024) / 32.0
        np.testing.assert_allclose(wave.sample(t, seed=20),
                                   rotation.sample(t, seed=20), atol=1e-12)

    def test_white_voltage_variance_matches_one_sided_power(self):
        # Integral to Nyquist: ASD**2 * fs / 2 = 3**2 * 16 / 2.
        v = FourierNoiseDomainVoltage(3).sample(
            np.arange(65536) / 16.0, seed=57)
        self.assertAlmostEqual(np.var(v) / 72, 1, delta=0.025)
