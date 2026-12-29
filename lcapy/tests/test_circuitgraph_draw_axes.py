"""Regression tests for circuit graph drawing into caller-owned axes."""
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib import rc_context

from lcapy import Circuit


def circuit_graph():
    return Circuit('V1 1 0 2\nR1 1 2 1\nR2 2 0 3').circuit_graph()


class CircuitGraphDrawAxesTests(unittest.TestCase):

    def setUp(self):
        self.addCleanup(plt.close, 'all')

    def test_labels_on_supplied_axes_not_current_axes(self):
        graph = circuit_graph()
        _, (target, current) = plt.subplots(1, 2)
        plt.sca(current)
        current.text(0.2, 0.2, 'Other subplot')

        graph.draw(axes=target)

        self.assertEqual(
            {text.get_text() for text in target.texts},
            {'0', '1', '2', 'V1', 'R1', 'R2'})
        self.assertEqual(
            [text.get_text() for text in current.texts], ['Other subplot'])

    def test_saved_svg_uses_supplied_axes_figure(self):
        graph = circuit_graph()
        target_figure, target = plt.subplots()
        target.set_title('Circuit figure')
        _, current = plt.subplots()
        current.set_title('Unrelated figure')
        with tempfile.TemporaryDirectory() as tmp, rc_context(
                {'svg.fonttype': 'none'}):
            path = Path(tmp) / 'circuit.svg'
            graph.draw(filename=path, axes=target)
            root = ElementTree.parse(path).getroot()
            labels = {' '.join(node.itertext()).strip()
                      for node in root.iter('{http://www.w3.org/2000/svg}text')}
        self.assertIn('Circuit figure', labels)
        self.assertNotIn('Unrelated figure', labels)
        self.assertTrue({'0', '1', '2', 'V1', 'R1', 'R2'} <= labels)
        self.assertIsNot(plt.gcf(), target_figure)

    def test_plain_figure_axes(self):
        graph = circuit_graph()
        figure = Figure()
        FigureCanvasAgg(figure)
        target = figure.subplots()
        with tempfile.TemporaryDirectory() as tmp, rc_context(
                {'svg.fonttype': 'none'}):
            path = Path(tmp) / 'circuit.svg'
            graph.draw(filename=path, axes=target)
            root = ElementTree.parse(path).getroot()
            labels = {' '.join(node.itertext()).strip()
                      for node in root.iter('{http://www.w3.org/2000/svg}text')}
        self.assertTrue({'0', '1', '2', 'V1', 'R1', 'R2'} <= labels)

    @unittest.skipUnless(hasattr(Figure, 'subfigures'),
                         'Matplotlib does not support subfigures')
    def test_subfigure_axes_save_root_figure(self):
        graph = circuit_graph()
        figure = plt.figure()
        target = figure.subfigures(1, 1).subplots()
        figure.suptitle('Root figure')
        plt.subplots()
        with tempfile.TemporaryDirectory() as tmp, rc_context(
                {'svg.fonttype': 'none'}):
            path = Path(tmp) / 'circuit.svg'
            graph.draw(filename=path, axes=target)
            root = ElementTree.parse(path).getroot()
            labels = {' '.join(node.itertext()).strip()
                      for node in root.iter('{http://www.w3.org/2000/svg}text')}
        self.assertTrue({'Root figure', '0', '1', '2', 'V1', 'R1', 'R2'}
                        <= labels)

    def test_default_axes_and_save(self):
        graph = circuit_graph()
        with tempfile.TemporaryDirectory() as tmp, rc_context(
                {'svg.fonttype': 'none'}):
            path = Path(tmp) / 'circuit.svg'
            graph.draw(filename=path)
            root = ElementTree.parse(path).getroot()
            labels = {' '.join(node.itertext()).strip()
                      for node in root.iter('{http://www.w3.org/2000/svg}text')}
        self.assertTrue({'0', '1', '2', 'V1', 'R1', 'R2'} <= labels)


if __name__ == '__main__':
    unittest.main()
