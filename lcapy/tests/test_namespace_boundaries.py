from lcapy import Circuit
import unittest

def component_names(namespace):
    return {line.split()[0] for line in namespace.netlist().splitlines()}

class TestNamespaceBoundaries(unittest.TestCase):
    def test_sibling_namespace_is_not_selected_by_prefix(self):
        circuit = Circuit('a.R1 1 0 10\nab.R2 2 0 20')
        self.assertEqual(component_names(circuit.a), {'a.R1'})
        self.assertEqual(component_names(circuit.a.sch), {'a.R1'})

    def test_reused_parent_namespace_preserves_nested_lookup(self):
        for lines in [('a.R1 1 0 10','a.b.C1 1 0 1','a.bc.C2 2 0 2','a.b.d.R3 1 0 30'),
                      ('a.b.C1 1 0 1','a.b.d.R3 1 0 30','a.R1 1 0 10','a.bc.C2 2 0 2')]:
            with self.subTest(lines=lines):
                circuit = Circuit('\n'.join(lines))
                self.assertIs(circuit.a.b.C1, circuit['a.b.C1'])
                self.assertIs(circuit.a.b.d.R3, circuit['a.b.d.R3'])
                self.assertNotIn('b', circuit.namespaces)
                self.assertNotIn('d', circuit.namespaces)
                self.assertEqual(component_names(circuit.a.b), {'a.b.C1','a.b.d.R3'})
                self.assertEqual(component_names(circuit.a.b.sch), {'a.b.C1','a.b.d.R3'})
