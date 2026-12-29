import tempfile
import unittest
from pathlib import Path

from lcapy import Circuit
from lcapy.state import state


class TestNetfileContext(unittest.TestCase):
    def assertRestoresContext(self, operation):
        previous = state.context
        stack = list(state.previous_context)
        try:
            with self.assertRaises(ValueError):
                operation()
            self.assertIs(state.context, previous)
            self.assertEqual(state.previous_context, stack)
        finally:
            # Allow the unpatched implementation to report independent failures.
            while len(state.previous_context) > len(stack):
                state.restore_context()

    def test_invalid_component_restores_context(self):
        circuit = Circuit()
        self.assertRestoresContext(lambda: circuit.add("this is not valid"))
        circuit.add("R1 1 0 10")
        self.assertEqual(circuit.R1.R, 10)

    def test_invalid_file_restores_context(self):
        circuit = Circuit()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.sch"
            path.write_text("R1 1 0 10\nthis is not valid\n")
            self.assertRestoresContext(lambda: circuit.netfile_add(str(path)))
        # Parse is not transactional: already-added valid components remain.
        self.assertEqual(circuit.R1.R, 10)


if __name__ == "__main__":
    unittest.main()
