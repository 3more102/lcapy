"""State coordinate changes must carry stored initial values."""
import unittest

from lcapy import Matrix, StateSpace, DTStateSpace


class TestTransformInitialState(unittest.TestCase):
    def test_initial_state_transformation(self):
        T = Matrix([[2, 1], [0, 3]])
        x0 = Matrix([2, -1])
        for cls in (StateSpace, DTStateSpace):
            with self.subTest(cls=cls):
                original = cls([[-1, 0], [0, -2]], [2, 1], [[3, 4]], [0],
                               x0=x0)
                changed = original.transform(T)
                self.assertEqual(changed.x0, T * x0)
                self.assertEqual(changed.C * changed.x0, original.C * x0)
                self.assertEqual(changed.G[0], original.G[0])
                self.assertEqual(changed.transform(T.inv()).x0, x0)
                self.assertEqual(original.x0, x0)

    def test_zero_response_at_several_steps(self):
        A = Matrix([[1, 1], [0, 1]]) / 2
        x0 = Matrix([3, 2])
        T = Matrix([[1, 2], [2, -1]])
        original = DTStateSpace(A, [1, 2], [[2, -1]], [0], x0=x0)
        changed = original.transform(T)
        for n in (1, 2, 4, 8):
            with self.subTest(n=n):
                # state_transfer with zero input uses the stored initial state
                x = original.state_transfer([[0]] * n)
                xp = changed.state_transfer([[0]] * n)
                self.assertEqual(xp, T * x)
                self.assertEqual(changed.C * xp, original.C * x)

    def test_implicit_initial_values_remain_lazy(self):
        original = StateSpace([[-1]], [1], [1], [0])
        changed = original.transform(Matrix([[2]]))
        self.assertIsNone(original._x0)
        self.assertIsNone(changed._x0)


if __name__ == '__main__':
    unittest.main()
