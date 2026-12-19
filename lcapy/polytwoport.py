"""This module provides preliminary support for polyphase two-ports.
For three-phase systems, these are actually six-ports.  They extend
the concept of cascade matrices (ABCD matrices) for polyphase systems.

Copyright 2020 Michael Hayes, UCECE

"""


from .matrix import Matrix
from .expr import expr, Expr
from .polyphase import polyphase_decompose_matrix, polyphase_compose_matrix
from .polyphase import alpha_simplify3
from sympy import Add


class Polytwoport(Matrix):

    @classmethod
    def series(cls, *args, Zn=0):
        """The args are series impedances, for example:

         X = Polytwoport.series('Za', 'Zb', 'Zc')

        """

        args = [expr(arg) for arg in args]
        N = len(args)

        Zn = expr(Zn).expr

        I = Matrix.eye(N)

        obj = cls(Matrix.zeros(2 * N))
        obj.A = I
        obj.B = Matrix.diag(args) + Matrix.ones(N) * Zn
        obj.D = I
        return obj

    @classmethod
    def _neutral_shunt(cls, admittances, ground_admittance=0):
        N = len(admittances)
        total = Add(*admittances, ground_admittance)
        if total.is_zero is True:
            raise ValueError('Cannot eliminate a neutral with zero total neutral admittance')

        # Eliminate Vneutral using KCL: total * Vneutral = sum(Yi * Vi).
        # Each phase current is Ii = Yi * (Vi - Vneutral).
        Y = Matrix(admittances)
        obj = cls(Matrix.eye(2 * N))
        obj.C = Matrix.diag(*admittances) - Y * Y.T / total
        return obj

    @classmethod
    def shunt(cls, *args):
        """Build a shunt with phase admittances to a floating neutral."""

        admittances = [expr(arg).expr for arg in args]
        return cls._neutral_shunt(admittances)

    @classmethod
    def star(cls, *args):
        """Build a three-phase shunt with an optional ground path.

        Supply the three phase admittances followed by the neutral-to-ground
        admittance (zero for an open ground path).
        """

        if len(args) != 4:
            raise ValueError('Can only handle N=3')

        admittances = [expr(arg).expr for arg in args]
        return cls._neutral_shunt(admittances[:-1], admittances[-1])

    @property
    def N_phases(self):
        return self.shape[0] // 2

    @property
    def N(self):
        return self.N_phases

    @property
    def A(self):
        return self[0:self.N, 0:self.N]

    @property
    def B(self):
        return self[0:self.N, self.N:]

    @property
    def C(self):
        return self[self.N:, 0:self.N]

    @property
    def D(self):
        return self[self.N:, self.N:]

    @A.setter
    def A(self, A):
        self[0:self.N, 0:self.N] = A

    @B.setter
    def B(self, B):
        self[0:self.N, self.N:] = B

    @C.setter
    def C(self, C):
        self[self.N:, 0:self.N] = C

    @D.setter
    def D(self, D):
        self[self.N:, self.N:] = D

    def transform(self, W=None, Winv=None, simplify=True):

        if W is None:
            W = polyphase_decompose_matrix(self.N)

        if Winv is None:
            Winv = polyphase_decompose_matrix(self.N)

        new = self * 0

        new.A = Winv * self.A * W
        new.B = Winv * self.B * W
        new.C = Winv * self.C * W
        new.D = Winv * self.D * W

        if simplify:
            new = new.alpha_simplify()

        return new

    def alpha_simplify(self, alpha=None):

        if self.N != 3:
            return self

        return alpha_simplify3(self, alpha)
