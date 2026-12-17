# The first four basis functions of the smooth model written out explicitly:
# B_1..B_4 = B_{0,3}..B_{3,3} in the zero-based (de Boor / SciPy) labelling,
# knots tau_0 = ... = tau_3 = m_0 = 255 GeV and tau_{b+3} = m_b.
#
# The variable is s = (m - m_0)/delta, delta = Delta x^2 = 1200/35^2 GeV, in
# which the breakpoints m_b = m_0 + delta b^2 sit at s = b^2.
# Updated: Dec 14 2026: the splines on 255-1455 GeV, J = 38 (before: m_0 = 2 m_h
# = 250 GeV, delta = 1250/37^2 GeV); the pieces in s are the same. B-splines are
# unchanged by an affine change of variable, so the Cox-de Boor recursion on
# the knots s = 0, 0, 0, 0, 1, 4, 9, 16, ... gives exact rational coefficients.
#
# Each piece is checked against the B-splines of dihiggs/smooth.py.
# Used for docs/smooth/knots_bsplines.pdf. Needs sympy and scipy.

import os, sys

import numpy as np
import sympy as sp
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # repo root
from dihiggs.smooth import SplineBasis

s = sp.symbols('s')
tau = [0, 0, 0, 0, 1, 4, 9, 16, 25, 36]          # tau_0 .. tau_9 in units of delta


def B(i, k, iv):
    '''
    The polynomial piece of B_{i,k} on the knot interval [tau_iv, tau_{iv+1}),
    from the Cox-de Boor recursion; a term whose denominator is zero (repeated
    knots) is dropped, the 0/0 = 0 convention.
    '''
    if k == 0:
        return sp.Integer(1 if i == iv else 0)
    out = sp.Integer(0)
    if tau[i + k] != tau[i]:
        out += (s - tau[i]) / sp.Integer(tau[i + k] - tau[i]) * B(i, k - 1, iv)
    if tau[i + k + 1] != tau[i + 1]:
        out += (tau[i + k + 1] - s) / sp.Integer(tau[i + k + 1] - tau[i + 1]) * B(i + 1, k - 1, iv)
    return sp.expand(out)


knots = SplineBasis(threshold=False).knots       # the model's 42 knots in GeV
m0, delta = 255.0, 1200 / 35**2

for j in range(1, 5):
    print(f'B_{j} = B_{{{j - 1},3}}')

    for iv in range(3, 7):                       # the intervals [0,1), [1,4), [4,9), [9,16)
        p = B(j - 1, 3, iv)
        if p == 0:
            continue

        # compare with SciPy at interior points of the interval
        a, b = tau[iv], tau[iv + 1]
        ss = np.linspace(a, b, 7)[1:-1]
        num = BSpline.design_matrix(m0 + delta * ss, knots, 3).toarray()[:, j - 1]
        ana = np.array([float(p.subs(s, x)) for x in ss])

        print(f'  [{a},{b}):  {sp.factor(p)}   |   {sp.collect(p, s)}   max diff {np.abs(num - ana).max():.0e}')
