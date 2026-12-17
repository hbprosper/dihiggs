# Derive the pieces of the end B-splines B_1, B_2, B_3 (B_{-3,3}, B_{-2,3}, B_{-1,3})
# from the Cox-de Boor recursion with 0/0 = 0, symbolically, and check them
# numerically against the B-splines of dihiggs/smooth.py. Used for
# docs/smooth/knots_bsplines.pdf, section 7. Run from anywhere; needs sympy and scipy.
#
# NOTE on labels: this script numbers the knots by the breakpoint index,
# t_{-3} = t_{-2} = t_{-1} = t_0 = m_lo (255 GeV since Dec 14 2026; 2 m_h = 250 GeV
# before), so B_j = B_{j-4,3}. The numerical check uses the model's current basis. The note now uses
# the zero-based SciPy labelling, B_j = B_{j-1,3}: add 3 to every knot index and
# to the first index of every B_{n,k} printed here (t_0 here is t_3 there).
import os, sys
import numpy as np
import sympy as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # repo root
from dihiggs.smooth import SplineBasis
from scipy.interpolate import BSpline

m = sp.Symbol('m')
t0, t1, t2, t3 = sp.symbols('t_0 t_1 t_2 t_3', real=True)

# knots t_{-3..4} with the clamped end: t_{-3} = t_{-2} = t_{-1} = t_0
t4 = sp.Symbol('t_4', real=True)
T = {-3: t0, -2: t0, -1: t0, 0: t0, 1: t1, 2: t2, 3: t3, 4: t4}

def B(n, k, interval):
    '''B_{n,k} restricted to the knot interval [t_interval, t_interval+1) (a polynomial).'''
    if k == 0:
        return sp.Integer(1) if n == interval else sp.Integer(0)
    out = sp.Integer(0)
    d1 = T[n + k] - T[n]
    if d1 != 0:
        out += (m - T[n]) / d1 * B(n, k - 1, interval)
    d2 = T[n + k + 1] - T[n + 1]
    if d2 != 0:
        out += (T[n + k + 1] - m) / d2 * B(n + 1, k - 1, interval)
    return sp.simplify(out)

pieces = {}
for name, n in [('B_1', -3), ('B_2', -2), ('B_3', -1)]:
    for iv in range(0, n + 4):                      # the intervals [t_iv, t_iv+1) under B_{n,3}
        if T[iv] == T[iv + 1]:
            continue
        expr = sp.factor(B(n, 3, iv))
        pieces[(name, iv)] = expr
        print(f'{name} on [t_{iv}, t_{iv+1}):  {expr}')
        print('   latex:', sp.latex(expr))

# numerical check against the code
basis = SplineBasis()
br = basis.breaks
vals = {t0: br[0], t1: br[1], t2: br[2], t3: br[3], t4: br[4]}
worst = 0.0
for (name, iv), expr in pieces.items():
    j = int(name.split('_')[1]) - 1                    # code index
    f = sp.lambdify(m, expr.subs(vals), 'numpy')
    lo, hi = float(vals[[t0, t1, t2, t3, t4][iv]]), float(vals[[t0, t1, t2, t3, t4][iv + 1]])
    mm = np.linspace(lo, hi, 101)[:-1]
    ref = BSpline.design_matrix(mm, basis.knots, 3).toarray()[:, j]
    worst = max(worst, np.abs(f(mm) - ref).max())
print('largest difference from the code over all pieces:', worst)

# peak values of B_1..B_4 and of the last four (by symmetry) on the real knots
mm = np.linspace(basis.m_lo, basis.m_hi - 1e-9, 200001)
Bm = BSpline.design_matrix(mm, basis.knots, 3).toarray()
J = basis.J
for j in [0, 1, 2, 3, J - 4, J - 3, J - 2, J - 1]:
    print(f'B_{j+1}: max {Bm[:, j].max():.4f} at m = {mm[Bm[:, j].argmax()]:.2f} GeV')
