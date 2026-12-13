# Paper figure: the first four cubic B-splines of the smooth model, B_1..B_4 =
# B_{0,3}..B_{3,3} (SciPy labelling, B_j = B_{j-1,3}), plotted against
# s = (m - 2 m_h)/delta, delta = Delta x^2 = 1250/37^2 GeV. In s the breakpoints
# m_b = 2 m_h + delta b^2 sit at the perfect squares s = b^2, and the clamped
# knots are s = 0, 0, 0, 0, 1, 4, 9, 16. B_1, B_2, B_3 span 3, 2, 1 zero-width
# intervals at s = 0 and have 1, 2, 3 cubic pieces; B_4 is the first full bump.
# The curves are the explicit pieces of docs/smooth/knots_bsplines.pdf, sec. 8,
# checked here against SciPy's B-splines on the same knots.
# Created: Dec 11 2026

import shutil

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline

plt.rcParams.update({"text.usetex": shutil.which('latex') is not None, "font.family": "serif",
                     "font.size": 13, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': False, 'ytick.right': True})

M_H = 125.0
DELTA = 1250.0 / 37**2                                    # GeV
knots = np.array([0, 0, 0, 0, 1, 4, 9, 16, 25, 36, 49], dtype=float)

# the explicit polynomial pieces: (interval, polynomial) for each function
pieces = {
    1: [((0, 1), lambda s: (1 - s)**3)],
    2: [((0, 1), lambda s: 3 * s * (7 * s**2 - 20 * s + 16) / 16),
        ((1, 4), lambda s: (4 - s)**3 / 48)],
    3: [((0, 1), lambda s: s**2 * (108 - 49 * s) / 144),
        ((1, 4), lambda s: (5 * s**3 - 54 * s**2 + 162 * s - 54) / 144),
        ((4, 9), lambda s: (9 - s)**3 / 360)],
    4: [((0, 1), lambda s: s**3 / 36),
        ((1, 4), lambda s: -(3 * s**3 - 24 * s**2 + 24 * s - 8) / 180),
        ((4, 9), lambda s: (s - 2) * (s**2 - 22 * s + 124) / 180),
        ((9, 16), lambda s: (16 - s)**3 / 1260)],
}


def evaluate(j, s):
    # B_j(s) from its pieces; zero outside them
    out = np.zeros_like(s)
    for (a, b), p in pieces[j]:
        inside = (s >= a) & (s < b)
        out[inside] = p(s[inside])
    return out


s = np.linspace(0.0, 17.0, 6801)
B = {j: evaluate(j, s) for j in pieces}

# check against SciPy's B-splines on the same knots
D = BSpline.design_matrix(s[s < 16], knots, 3).toarray()
assert max(np.abs(D[:, j - 1] - B[j][s < 16]).max() for j in pieces) < 1e-12

cols = {1: '#1B6CA8', 2: '#2E933C', 3: '#7B4EA3', 4: '#C0392B'}
fig, ax = plt.subplots(figsize=(7.2, 4.0))
fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.15)

for j in pieces:
    ax.plot(s, B[j], color=cols[j], lw=1.6)

# piece boundaries (breakpoints) as faint dashed lines
for b in [1, 4, 9, 16]:
    ax.axvline(b, color='0.75', lw=0.7, ls='--', zorder=0)

# curve labels at the peaks
for j, (xl, yl) in {1: (0.25, 0.90), 2: (0.95, 0.76), 3: (2.35, 0.68), 4: (5.6, 0.68)}.items():
    ax.text(xl, yl, rf'$B_{j} = B_{{{j - 1},3}}$', color=cols[j], fontsize=12, va='bottom')

ax.set_xlim(0, 17)
ax.set_ylim(0, 1.05)
ax.set_xticks([0, 1, 4, 9, 16])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel(r'$s = (m - 2m_h)/\delta$, \quad $\delta = 1250/37^2$ GeV')
ax.set_ylabel(r'$B_j$')

# top axis: m in GeV
top = ax.secondary_xaxis('top', functions=(lambda x: 2 * M_H + DELTA * x,
                                           lambda m: (m - 2 * M_H) / DELTA))
top.set_xticks([250, 252, 254, 256, 258, 260, 262, 264])
top.tick_params(direction='in')
top.set_xlabel(r'$m$ [GeV]')

fig.savefig('fig_first_four.pdf')
fig.savefig('fig_first_four.png', dpi=200)
