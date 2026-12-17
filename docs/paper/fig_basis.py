# Paper figure: the basis functions phi(m) B_j(m) of the smooth model, which the
# coefficients beta_ij multiply: 38 cubic B-splines B_j(m) times the threshold
# factor phi(m). The 36 breakpoints are m_b = 255 GeV + x_b^2 with
# x_b = b sqrt(1200 GeV)/35, b = 0, ..., 35: uniform in x = sqrt(m - 255 GeV),
# so the B-splines live on non-uniform intervals in m, short at low mass. The
# knot vector is clamped (each end point repeated), so the B_j sum to 1
# everywhere on [255, 1455] GeV, the fitted range.
# Updated: Dec 10 2026 HBP: m instead of m_hh; the knot formula on the figure
# Updated: Dec 14 2026 HBP: the splines on 255-1455 GeV, J = 38
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # repo root
try:
    from dihiggs.smooth import SplineBasis
except ImportError:            # standalone copy of smooth.py next to this script
    from smooth import SplineBasis

plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 13,
                     'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True})
basis = SplineBasis()                           # the model's basis: 255-1455 GeV, J = 38
m = np.linspace(255.0, 1455.0, 5001)
m[-1] -= 1e-9                                   # stay inside the half-open last interval

# B_j(m) without the threshold factor, and phi(m) B_j(m) with it
from scipy.interpolate import BSpline

Bj   = BSpline.design_matrix(m, basis.knots, basis.k).toarray()      # [M, 38]
phi  = basis.phi(m)
J    = Bj.shape[1]
cmap = plt.cm.turbo
norm = Normalize(vmin=1, vmax=J)
cols = cmap(np.linspace(0.04, 0.96, J))

fig, ax = plt.subplots(1, 1, figsize=(7.2, 3.2), sharex=True,
                             gridspec_kw=dict(hspace=0.06, left=0.1, right=0.86, top=0.95, bottom=0.16))
for j in range(J):
    ax.plot(m, phi * Bj[:, j], color=cols[j], lw=1.3)
ax.plot(m, phi, 'k--', lw=1.0)
ax.text(600, 0.82, r'$\phi(m) = \sqrt{1 - 4m_h^2/m^2}$')

# breakpoints (knots) as ticks along the bottom of each pane
ax.plot(basis.breaks, np.full_like(basis.breaks, -0.035), '|', color='k', ms=7, mew=0.8,
        clip_on=False)
ax.set_xlim(255, 1455)

ax.set_ylabel(r'$\phi(m)\,B_j(m)$')
ax.set_xlabel(r'$m$ [GeV]')

# the colour bar spans the height of the plot (bottom 0.16, top 0.95)
cax = fig.add_axes([0.885, 0.16, 0.022, 0.79])
cb  = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.set_label(r'basis function $j$'); cb.set_ticks([1, 10, 20, 30, 38])
fig.savefig('fig_basis.pdf'); fig.savefig('fig_basis.png', dpi=200)

print('breakpoints', len(basis.breaks), 'first few', np.round(basis.breaks[:5], 1),
      'max |sum-1|', np.abs(Bj.sum(1) - 1).max())
