# Paper figure: the basis of the smooth model, with the breakpoints shown where
# they are uniform. Top: the 40 cubic B-splines B_j plotted against
# x = sqrt(m - 250 GeV), the variable in which the breakpoints are equally
# spaced. Bottom: the basis functions phi(m) B_j(m) that the coefficients
# beta_ij multiply, against m (as in fig_basis.pdf).
# The B_j are cubic polynomials in m between breakpoints; plotted against x they
# are smooth bumps of nearly equal width, slightly lopsided.
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # repo root
try:
    from dihiggs.smooth import SplineBasis
except ImportError:            # standalone copy of smooth.py next to this script
    from smooth import SplineBasis
from scipy.interpolate import BSpline

plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 13,
                     'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True})

M_LO, M_HI, M_FIT = 250.0, 1500.0, 1455.0
basis = SplineBasis(n_basis=40, m_lo=M_LO, m_hi=M_HI, threshold=True)

# a fine grid uniform in x = sqrt(m - 250 GeV), and the masses it corresponds to
x = np.linspace(0.0, np.sqrt(M_HI - M_LO), 5001)
m = M_LO + x**2
m[-1] -= 1e-9                                   # stay inside the half-open last interval
x_breaks = np.sqrt(basis.breaks - M_LO)         # the breakpoints in x: equally spaced

# B_j(m) without the threshold factor, and phi(m) B_j(m) with it
Bj = BSpline.design_matrix(m, basis.knots, basis.k).toarray()      # [M, 40]
phi = basis.phi(m)

J = Bj.shape[1]
cmap = plt.cm.turbo
norm = Normalize(vmin=1, vmax=J)
cols = cmap(np.linspace(0.04, 0.96, J))

fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 6.8),
                             gridspec_kw=dict(hspace=0.30, left=0.1, right=0.86, top=0.92, bottom=0.085))

# ---- top: B_j against x ----------------------------------------------------
for j in range(J):
    a1.plot(x, Bj[:, j], color=cols[j], lw=1.3)
a1.plot(x, Bj.sum(1), 'k--', lw=1.0)
a1.text(2.0, 1.04, r'$\sum_j B_j = 1$', fontsize=12, va='bottom')
a1.plot(x_breaks, np.full_like(x_breaks, -0.035), '|', color='k', ms=7, mew=0.8, clip_on=False)
a1.axvspan(np.sqrt(M_FIT - M_LO), x[-1], color='0.9', lw=0, zorder=0)
a1.set_xlim(0, x[-1]); a1.set_ylim(-0.05, 1.45); a1.set_yticks([0, 0.5, 1.0])
a1.set_xlabel(r'$x = \sqrt{m - 250~\mathrm{GeV}}$ [GeV$^{1/2}$]')
a1.set_ylabel(r'$B_j$')
a1.text(0.98, 0.97, r'40 cubic B-splines, clamped knots,' + '\n' + r'breakpoints uniform in $x$',
        transform=a1.transAxes, ha='right', va='top', fontsize=11.5)

# a second axis along the top of the upper panel, labelled in m
m_ticks = np.array([255, 300, 400, 600, 800, 1000, 1200, 1455])
top = a1.secondary_xaxis('top', functions=(lambda xx: xx, lambda xx: xx))
top.set_xticks(np.sqrt(m_ticks - M_LO))
top.set_xticklabels([str(v) for v in m_ticks], fontsize=10)
top.set_xlabel(r'$m$ [GeV]', fontsize=12)
top.tick_params(direction='in')
a1.tick_params(top=False)                        # the secondary axis carries the top ticks

# ---- bottom: phi(m) B_j(m) against m (as in fig_basis.pdf) -----------------
for j in range(J):
    a2.plot(m, phi * Bj[:, j], color=cols[j], lw=1.3)
a2.plot(m, phi, 'k--', lw=1.0, label=r'$\phi(m) = \sqrt{1 - 4m_h^2/m^2}$')
a2.plot(basis.breaks, np.full_like(basis.breaks, -0.035), '|', color='k', ms=7, mew=0.8, clip_on=False)
a2.axvspan(M_FIT, M_HI, color='0.9', lw=0, zorder=0)
a2.set_xlim(M_LO, M_HI); a2.set_ylim(-0.05, 1.2); a2.set_yticks([0, 0.5, 1.0])
a2.legend(frameon=False, loc='upper right', fontsize=12)
a2.set_ylabel(r'$\phi(m)\,B_j(m)$')
a2.set_xlabel(r'$m$ [GeV]')

cax = fig.add_axes([0.885, 0.085, 0.022, 0.835])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.set_label(r'basis function $j$'); cb.set_ticks([1, 10, 20, 30, 40])

fig.savefig('fig_basis_x.pdf'); fig.savefig('fig_basis_x.png', dpi=200)
print('breakpoints', len(basis.breaks), 'spacing in x', np.round(np.diff(x_breaks)[[0, -1]], 4),
      'max |sum-1|', np.abs(Bj.sum(1) - 1).max())
