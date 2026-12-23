# Paper figure: three test spectra, chosen by how strongly their 23 terms cancel
# (weak, typical, strong; in each case the spectrum with the median <z^2> of its
# cancellation fifth). For each: the spectrum, and the pull Z = (sigma - f) / (S sqrt(q f)) with
# the scale factor S (Poisson noise, fit uncertainty and systematic uncertainty).
# The <Z^2> written in each plot is that of the points shown (with S); the spectra are
# chosen by their <Z^2> for S = 1.
#
# Drawn at the size at which it is printed (text width of a JHEP page, about 6.1 in),
# so the font sizes are the sizes on the page.
# Updated: Dec 22 2026: -2 ln lambda removed, the pull Z is the only measure; R = sum|terms| / sigma
import numpy as np, matplotlib.pyplot as plt
exec(open('smooth_common.py').read())
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 11})

mg, dens, dvar, dS, epsg, th = D['mg'], D['dens'], D['dvar'], D['dS'], D['epsg'], D['th']
mhh = CENTRES

# z for S = 1 and with the scale factor S (bins where POWHEG and the model are both zero are skipped)
use    = (T > 0) | (f > 0)
z_one  = np.where(use, (T - f) / np.sqrt(noise), np.nan)
z_full = np.where(use, (T - f) / np.sqrt(noise + v + disc2), np.nan)

z2 = np.nanmean(z_one**2, 1)                           # <z^2> of each spectrum, S = 1

# cancellation ratio R_s of each spectrum: the average over its bins of R_sk = S_sk / f_sk, weighted by
# the cross section f_sk (1: no cancellation; large: strong cancellation)
canc  = S.sum(1) / f.sum(1)
fifth = np.digitize(canc, np.quantile(canc, [0.2, 0.4, 0.6, 0.8]))    # 0 = weakest, 4 = strongest

def median_spectrum(g):
    idx = np.where(fifth == g)[0]
    return idx[np.argsort(z2[idx])[len(idx) // 2]]

cols = [('weak cancellation', median_spectrum(0)), ('typical', median_spectrum(2)),
        ('strong cancellation', median_spectrum(4))]

names = [r'\kappa_\lambda', r'c_t', r'c_{tt}', r'c_{ggh}', r'c_{gghh}']
BAND, LINE = '#8DB4DE', '#1B4F8A'       # blue: the model
ZMAX = 5.0                                             # range of the z plots

fig = plt.figure(figsize=(6.1, 6.0))
outer = fig.add_gridspec(1, 3, wspace=0.36, left=0.115, right=0.985, top=0.845, bottom=0.185)

for j, (label, s) in enumerate(cols):
    g = outer[0, j].subgridspec(2, 1, height_ratios=[2.1, 1.25], hspace=0.0)
    ax, zx = fig.add_subplot(g[0]), fig.add_subplot(g[1])

    # the spectrum with the uncertainty in the prediction: the fit uncertainty and the systematic
    # uncertainty in quadrature. (It does not include the Poisson noise of POWHEG, which is shown
    # by the error bars of the points.)
    y  = 1e3 * dens[s]
    st = 1e3 * np.sqrt(dvar[s] + (epsg * dS[s])**2)
    ax.fill_between(mg, y - st, y + st, color=BAND, lw=0, label=r'uncertainty in the prediction ($\pm1\sigma$)')
    ax.plot(mg, y, color=LINE, lw=1.0, label=r'B-spline model')

    ok = T[s] > 0
    ax.errorbar(mhh[ok], 1e3 * T[s][ok] / 15, yerr=1e3 * np.sqrt(T[s][ok] * qt[s]) / 15,
                fmt='o', ms=1.6, lw=0.6, color='k', label='POWHEG')
    ax.set_yscale('log')
    lo = np.nanmin(np.where(ok, 1e3 * T[s] / 15, np.nan)); hi = 1e3 * T[s].max() / 15
    ax.set_ylim(max(lo / 3, 1e-6 * hi), hi * 5)

    # the five couplings above the plot; R and <z^2> in its empty upper right corner
    c = [f'${nm} = {x:.2f}$' for nm, x in zip(names, th[s])]
    ax.text(0.5, 1.03, c[0] + '\n' + c[1] + ', ' + c[2] + '\n' + c[3] + '\n' + c[4], transform=ax.transAxes,
            ha='center', va='bottom', fontsize=9.5, linespacing=1.2)
    ax.text(0.94, 0.95, f'$R_s = {canc[s]:.1f}$\n' + rf'$\langle Z^2\rangle = {np.nanmean(z_full[s]**2):.2f}$', transform=ax.transAxes,
            ha='right', va='top', fontsize=10.5, linespacing=1.4)
    ax.set_title(label, fontsize=11.5, pad=57)

    # Z with the scale factor S; triangles: off the scale
    zx.axhspan(-2, 2, color='0.93', lw=0); zx.axhspan(-1, 1, color='0.85', lw=0)     # guides: |Z| < 2 and |Z| < 1
    zx.axhline(0, color='0.4', lw=0.6)
    zz     = z_full[s]
    inside = np.abs(zz) <= ZMAX
    zx.plot(mhh[inside], zz[inside], 'o', ms=2.0, color='k', label=r'$Z$, with $S$')
    for sign, marker in [(1, '^'), (-1, 'v')]:
        off = sign * zz > ZMAX
        zx.plot(mhh[off], np.full(off.sum(), sign * 0.94 * ZMAX), marker, ms=4, color='k')
    zx.set_ylim(-ZMAX, ZMAX); zx.set_yticks([-4, -2, 0, 2, 4])

    for a_ in (ax, zx):
        a_.set_xlim(255, 1455); a_.set_xticks([500, 1000])
        a_.tick_params(labelsize=10.5, direction='in', which='both', top=True, right=True)
    ax.tick_params(labelbottom=False)
    zx.set_xlabel(r'$m_{hh}$ [GeV]', fontsize=12)

    if j == 0:
        ax.set_ylabel(r'$d\sigma/dm_{hh}$ [fb/GeV]', fontsize=12)
        zx.set_ylabel(r'$Z$', fontsize=12)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = zx.get_legend_handles_labels()

# legend in two rows: the top plots (model, band, POWHEG) and the bottom plots (Z)
h = dict(zip(l1, h1))
top = ['B-spline model', next(k for k in l1 if 'uncertainty' in k), 'POWHEG']
opts = dict(fontsize=10, frameon=False, loc='lower center', columnspacing=1.4, handletextpad=0.5, handlelength=1.6)
fig.legend([h[k] for k in top], top, ncol=3, bbox_to_anchor=(0.53, 0.035), **opts)
fig.legend(h2, l2, ncol=1, bbox_to_anchor=(0.53, 0.0), markerscale=1.6, **opts)
fig.savefig('fig_spectra_dz.pdf'); fig.savefig('fig_spectra_dz.png', dpi=200)

for label, s in cols:
    print(label, int(s), 'ID', D['id'][s], 'R', round(canc[s], 3), '<z^2> S=1', round(z2[s], 3),
          'with S', round(np.nanmean(z_full[s]**2), 3), 'off scale', int(np.nansum(np.abs(z_full[s]) > ZMAX)))
