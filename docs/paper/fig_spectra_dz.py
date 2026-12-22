# Paper figure: three test spectra, chosen by how strongly their 23 terms cancel
# (weak, typical, strong; in each case the spectrum with the median <z^2> of its
# cancellation fifth). For each: the spectrum, and the pull Z = (sigma - f) / (S sqrt(q f)) for
# S = 1 (Poisson noise only) and with the scale factor S (Poisson noise, fit
# uncertainty and model-error term).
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
DARK, LIGHT, LINE, GREY = '#5B8FC7', '#C9DDF0', '#1B4F8A', '#8A8A8A'
ZMAX = 5.0                                             # range of the z plots

fig = plt.figure(figsize=(6.1, 6.0))
outer = fig.add_gridspec(1, 3, wspace=0.36, left=0.115, right=0.985, top=0.845, bottom=0.185)

for j, (label, s) in enumerate(cols):
    g = outer[0, j].subgridspec(2, 1, height_ratios=[2.1, 1.25], hspace=0.0)
    ax, zx = fig.add_subplot(g[0]), fig.add_subplot(g[1])

    # the spectrum with the fit and total bands
    y  = 1e3 * dens[s]
    sf = 1e3 * np.sqrt(dvar[s])
    st = 1e3 * np.sqrt(dvar[s] + (epsg * dS[s])**2)
    ax.fill_between(mg, y - st, y + st, color=LIGHT, lw=0, label=r'total ($\pm1\sigma$)')
    ax.fill_between(mg, y - sf, y + sf, color=DARK, lw=0, label=r'fit ($\pm1\sigma$)')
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
    ax.text(0.94, 0.95, f'$R_s = {canc[s]:.1f}$\n' + rf'$\langle Z^2\rangle = {z2[s]:.2f}$', transform=ax.transAxes,
            ha='right', va='top', fontsize=10.5, linespacing=1.4)
    ax.set_title(label, fontsize=11.5, pad=57)

    # z: S = 1 (open, grey) and with S (filled); triangles: off the scale
    zx.axhspan(-2, 2, color=LIGHT, lw=0); zx.axhspan(-1, 1, color=DARK, alpha=0.35, lw=0)
    zx.axhline(0, color=LINE, lw=0.6)
    for zz, style, name in [(z_one[s], dict(ms=2.8, mfc='none', mec=GREY, mew=0.6), r'$Z$, $S = 1$'),
                            (z_full[s], dict(ms=2.0, color='k'), r'$Z$, with $S$')]:
        inside = np.abs(zz) <= ZMAX
        zx.plot(mhh[inside], zz[inside], 'o', label=name, **style)
        for sign, marker in [(1, '^'), (-1, 'v')]:
            off = sign * zz > ZMAX
            zx.plot(mhh[off], np.full(off.sum(), sign * 0.94 * ZMAX), marker, **{**style, 'ms': 4})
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

fig.legend(h1 + h2, l1 + l2, ncol=3, fontsize=10.5, frameon=False, loc='lower center',
           bbox_to_anchor=(0.55, 0.0), columnspacing=1.6, handletextpad=0.5, markerscale=1.6)
fig.savefig('fig_spectra_dz.pdf'); fig.savefig('fig_spectra_dz.png', dpi=200)

for label, s in cols:
    print(label, int(s), 'ID', D['id'][s], 'R', round(canc[s], 3), '<z^2> S=1', round(z2[s], 3),
          'with S', round(np.nanmean(z_full[s]**2), 3), 'off scale', int(np.nansum(np.abs(z_one[s]) > ZMAX)))
