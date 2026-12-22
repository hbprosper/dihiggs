# ------------------------------------------------------------------------------
# fig_coefficient_panels.py: paper figures comparing the 23 coefficient functions
# a_i(m) of the B-spline model and of the neural network model, from 255 to
# 1455 GeV, without uncertainty bands. Six plots per figure:
#
#   fig_coefficients_1_6.pdf      a_1  ... a_6
#   fig_coefficients_7_12.pdf     a_7  ... a_12
#   fig_coefficients_13_18.pdf    a_13 ... a_18
#   fig_coefficients_19_23.pdf    a_19 ... a_23, and in the sixth plot all 23
#                                 functions of the B-spline model on one scale
#
# The figures are drawn at the size at which they are printed (the text width of
# a JHEP page, about 6.1 in), so the font sizes below are the sizes on the page:
# include them with \includegraphics[width=\textwidth]{...}.
#
# Run from docs/paper:   python fig_coefficient_panels.py     (a few seconds)
# Created: Mon Dec 21 2026 (as fig_coefficients_1_6.py, a_1 ... a_6 only)
# Updated: Tue Dec 22 2026: all 23 functions
# ------------------------------------------------------------------------------
import os, sys
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

PAPER = os.path.dirname(os.path.abspath(__file__))
REPO  = os.path.abspath(os.path.join(PAPER, '..', '..'))
sys.path.insert(0, REPO)                      # use the repository's dihiggs package

from dihiggs.smooth import SmoothHEFT
from dihiggs.heftnet import HEFTDensity
from dihiggs.plotting import latex_available

# ---- settings ------------------------------------------------------------------
SPLINE_RUN  = 'SMOOTH_J38'
NETWORK_RUN = 'FTD_SiLU_huber_d2_pearson_curv1e-06_sqrt255'

WIDTH, HEIGHT = 6.1, 3.85                     # inches, as printed (two figures fit on a page)
FONT_LABEL    = 12                            # axis labels, legend (points, as printed)
FONT_NAME     = 14                            # the names a_i in the plots
FONT_TICK     = 10.5                          # tick labels

SPLINE_STYLE  = dict(color='#8DB4DE', lw=3.6, ls='-')             # wide and light, underneath
NETWORK_STYLE = dict(color='#111111', lw=1.1, ls=(0, (5, 2.5)))   # thin and dark, on top
ALL_STYLE     = dict(color='#1B4F8A', lw=0.9, ls='-')             # the 23 functions together

plt.rcParams.update({'text.usetex': latex_available(), 'font.family': 'serif',
                     'font.size': FONT_LABEL,
                     'xtick.labelsize': FONT_TICK, 'ytick.labelsize': FONT_TICK,
                     'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True,
                     'axes.linewidth': 0.8})

# ---- the two models --------------------------------------------------------------
runs = os.path.join(REPO, 'code', 'runs')

spline = SmoothHEFT.load(os.path.join(runs, SPLINE_RUN, 'smooth_model.npz'))

# rebuild the network from the settings stored with the run, then load its parameters
folder  = os.path.join(runs, NETWORK_RUN)
config  = yaml.safe_load(open(os.path.join(folder, 'dihiggs_config.yaml')))
density = config['density']
network = HEFTDensity(activation=config['activation'], threshold=density['threshold'],
                      n_nodes=density['n_nodes'], input_map=density['input_map'])
network.load(os.path.join(folder, 'dihiggs_params.pth'))
network = network.double()

# ---- the coefficient functions, converted from pb/GeV to fb/GeV --------------------
m = np.linspace(255.0, 1455.0, 2401)          # 0.5 GeV steps

a_spline  = 1e3 * spline.coefficients(m)[0]   # [2401, 23]
a_network = 1e3 * network.coefficients(m)     # [2401, 23]


def format_axes(ax, largest):
    '''
    The settings common to all plots. largest: the largest |a_i| in the plot;
    if it is below 0.01 fb/GeV the tick labels are given in units of 10^-3,
    which is then written above the axis.
    '''
    ax.axhline(0, color='0.75', lw=0.6, zorder=0)

    ax.set_xlim(255, 1455)
    ax.set_xticks([500, 900, 1300])

    ax.margins(y=0.13)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))

    if largest < 0.01:
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, -3), useMathText=True)
        ax.yaxis.get_offset_text().set_fontsize(FONT_TICK)


def compare(ax, i):
    '''Function a_i (i = 1 ... 23) of the two models; returns the two lines.'''
    y = a_spline[:, i - 1]

    line_s, = ax.plot(m, y, **SPLINE_STYLE)
    line_n, = ax.plot(m, a_network[:, i - 1], **NETWORK_STYLE)

    # put the name of the function in the corner that the curve leaves empty:
    # top right if the function is mostly positive, bottom right otherwise
    positive = y.max() > -y.min()
    ax.text(0.92, 0.90 if positive else 0.10, f'$a_{{{i}}}$', transform=ax.transAxes,
            ha='right', va='top' if positive else 'bottom', fontsize=FONT_NAME)

    format_axes(ax, np.abs(y).max())
    return line_s, line_n


def superimpose(ax):
    '''All 23 functions of the B-spline model on one scale.'''
    ax.plot(m, a_spline, **ALL_STYLE)

    ax.text(0.92, 0.90, r'$a_1$--$a_{23}$', transform=ax.transAxes,
            ha='right', va='top', fontsize=FONT_NAME)

    format_axes(ax, np.abs(a_spline).max())


def figure(first, last, name):
    '''One figure: the functions first ... last; a free sixth plot shows all 23.'''
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, HEIGHT), sharex=True)

    for i, ax in zip(range(first, first + 6), axes.flat):
        if i <= last:
            lines = compare(ax, i)
        else:
            superimpose(ax)

    fig.supxlabel(r'$m_{hh}$ [GeV]', fontsize=FONT_LABEL, x=0.555, y=0.02)
    fig.supylabel(r'$a_i(m_{hh})$ [fb/GeV]', fontsize=FONT_LABEL, x=0.012, y=0.51)

    fig.legend(lines, ['B-spline model', 'neural network model'], loc='upper center',
               ncol=2, frameon=False, fontsize=FONT_LABEL, handlelength=2.4, columnspacing=2.5,
               bbox_to_anchor=(0.55, 1.01))

    # the rows are further apart when the factor 10^-3 is written above the lower one
    small = np.abs(a_spline[:, first - 1:last]).max(0).min() < 0.01
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.15, top=0.855 if small else 0.89,
                        wspace=0.36, hspace=0.27 if small else 0.11)

    fig.savefig(os.path.join(PAPER, name + '.pdf'))
    fig.savefig(os.path.join(PAPER, name + '.png'), dpi=300)
    plt.close(fig)


# ---- the four figures ----------------------------------------------------------------
figure( 1,  6, 'fig_coefficients_1_6')
figure( 7, 12, 'fig_coefficients_7_12')
figure(13, 18, 'fig_coefficients_13_18')
figure(19, 23, 'fig_coefficients_19_23')

# ---- how well the two agree: r.m.s. difference over the maximum of |a_i| -------------
for i in range(23):
    d = a_network[:, i] - a_spline[:, i]
    peak = np.abs(a_spline[:, i]).max()
    print(f'a_{i + 1:<2d}: max|a| = {peak:.4f} fb/GeV, r.m.s. difference {100 * np.sqrt(np.mean(d**2)) / peak:.2f}%, '
          f'largest {100 * np.abs(d).max() / peak:.2f}% at {m[np.abs(d).argmax()]:.0f} GeV')
