# ----------------------------------------------------------------------------
# plotting.py: helpers for the plots in the notebooks
#
# P. Bhat, N. De Filippis, K.F. Johnson, H.B. Prosper, R. Starnes
# Created: Thu Dec 17 2026
# ----------------------------------------------------------------------------
import shutil
import subprocess


def latex_available():
    '''
    True if matplotlib can typeset the text of plots with LaTeX
    (rcParams["text.usetex"] = True), False otherwise.

    Two things are needed: a latex executable on the PATH, and the cm-super
    fonts, which matplotlib requires (it checks for their style file
    type1ec.sty and stops with "Missing cm-super package" if it is absent).
    A partial TeX installation has latex but not cm-super, so checking for
    latex alone is not enough. The style file is looked up with kpsewhich,
    TeX's own file finder, which comes with every TeX installation.

    Use:
        plt.rcParams.update({"text.usetex": latex_available(), ...})
    '''
    if shutil.which('latex') is None or shutil.which('kpsewhich') is None:
        return False

    try:
        # kpsewhich prints the full path of the file if TeX can find it,
        # and nothing if it cannot
        found = subprocess.run(['kpsewhich', 'type1ec.sty'], capture_output=True,
                               text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False

    return found != ''
