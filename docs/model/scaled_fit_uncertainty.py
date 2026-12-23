# ------------------------------------------------------------------------------
# scaled_fit_uncertainty.py: the fit uncertainty of the B-spline model when the
# noise of each bin is scaled by S (the Particle Data Group's procedure), and a
# check by the bootstrap over spectra. This is the uncertainty the prediction would
# have if the run-to-run errors averaged out in the fit. The paper does not use it:
# appendix A.4 adds the full systematic uncertainty Delta to the fit uncertainty instead.
#
# The fit is linear in beta: beta = H^-1 Phi^T W sigma, with W = 1/(q f). If the
# true variance of a bin is S^2 q f instead of q f, the covariance of beta is
#       H^-1 (Phi^T W S^2 Phi) H^-1.
# The bootstrap draws the training spectra at random with replacement and refits
# (weights and prior fixed); it assumes nothing about S.
#
# Run from docs/model:   python scaled_fit_uncertainty.py     (a few minutes)
# Created: Wed Dec 23 2026
# ------------------------------------------------------------------------------
import os
import numpy as np

HERE  = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, '..', 'paper')

# run docs/paper/smooth_common.py as if from docs/paper
os.chdir(PAPER)
G = {'__file__': os.path.join(PAPER, 'smooth_common.py')}
exec(open('smooth_common.py').read(), G)

N_BOOT = 60

model   = G['SmoothHEFT'].load(G['MODEL_FILE'])
EDGES, CENTRES = G['EDGES'], G['CENTRES']
I = model.basis.integrals(EDGES)                     # [80, J]
A = model.coefficient_integrals(I)                   # [80, 23]
J = I.shape[1]

# ---- the training bins as tables [spectrum, bin] -------------------------------
rows   = G['_split_rows']()['fit']
b      = np.rint(rows['mhh'].to_numpy() * 100 - 0.5).astype(int)
ids, s = np.unique(rows['ID'].to_numpy(), return_inverse=True)
n      = len(ids)

sigma, used = np.zeros((n, 80)), np.zeros((n, 80))
q, theta    = np.zeros((n, 1)), np.zeros((n, 5))
sigma[s, b], used[s, b] = rows['sigma'], 1
q[s, 0]  = rows['quantum']
theta[s] = rows[G['THETA_COLS']].to_numpy(float)

C = G['heft_monomials'](theta)
F = C @ A.T

# the variances of the fit (as in SmoothHEFT.fit_poisson) and the systematic uncertainty
var   = np.where(F > 0, q * np.maximum(F, q), q * (sigma + q))
W     = used / var
Delta = model.epsilon(CENTRES) * (np.abs(C) @ np.abs(A).T)
S2    = 1 + Delta**2 / var

# ---- covariance matrices of beta ------------------------------------------------
def normal_matrix(w):
    '''Phi^T w Phi = sum_k (sum_s w_sk C_s C_s^T) x (I_k I_k^T)'''
    M = np.zeros((23 * J, 23 * J))
    for k in range(80):
        M += np.kron((C * w[:, k:k + 1]).T @ C, np.outer(I[k], I[k]))
    return M

Hinv   = model.H_inverse()
scaled = Hinv @ normal_matrix(W * S2) @ Hinv + (Hinv - Hinv @ normal_matrix(W) @ Hinv)   # + the prior's part

# ---- uncertainties of the bins of the test spectra --------------------------------
Ct, f, noise, Dt = G['D']['C'], G['f'], G['noise'], np.sqrt(G['disc2'])

def bin_sd(V):
    V4, out = V.reshape(23, J, 23, J), np.zeros_like(f)
    for k in range(80):
        K = np.einsum('j,ajbl,l->ab', I[k], V4, I[k], optimize=True)
        out[:, k] = np.einsum('sa,ab,sb->s', Ct, K, Ct, optimize=True)
    return np.sqrt(out)

fit, sc = bin_sd(Hinv), bin_sd(scaled)

# ---- bootstrap over the training spectra -------------------------------------------
R = np.zeros((J, J + 2))
for r in range(J):
    R[r, r:r + 3] = [1, -2, 1]                       # second differences, anchored at the upper end
R     = R[:, :J]
prior = np.kron(np.diag(model.lam), R.T @ R)
rhs   = np.einsum('si,sj->sij', C, (W * sigma) @ I).reshape(n, -1)

check = np.linalg.solve(normal_matrix(W) + prior, rhs.sum(0))
print('the fit is reproduced: max |beta - beta_stored| / max |beta| = %.1e' % (np.abs(check - model.beta).max() / np.abs(model.beta).max()))

rng, preds = np.random.default_rng(1), []
for t in range(N_BOOT):
    w    = np.bincount(rng.integers(0, n, n), minlength=n)[:, None]
    beta = np.linalg.solve(normal_matrix(W * w) + prior, (rhs * w).sum(0))
    preds.append(Ct @ (beta.reshape(23, J) @ I.T))
boot = np.std(preds, 0)

# ---- the numbers ---------------------------------------------------------------------
print('systematic uncertainty Delta / f: median %.2f%%' % (100 * np.median(Dt / f)))
for name, x in [('fit uncertainty', fit), ('fit uncertainty, noise scaled by S', sc), (f'bootstrap ({N_BOOT})', boot)]:
    print(f'{name:36s} / fit: {np.median(x / fit):.2f} (<555 GeV {np.median((x / fit)[:, :20]):.2f}, >555 GeV {np.median((x / fit)[:, 20:]):.2f});  '
          f'/ Poisson: {np.median(x / np.sqrt(noise)):.3f};  / Delta: {np.median(x / Dt):.2f};  / f: {100 * np.median(x / f):.2f}%;  '
          f'exceeds Delta in {100 * np.mean(x > Dt):.1f}% of the bins')

CSM = G['heft_monomials'](np.array([[1.0, 1.0, 0.0, 0.0, 0.0]]))[0]
g   = np.kron(CSM, I.sum(0))
print('SM cross section, 255-1455 GeV: fit uncertainty %.4f fb, with the noise scaled by S %.4f fb' % (
      1e3 * np.sqrt(g @ Hinv @ g), 1e3 * np.sqrt(g @ scaled @ g)))
