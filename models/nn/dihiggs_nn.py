# ------------------------------------------------------------------------------
# dihiggs_nn.py: the neural network model of the gluon-fusion di-Higgs spectrum at
# NLO in QCD, sqrt(s) = 13 TeV, in the Higgs effective field theory (HEFT).
#
# Stand-alone: needs only NumPy (not PyTorch) and nn_model.txt next to this file.
#
#     from dihiggs_nn import DiHiggsNN
#     model = DiHiggsNN()
#     sigma, sd = model.spectrum([1, 1, 0, 0, 0])      # the SM; fb in each 15 GeV bin
#
# The model:
#     d sigma/dm (m; theta) = sum_i C_i(theta) a_i(m),   i = 1 ... 23
#     a_i(m) = phi(m) P_i(z) exp(Q_i(z)),   z = 2 sqrt((m - 255)/1200) - 1
# with C_i known monomials of theta = (kappa_lambda, c_t, c_tt, c_ggh, c_gghh), P a
# fully connected network (SiLU activations, tanh outputs), Q one linear layer and
# phi(m) = sqrt(1 - 4 m_h^2/m^2). It is an independent check of the B-spline model,
# which is the recommended one.
#
# Test:  python dihiggs_nn.py          (compares with reference.txt)
#
# P. Bhat, N. De Filippis, K.F. Johnson, H.B. Prosper, R. Starnes
# https://github.com/hbprosper/dihiggs
# ------------------------------------------------------------------------------
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def monomials(theta):
    '''The 23 monomials C_i(theta), for theta [N, 5]: an array [N, 23].'''
    kl, ct, ctt, cg, cgg = np.atleast_2d(np.asarray(theta, dtype=np.float64)).T
    return np.column_stack((
        ct**4,          ctt**2,         ct**2*kl**2,    cg**2*kl**2,    cgg**2,
        ctt*ct**2,      kl*ct**3,       ct*kl*ctt,      cg*kl*ctt,      ctt*cgg,
        cg*kl*ct**2,    cgg*ct**2,      kl**2*cg*ct,    cgg*ct*kl,      cg*cgg*kl,
        ct**3*cg,       ct*ctt*cg,      ct*cg**2*kl,    ct*cg*cgg,      ct**2*cg**2,
        ctt*cg**2,      cg**3*kl,       cg**2*cgg))


def read_model(filename):
    '''Read a model file: "name n" followed by n numbers, repeated; # starts a comment.'''
    with open(filename) as f:
        words = [w for line in f for w in line.split('#')[0].split()]
    out, k = {}, 0
    while k < len(words):
        name, n = words[k], int(words[k + 1])
        out[name] = np.array(words[k + 2:k + 2 + n], dtype=np.float64)
        k += 2 + n
    return out


class DiHiggsNN:
    '''
    The neural network model. theta is always (kappa_lambda, c_t, c_tt, c_ggh, c_gghh):
    one point [5] or several [N, 5]. Masses are in GeV, cross sections in fb.
    '''
    BIN     = 15.0    # GeV: the bin width of the POWHEG spectra
    N_GAUSS = 8       # Gauss-Legendre nodes per 15 GeV, as in the training

    def __init__(self, folder=HERE):
        d = read_model(os.path.join(folder, 'nn_model.txt'))
        self.m_lo, self.m_hi = d['range']
        self.m_h   = d['m_h'][0]
        self.eps   = d['eps_poly']                     # ln epsilon = polynomial in u = (m - 855)/600
        self.edges = self.m_lo + self.BIN * np.arange(81)

        # the layers of P, in order, and Q: (weights [outputs, inputs], biases [outputs])
        def layer(name):
            b = d[name + '.bias']
            return d[name + '.weight'].reshape(len(b), -1), b
        self.P = [layer(f'P{k}') for k in range(int(d['n_layers'][0]))]
        self.Q = layer('Q')

    # ---- the functions ----------------------------------------------------------
    def coefficients(self, m):
        '''The 23 functions a_i(m) (pb/GeV) at the masses m: [len(m), 23].'''
        m = np.atleast_1d(np.asarray(m, dtype=np.float64))
        z = 2.0 * np.sqrt(np.clip(m - self.m_lo, 0.0, None) / (self.m_hi - self.m_lo)) - 1.0
        z = z[:, None]

        y = z
        for k, (W, b) in enumerate(self.P):
            y = y @ W.T + b
            if k < len(self.P) - 1:
                y = y / (1.0 + np.exp(-y))             # SiLU
        W, b = self.Q
        phi  = np.sqrt(np.clip(1.0 - 4.0 * self.m_h**2 / m**2, 0.0, None))
        return phi[:, None] * np.tanh(y) * np.exp(z @ W.T + b)

    def epsilon(self, m):
        '''The relative systematic uncertainty in the integrals of the a_i, at the masses m.'''
        return np.exp(np.polyval(self.eps, (np.asarray(m, dtype=np.float64) - 855.0) / 600.0))

    # ---- the predictions ----------------------------------------------------------
    def spectrum(self, theta, edges=None):
        '''
        The cross section (fb) in each bin and its systematic uncertainty (fb): (sigma, sd),
        two arrays [N, n_bins] (or [n_bins] for one theta). edges: increasing bin edges
        within 255-1455 GeV; None for the 80 bins of 15 GeV.

        sd is epsilon(m) sum_i |C_i A_ki|, with A_ki the integral of a_i over bin k and
        epsilon at the bin centre, taken from the B-spline model. It is defined for 15 GeV
        bins; a wider bin is cut into bins of at most 15 GeV, whose uncertainties are added
        linearly (the conservative choice). The network has no fit uncertainty.
        '''
        edges = self.edges if edges is None else np.asarray(edges, dtype=np.float64)
        self._check(edges)
        C = monomials(theta)
        x, w = np.polynomial.legendre.leggauss(self.N_GAUSS)

        sigma, sd = np.zeros((2, len(C), len(edges) - 1))
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            cut  = np.linspace(a, b, int(np.ceil((b - a) / self.BIN - 1e-9)) + 1)
            mid  = 0.5 * (cut[1:] + cut[:-1])
            half = 0.5 * (cut[1:] - cut[:-1])
            nodes = (mid[:, None] + half[:, None] * x).ravel()
            A  = (self.coefficients(nodes).reshape(len(mid), len(x), 23) * w[:, None]).sum(1) * half[:, None]
            sigma[:, k] = (C @ A.T).sum(1)
            sd[:, k]    = (np.abs(C) @ np.abs(A).T) @ self.epsilon(mid)
        return self._out(theta, 1e3 * sigma, 1e3 * sd)

    def density(self, theta, m):
        '''
        d sigma/dm (fb/GeV) at the masses m and its systematic uncertainty: (density, sd).
        '''
        m = np.atleast_1d(np.asarray(m, dtype=np.float64))
        self._check(np.unique(m))
        C, a = monomials(theta), self.coefficients(m)
        return self._out(theta, 1e3 * C @ a.T, 1e3 * (np.abs(C) @ np.abs(a).T) * self.epsilon(m))

    # ---- helpers --------------------------------------------------------------------
    def _check(self, m):
        if np.any(np.diff(m) <= 0) or m[0] < self.m_lo - 1e-9 or m[-1] > self.m_hi + 1e-9:
            raise ValueError(f'the masses must increase and lie within {self.m_lo:g}-{self.m_hi:g} GeV')

    @staticmethod
    def _out(theta, *arrays):
        return tuple(a[0] if np.ndim(theta) == 1 else a for a in arrays)


# ------------------------------------------------------------------------------
if __name__ == '__main__':
    ref   = np.loadtxt(os.path.join(HERE, 'reference.txt'))
    model = DiHiggsNN()
    worst = 0.0
    for block in ref.reshape(-1, 80, ref.shape[1]):               # one block of 80 bins per theta
        edges = np.r_[block[:, 5], block[-1, 6]]
        for mine, theirs in zip(model.spectrum(block[0, :5], edges), block[:, 7:].T):
            worst = max(worst, np.abs(mine / theirs - 1).max())
    ok = worst < 1e-7
    print(f'neural network model (Python): {len(ref)} reference bins, largest relative difference {worst:.1e}: {"PASS" if ok else "FAIL"}')
    raise SystemExit(0 if ok else 1)
