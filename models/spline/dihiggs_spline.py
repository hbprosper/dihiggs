# ------------------------------------------------------------------------------
# dihiggs_spline.py: the B-spline model of the gluon-fusion di-Higgs spectrum at
# NLO in QCD, sqrt(s) = 13 TeV, in the Higgs effective field theory (HEFT).
#
# Stand-alone: needs only NumPy and the two data files next to this file,
#     spline_model.txt              the model
#     spline_fit_covariance.bin     for the fit uncertainty
#
#     from dihiggs_spline import DiHiggsSpline
#     model = DiHiggsSpline()
#     sigma, sd = model.spectrum([1, 1, 0, 0, 0])      # the SM; fb in each 15 GeV bin
#
# The model:
#     d sigma/dm (m; theta) = sum_i C_i(theta) a_i(m),   i = 1 ... 23
#     a_i(m) = phi(m) sum_j beta_ij B_j(m),              j = 1 ... 38
# with C_i known monomials of theta = (kappa_lambda, c_t, c_tt, c_ggh, c_gghh), B_j
# cubic B-splines on 255-1455 GeV and phi(m) = sqrt(1 - 4 m_h^2/m^2).
#
# Test:  python dihiggs_spline.py      (compares with reference.txt)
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


class DiHiggsSpline:
    '''
    The B-spline model. theta is always (kappa_lambda, c_t, c_tt, c_ggh, c_gghh):
    one point [5] or several [N, 5]. Masses are in GeV, cross sections in fb.
    '''
    BIN = 15.0        # GeV: the bin width of the POWHEG spectra

    def __init__(self, folder=HERE):
        d = read_model(os.path.join(folder, 'spline_model.txt'))
        self.m_lo, self.m_hi = d['range']
        self.m_h    = d['m_h'][0]
        self.breaks = d['breaks']                      # the 36 breakpoints of the splines
        self.eps    = d['eps_poly']                    # ln epsilon = polynomial in u = (m - 855)/600
        self.J      = len(self.breaks) + 2             # the number of B-splines
        self.beta   = d['beta'].reshape(-1, self.J)    # [23, J], pb/GeV
        self.knots  = np.r_[[self.m_lo] * 3, self.breaks, [self.m_hi] * 3]
        self.edges  = self.m_lo + self.BIN * np.arange(81)

        # The covariance of beta is U^T U, with U lower triangular, stored row by
        # row as 8-byte little-endian numbers. A fit variance is then |U x|^2.
        P = self.beta.size
        u = np.fromfile(os.path.join(folder, 'spline_fit_covariance.bin'), dtype='<f8')
        if len(u) != P * (P + 1) // 2:
            raise IOError('spline_fit_covariance.bin does not match spline_model.txt')
        self.U = np.zeros((P, P))
        self.U[np.tril_indices(P)] = u

    # ---- the functions ----------------------------------------------------------
    def basis(self, m):
        '''phi(m) B_j(m) at the masses m: [len(m), J]; zero outside 255-1455 GeV.'''
        m = np.atleast_1d(np.asarray(m, dtype=np.float64))
        t = self.knots
        # degree 0: 1 in the interval that contains m (the last interval includes m_hi)
        k = np.clip(np.searchsorted(self.breaks, m, side='right') - 1, 0, len(self.breaks) - 2) + 3
        B = np.zeros((len(m), len(t) - 1))
        B[np.arange(len(m)), k] = 1.0
        # the Cox-de Boor recursion, up to degree 3; terms with 0/0 are zero
        for p in range(1, 4):
            new = np.zeros((len(m), len(t) - 1 - p))
            for j in range(len(t) - 1 - p):
                if t[j + p] > t[j]:
                    new[:, j] += (m - t[j]) / (t[j + p] - t[j]) * B[:, j]
                if t[j + p + 1] > t[j + 1]:
                    new[:, j] += (t[j + p + 1] - m) / (t[j + p + 1] - t[j + 1]) * B[:, j + 1]
            B = new
        phi    = np.sqrt(np.clip(1.0 - 4.0 * self.m_h**2 / m**2, 0.0, None))
        inside = (m >= self.m_lo) & (m <= self.m_hi)
        return B * (phi * inside)[:, None]

    def integrals(self, edges, n_gauss=16):
        '''
        The integrals of phi B_j over the bins: [n_bins, J] (GeV). Each bin is cut at
        the breakpoints, where the splines change polynomial, and each piece is
        integrated by Gauss-Legendre quadrature.
        '''
        x, w = np.polynomial.legendre.leggauss(n_gauss)
        out = np.zeros((len(edges) - 1, self.J))
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            cuts = np.r_[a, self.breaks[(self.breaks > a) & (self.breaks < b)], b]
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                h = 0.5 * (hi - lo)
                out[k] += (h * w) @ self.basis(h * x + 0.5 * (hi + lo))
        return out

    def epsilon(self, m):
        '''The relative systematic uncertainty in the integrals of the a_i, at the masses m.'''
        return np.exp(np.polyval(self.eps, (np.asarray(m, dtype=np.float64) - 855.0) / 600.0))

    # ---- the predictions ----------------------------------------------------------
    def uncertainties(self, theta, edges=None):
        '''
        The cross section (fb) in each bin and its two uncertainties, separately:
        (sigma, fit, syst), three arrays [N, n_bins] (or [n_bins] for one theta).

        fit  : the uncertainty of the fit (exact for any bins).
        syst : the systematic uncertainty, epsilon(m) sum_i |C_i A_ki|, with A_ki the
               integral of a_i over bin k and epsilon at the bin centre. It is defined
               for 15 GeV bins; a wider bin is cut into bins of at most 15 GeV, whose
               systematic uncertainties are added linearly (the conservative choice).
        '''
        edges = self.edges if edges is None else np.asarray(edges, dtype=np.float64)
        self._check(edges)
        C = monomials(theta)

        # the pieces of at most 15 GeV, and the bin to which each belongs
        lo, hi, bin_ = [], [], []
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            cut = np.linspace(a, b, int(np.ceil((b - a) / self.BIN - 1e-9)) + 1)
            lo.extend(cut[:-1]); hi.extend(cut[1:]); bin_.extend([k] * (len(cut) - 1))
        cuts  = np.r_[lo, hi[-1]]
        piece = self.integrals(cuts)                              # [n_pieces, J]
        syst  = self.epsilon(0.5 * (cuts[1:] + cuts[:-1])) * (np.abs(C) @ np.abs(self.beta @ piece.T))

        # add the pieces of each bin
        add = np.zeros((len(cuts) - 1, len(edges) - 1))
        add[np.arange(len(bin_)), bin_] = 1.0
        I = add.T @ piece                                         # [n_bins, J]

        sigma, fit = C @ self.beta @ I.T, self._fit_sd(C, I)
        return self._out(theta, 1e3 * sigma, 1e3 * fit, 1e3 * (syst @ add))

    def spectrum(self, theta, edges=None):
        '''
        The cross section (fb) in each bin and its uncertainty (fb), the fit and
        systematic uncertainties added in quadrature: (sigma, sd). edges: increasing
        bin edges within 255-1455 GeV; None for the 80 bins of 15 GeV.
        '''
        sigma, fit, syst = self.uncertainties(theta, edges)
        return sigma, np.hypot(fit, syst)

    def density(self, theta, m):
        '''
        d sigma/dm (fb/GeV) at the masses m and its uncertainty: (density, sd). Just
        above threshold the density on scales finer than 15 GeV is less certain than
        sd suggests.
        '''
        m = np.atleast_1d(np.asarray(m, dtype=np.float64))
        self._check(np.unique(m))
        C, R = monomials(theta), self.basis(m)
        syst = self.epsilon(m) * (np.abs(C) @ np.abs(self.beta @ R.T))
        return self._out(theta, 1e3 * C @ self.beta @ R.T, 1e3 * np.hypot(self._fit_sd(C, R), syst))

    # ---- helpers --------------------------------------------------------------------
    def _fit_sd(self, C, R):
        # the prediction sum_ij C_i beta_ij R_kj is x . beta, with x = C (outer) R_k
        out = np.empty((len(C), len(R)))
        for s in range(len(C)):
            X = np.einsum('i,kj->ijk', C[s], R).reshape(-1, len(R))
            out[s] = np.sqrt(((self.U @ X)**2).sum(0))
        return out

    def _check(self, m):
        if np.any(np.diff(m) <= 0) or m[0] < self.m_lo - 1e-9 or m[-1] > self.m_hi + 1e-9:
            raise ValueError(f'the masses must increase and lie within {self.m_lo:g}-{self.m_hi:g} GeV')

    @staticmethod
    def _out(theta, *arrays):
        return tuple(a[0] if np.ndim(theta) == 1 else a for a in arrays)


# ------------------------------------------------------------------------------
if __name__ == '__main__':
    ref   = np.loadtxt(os.path.join(HERE, 'reference.txt'))
    model = DiHiggsSpline()
    worst = 0.0
    for block in ref.reshape(-1, 80, ref.shape[1]):               # one block of 80 bins per theta
        edges = np.r_[block[:, 5], block[-1, 6]]
        for mine, theirs in zip(model.uncertainties(block[0, :5], edges), block[:, 7:].T):
            worst = max(worst, np.abs(mine / theirs - 1).max())
    ok = worst < 1e-7
    print(f'B-spline model (Python): {len(ref)} reference bins, largest relative difference {worst:.1e}: {"PASS" if ok else "FAIL"}')
    raise SystemExit(0 if ok else 1)
