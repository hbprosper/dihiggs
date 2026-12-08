# ----------------------------------------------------------------------------
# smooth.py: the smooth 23 x 80 model of the di-Higgs m_hh spectrum.
#
# The design is described in docs/smooth/smooth_plan.pdf, and the matrix
# form used by the code in docs/smooth/matrix_form_plan.pdf. In brief, the
# density is
#
#     d sigma / dm (m; theta) = sum_i C_i(theta) a_i(m),     i = 1, ..., 23,
#
# with the 23 known monomials C_i, and each coefficient function is a sum of
# J cubic B-splines times a threshold factor phi(m):
#
#     a_i(m) = phi(m) sum_j beta_ij B_j(m).
#
# POWHEG gives the INTEGRAL of the density over 15 GeV bins, and so does the
# model. For spectrum s and bin k
#
#     F_sk = sum_ij C_si beta_ij I_kj,     I_kj = int_bin_k phi B_j dm,
#
# i.e. with the tables C [S, 23] (one row per spectrum), B [23, J] (B_ij =
# beta_ij) and I [K, J] (one row per bin), all predictions at once are
#
#     F = C @ B @ I.T                                          [S, K].
#
# The integrals of the coefficient functions over the bins are the table
# A = I @ B.T [K, 23], A_ki = int_bin_k a_i dm, so that F = C @ A.T.
#
# The prediction is linear in the 23*J numbers beta_ij. With a Gaussian
# likelihood and a Gaussian smoothness prior the posterior is therefore
# EXACTLY Gaussian: mean beta_hat, precision matrix H. Nothing is sampled
# and nothing is approximated.
#
# The prior on each function's coefficients is a random walk in j: the
# second differences beta_ij - 2 beta_i,j-1 + beta_i,j-2 are independent
# Gaussians of variance 1/lam_i (a penalty on the curvature). The walk is
# anchored at the high-mass end, m = 1500 GeV, where the cross section has
# fallen by orders of magnitude: there the level and the slope of each
# function are taken to be zero within the same 1/sqrt(lam_i) (see
# SmoothHEFT.__init__). This makes the prior proper with no other term.
#
# The data are given as tables too: T [S, K] the cross sections, their
# variances [S, K], and a table `use` [S, K] of True/False saying which
# cells enter the fit (False cells get weight zero).
#
# Classes
#   SplineBasis   the B-splines times the threshold factor; their values at
#                 any m and their integrals over any bins
#   SmoothHEFT    the model: fit (with the smoothness chosen by the
#                 evidence), predictions with uncertainties for any binning,
#                 the density and the coefficient functions at any m
#
# The parameters are stored in ONE vector beta of length 23*J, ordered
# function by function: beta[i*J + j] = beta_ij. The derivative of F_sk with
# respect to beta is then the Kronecker product np.kron(C[s], I[k]), whose
# element i*J + j is C_si * I_kj.
#
# P. Bhat, N. De Filippis, K.F. Johnson, H.B. Prosper, R. Starnes
# Created: Sat Oct 31 2026
# Updated: Tue Dec 08 2026 HBP: data as spectra x bins tables; simpler code;
#          the walk anchored at 1500 GeV replaces the ridge term
# ----------------------------------------------------------------------------
import numpy as np
from scipy.interpolate import BSpline

__all__ = ['SplineBasis', 'SmoothHEFT', 'heft_monomials']

M_H = 125.0            # Higgs boson mass in GeV; the threshold is 2 M_H


class SplineBasis:
    '''
    J cubic B-splines on [m_lo, m_hi] (GeV), with breakpoints spaced
    uniformly in u = sqrt(m - m_lo), i.e. denser just above threshold, times
    an optional threshold factor phi(m) = sqrt(1 - 4 M_H^2 / m^2), which
    vanishes at m = 2 M_H like the two-body phase space.

    Arguments
    ---------
    n_basis   : J, the number of basis functions (at least 4).
    m_lo      : lower end; also where the spacing in sqrt(m - m_lo) starts.
    m_hi      : upper end.
    threshold : multiply by phi(m) (True) or not (False).
    '''
    def __init__(self, n_basis=40, m_lo=250.0, m_hi=1500.0, threshold=True):
        self.J, self.m_lo, self.m_hi, self.threshold = n_basis, m_lo, m_hi, threshold
        k = 3                                          # cubic
        n_break = n_basis - k + 1                      # breakpoints incl. both ends
        u = np.linspace(0.0, np.sqrt(m_hi - m_lo), n_break)
        self.breaks = m_lo + u**2
        # Knot vector for SciPy's BSpline.
        #
        # A cubic B-spline is a smooth bump made of 4 cubic pieces joined at
        # 5 consecutive knots, with value, slope and curvature continuous at
        # every join.  Four pieces is the fewest that can rise from zero and
        # return to zero that smoothly, so each bump touches only 4 intervals
        # and at any m only 4 of the bumps are non-zero (a sparse, banded fit).
        #
        # To get a full set of bumps right up to the ends we "clamp" the knot
        # vector: repeat each end point k more times.
        #   [m_lo]*k  is list repetition: [250.0]*3 -> [250.0, 250.0, 250.0]
        #   np.r_[...] joins the three pieces into one array.
        # Total knots = k + n_break + k = 44 for the defaults, and SciPy's rule
        #   (number of B-splines) = (number of knots) - k - 1 = 40 = n_basis.
        # With clamping the B-splines sum to 1 everywhere on [m_lo, m_hi], and
        # only the first (last) one is non-zero at m_lo (m_hi).
        #
        # We do NOT use natural splines (zero curvature forced at the ends):
        # the coefficient functions curve strongly near threshold and in the
        # tail, so that constraint would bias them.  Smoothness comes instead
        # from the second-difference penalty on the coefficients (P-splines).
        self.knots = np.r_[[m_lo] * k, self.breaks, [m_hi] * k]
        self.k = k

    def phi(self, m):
        m = np.asarray(m, dtype=np.float64)
        if not self.threshold:
            return np.ones_like(m)
        # np.clip keeps the argument of sqrt non-negative below threshold
        return np.sqrt(np.clip(1.0 - 4.0 * M_H**2 / m**2, 0.0, None))

    def values(self, m):
        '''
        phi(m) B_j(m) for every m and j: an array [len(m), J]; zero outside
        [m_lo, m_hi].
        '''
        m = np.atleast_1d(np.asarray(m, dtype=np.float64))
        out = np.zeros((len(m), self.J))
        inside = (m >= self.m_lo) & (m <= self.m_hi)
        if inside.any():
            # BSpline.design_matrix returns a sparse matrix; .toarray() makes
            # it an ordinary array
            B = BSpline.design_matrix(m[inside], self.knots, self.k).toarray()
            out[inside] = B * self.phi(m[inside])[:, None]
        return out

    def integrals(self, edges, n_gauss=16):
        '''
        The integrals of phi B_j over the bins [edges[k], edges[k+1]]: an
        array [n_bins, J]. Each bin is cut at the spline breakpoints (where
        the B-splines change polynomial) and each piece is integrated with
        n_gauss-point Gauss-Legendre quadrature; pieces below threshold are
        zero. Near the threshold phi has a square-root behaviour, so pieces
        that start at the threshold use the substitution m = m_lo + v^2,
        which removes it.
        '''
        x, w = np.polynomial.legendre.leggauss(n_gauss)   # nodes, weights on [-1, 1]
        edges = np.asarray(edges, dtype=np.float64)
        out = np.zeros((len(edges) - 1, self.J))
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            a, b = max(a, self.m_lo), min(b, self.m_hi)
            if b <= a:
                continue
            cuts = np.r_[a, self.breaks[(self.breaks > a) & (self.breaks < b)], b]
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                if self.threshold and lo <= self.m_lo + 1e-9:
                    # substitution m = m_lo + v^2, dm = 2 v dv
                    vlo, vhi = 0.0, np.sqrt(hi - self.m_lo)
                    v = 0.5 * (vhi - vlo) * x + 0.5 * (vhi + vlo)
                    m = self.m_lo + v**2
                    out[k] += (0.5 * (vhi - vlo) * w * 2 * v) @ self.values(m)
                else:
                    m = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
                    out[k] += (0.5 * (hi - lo) * w) @ self.values(m)
        return out



class SmoothHEFT:
    '''
    The smooth 23 x 80 model: a Bayesian linear model with an exact Gaussian
    posterior.

    Arguments
    ---------
    basis      : a SplineBasis.
    n_coeffs   : number of monomials C_i (23 for HEFT).

    Typical use (tables: one row per spectrum, one column per bin)
    -----------
        model = SmoothHEFT(SplineBasis(40))
        model.fit_poisson(C, I, T, q, use=use)   # C [S, 23], I [K, J], T [S, K], q [S]
        F, V = model.predict(C_new, I_new)       # bin cross sections and variances, [S', K']
    '''
    def __init__(self, basis, n_coeffs=23):
        self.basis, self.n, self.J = basis, n_coeffs, basis.J
        self.P = n_coeffs * basis.J
        J = basis.J

        # The prior penalises lam_i |D beta_i|^2. Its first J-2 rows are the
        # second differences of the coefficients, the discrete analogue of the
        # curvature a_i''. On their own they leave a constant and a linear
        # trend in j free (zero second differences), so the prior would be
        # flat along them (improper: det Q = 0).
        D = np.diff(np.eye(J), n=2, axis=0)            # [J-2, J]

        # Two more rows make D square: the second differences that continue
        # the walk past the end with beta_{J+1} = beta_{J+2} = 0, i.e.
        # beta_J and beta_{J-1} - 2 beta_J. They say that at m = 1500 GeV the
        # level and the slope of each function are zero within the same
        # 1/sqrt(lam_i) that limits the change of slope from one coefficient
        # to the next. That is what the physics expects: above ~1 TeV the
        # gluon luminosity makes the cross section fall by orders of
        # magnitude (the SM d sigma/dm at 1455 GeV is 5e-4 of its peak), so
        # at 1500 GeV the functions are close to zero on their own scale
        # (fitted level and slope: a median 0.1% and 0.2% of the largest
        # coefficient, i.e. 0.06 and 0.09 prior standard deviations). At
        # threshold, by contrast, the coefficients are largest, so the walk
        # must not be anchored there.
        end = np.zeros((2, J))
        end[0, J - 1] = 1.0                            # beta_J
        end[1, J - 2], end[1, J - 1] = 1.0, -2.0       # beta_{J-1} - 2 beta_J
        D = np.vstack([D, end])                        # [J, J], full rank (|det D| = 1)

        self.Q = D.T @ D                               # full rank: the prior is proper
        self.rank_Q = J

        self.lam = None                                # one strength per function

    # ------------------------------------------------------------------------
    # The fit
    # ------------------------------------------------------------------------
    def _data_terms(self):
        '''
        G = Phi^T W Phi and h = Phi^T W t, where Phi has one row per cell
        (s, k): the derivative of F_sk with respect to beta, C_s (x) I_k.
        All of Phi at once would be too big (S*K rows of 23*J numbers), so
        the sum is done one bin at a time.
        '''
        C, I, T, W = self.C, self.I, self.T, self.W
        G = np.zeros((self.P, self.P))
        h = np.zeros(self.P)

        for k in range(len(I)):
            # row s of Phi_k is C_s (x) I_k. np.kron of an [S, 23] array and
            # a length-J vector does exactly this, row by row: [S, 23*J]
            Phi_k = np.kron(C, I[k])

            # the weights of bin k (0 = cell not in the fit)
            w_k = W[:, k]

            G += Phi_k.T @ (w_k[:, None] * Phi_k)
            h += Phi_k.T @ (w_k * T[:, k])

        return G, h

    def _prior(self, lam):
        # block-diagonal prior precision: lam_i Q for function i
        L = np.zeros((self.P, self.P))
        for i in range(self.n):
            b = slice(i * self.J, (i + 1) * self.J)
            L[b, b] = lam[i] * self.Q
        return L

    def _solve(self):
        # posterior precision H = G + Lambda, its Cholesky factor, and the mean
        self.Lambda = self._prior(self.lam)
        self.H = self.G + self.Lambda
        self.L = np.linalg.cholesky(self.H)

        # beta_hat = H^{-1} h, by two triangular solves with L
        y = np.linalg.solve(self.L, self.h)
        self.beta = np.linalg.solve(self.L.T, y)
        self._Hinv = None

    def H_inverse(self):
        # the posterior covariance of beta
        if self._Hinv is None:
            Linv = np.linalg.inv(self.L)
            self._Hinv = Linv.T @ Linv
        return self._Hinv

    def fit(self, C, I, T, var, use=None, lam=None, n_iter=200, rtol=1e-4,
            damping=0.5, verbose=False):
        '''
        Fit the model to tables of data (one row per spectrum, one column per
        bin):

            C   [S, 23]  the monomials C_i(theta_s) of each spectrum
            I   [K, J]   the integrals of the basis over each bin
            T   [S, K]   the cross sections
            var [S, K]   their variances
            use [S, K]   True for the cells in the fit (default: all)

        The smoothness strengths lam (one per function) are fixed if given,
        otherwise chosen by maximising the evidence with MacKay's updates
        (see gamma below).
        '''
        self.C = np.asarray(C, np.float64)
        self.I = np.asarray(I, np.float64)
        self.T = np.asarray(T, np.float64)
        var = np.asarray(var, np.float64)
        use = np.ones(self.T.shape, bool) if use is None else np.asarray(use, bool)

        # the weights: 1/variance in the cells of the fit, zero elsewhere
        self.W = np.zeros(self.T.shape)
        self.W[use] = 1.0 / var[use]

        self.G, self.h = self._data_terms()

        # the scale of each function's block of G, for the starting strengths
        diagG = np.diag(self.G).reshape(self.n, self.J)
        scale = diagG.mean(axis=1)

        if lam is not None:
            self.lam = np.asarray(lam, np.float64)
            self._solve()
            return self

        # start with a weak penalty: 1e-6 of the data curvature
        self.lam = 1e-6 * scale / np.trace(self.Q) * self.J
        self._solve()

        for it in range(n_iter):
            # MacKay's update: lam_i = gamma_i / (beta_i^T Q beta_i)
            gam = self.gamma()
            new = np.empty(self.n)
            for i in range(self.n):
                b = slice(i * self.J, (i + 1) * self.J)
                curv = float(self.beta[b] @ self.Q @ self.beta[b])
                new[i] = max(gam[i], 1e-6) / max(curv, 1e-300)
            change = np.max(np.abs(new / self.lam - 1))

            # move part of the way, in the logarithm (the plain update can
            # overshoot and oscillate)
            self.lam = np.exp(np.log(self.lam) + damping * (np.log(new) - np.log(self.lam)))
            self._solve()

            if verbose and (it % 10 == 0 or change < rtol):
                print(f'  iteration {it}: ln Z = {self.log_evidence():.2f}, '
                      f'largest change of lambda {change:.1e}')
            if change < rtol:
                break

        return self

    def fit_poisson(self, C, I, T, q, use=None, extra_var=None, n_irls=12,
                    verbose=False, **kwargs):
        '''
        Fit to Poisson counts of equal-weight events: T_sk = q_s * n_sk, with
        q [S] the cross section per event of each spectrum (the other tables
        as in fit). Weighting each bin by its OBSERVED count (Neyman's
        chi-squared) biases the fit low where counts are small, since
        downward fluctuations get larger weights. Instead the weights are
        taken from the model itself, var = q * max(F, q), and the fit is
        repeated with the new weights ("iteratively reweighted least
        squares"); at convergence this is the Poisson maximum-likelihood fit
        (plus the prior). The first fit uses q * (T + q). extra_var
        (optional, [S, K]) is added to every variance, e.g. the model-error
        term.
        '''
        C = np.asarray(C, np.float64)
        I = np.asarray(I, np.float64)
        T = np.asarray(T, np.float64)
        use = np.ones(T.shape, bool) if use is None else np.asarray(use, bool)
        ev = 0.0 if extra_var is None else np.asarray(extra_var, np.float64)

        # [S, 1]: the q of spectrum s, used for all its bins
        qq = np.asarray(q, np.float64)[:, None]

        var = qq * (T + qq) + ev
        lam = kwargs.pop('lam', None)

        for it in range(n_irls):
            # the smoothness is chosen by the evidence in the first pass and
            # then held fixed while the weights settle; it is re-chosen at the end
            self.fit(C, I, T, var, use=use, lam=lam, **kwargs)
            lam = self.lam

            # the model's Poisson variance, at least one event; where the
            # model predicts a negative cross section (it cannot be a Poisson
            # mean) the observed count is used instead
            F = self.cross_sections(C, I)
            new = np.where(F > 0, qq * np.maximum(F, qq), qq * (T + qq)) + ev

            # move half-way (geometric mean), which prevents oscillation
            new = np.sqrt(var * new)
            change = np.quantile(np.abs(new / var - 1)[use], 0.99)
            var = new

            if verbose:
                print(f'  IRLS pass {it + 1}: 99% of the variances changed by less than {change:.1e}')
            if change < 1e-3:
                break

        self.fit(C, I, T, var, use=use, **kwargs)
        self.var = var
        return self

    # ------------------------------------------------------------------------
    # Quantities that describe the fit
    # ------------------------------------------------------------------------
    def gamma(self):
        '''
        For each function i, the number of directions of its coefficients
        determined by the data rather than by the prior:
        gamma_i = rank(Q) - lam_i tr(Q H^{-1}_ii), rank(Q) = J. The evidence is
        maximal when lam_i = gamma_i / (beta_i^T Q beta_i) (MacKay 1992).
        '''
        Hinv = self.H_inverse()
        out = np.empty(self.n)
        for i in range(self.n):
            b = slice(i * self.J, (i + 1) * self.J)
            out[i] = self.rank_Q - self.lam[i] * np.trace(self.Q @ Hinv[b, b])
        return out

    def chi2(self):
        '''
        chi2 at beta_hat: sum over the cells of the fit of W (T - F)^2. A
        model read with load() has no data; it returns the stored value.
        '''
        if not hasattr(self, 'W'):
            return self._stored('chi2')
        F = self.cross_sections(self.C, self.I)
        return float(np.sum(self.W * (self.T - F)**2))

    def log_evidence(self):
        '''
        ln p(data | lam), up to a constant: -chi2/2 - beta.Lambda.beta/2 +
        ln det(Lambda)/2 - ln det(H)/2. Exact, since the model is linear. A
        model read with load() returns the stored value.
        '''
        if not hasattr(self, 'W'):
            return self._stored('lnZ')
        ld_L = sum(np.linalg.slogdet(self.Lambda[i*self.J:(i+1)*self.J, i*self.J:(i+1)*self.J])[1]
                   for i in range(self.n))
        ld_H = 2 * np.sum(np.log(np.diag(self.L)))
        return float(-0.5 * self.chi2() - 0.5 * self.beta @ self.Lambda @ self.beta
                     + 0.5 * ld_L - 0.5 * ld_H)

    def _stored(self, key):
        value = getattr(self, 'stored', {}).get(key)
        if value is None:
            raise ValueError(f'{key} is not stored in this model file; refit the model to compute it')
        return value

    # ------------------------------------------------------------------------
    # Predictions. Every prediction is a table [S, K]: one row per HEFT point
    # (rows of C), one column per bin or per mass.
    # ------------------------------------------------------------------------
    def _covariances(self, R):
        '''
        For each row R_k of R [K, J], the [23, 23] posterior covariance of the
        23 numbers sum_j beta_ij R_kj (i = 1, ..., 23):

            M[k, i, l] = sum_jm R_kj R_km Cov(beta_ij, beta_lm).

        With R = I (bin integrals) these numbers are the coefficient
        integrals A_ki; with R = basis values at m they are the a_i(m).
        '''
        R = np.asarray(R, np.float64)

        # H^{-1} as a 4-index array: Hinv[i, j, l, m] = Cov(beta_ij, beta_lm)
        Hinv = self.H_inverse().reshape(self.n, self.J, self.n, self.J)

        M = np.empty((len(R), self.n, self.n))
        for k in range(len(R)):
            # sum over m first (Hinv @ R_k), then over j
            M[k] = np.einsum('j,ijl->il', R[k], Hinv @ R[k])
        return M

    def _table(self, C, R):
        '''
        Mean and posterior variance of F_sk = sum_ij C_si beta_ij R_kj for
        every row C_s of C [S, 23] and every row R_k of R [K, J]: two tables
        [S, K]. The variance of F_sk is C_s^T M_k C_s, with M_k the
        covariance of the 23 numbers sum_j beta_ij R_kj (see _covariances).
        '''
        C = np.atleast_2d(np.asarray(C, np.float64))
        R = np.atleast_2d(np.asarray(R, np.float64))
        B = self.beta.reshape(self.n, self.J)
        F = C @ B @ R.T
        M = self._covariances(R)
        V = np.einsum('si,kil,sl->sk', C, M, C)
        return F, V

    def cross_sections(self, C, I):
        '''The bin cross sections F = C @ B @ I.T only, without variances: [S, K].'''
        return np.asarray(C, np.float64) @ self.beta.reshape(self.n, self.J) @ np.asarray(I, np.float64).T

    def predict(self, C, I):
        '''
        The cross sections in the bins and their posterior variances (fit
        uncertainty), two tables [S, K]: C [S, 23] the monomials of each
        HEFT point, I [K, J] the basis integrals over each bin
        (basis.integrals(edges)).
        '''
        return self._table(C, I)

    def density(self, C, m):
        '''
        d sigma / dm (pb/GeV) and its posterior variance at the masses m for
        each HEFT point (rows of C [S, 23]): two tables [S, len(m)].
        '''
        return self._table(C, self.basis.values(m))

    def coefficients(self, m):
        '''
        The 23 coefficient functions a_i(m) (pb/GeV) and their posterior
        standard deviations: two arrays [len(m), 23].
        '''
        V = self.basis.values(m)                        # [M, J]
        a = V @ self.beta.reshape(self.n, self.J).T
        M = self._covariances(V)                        # [M, 23, 23]
        sd = np.sqrt(np.einsum('mii->mi', M))           # the diagonals
        return a, sd

    def coefficient_integrals(self, I, covariance=False):
        '''
        The integrals A_ki of the 23 a_i over the bins (rows of I [K, J]):
        an array [K, 23]. With covariance=True also their posterior
        covariances, an array [K, 23, 23].
        '''
        I = np.asarray(I, np.float64)
        A = I @ self.beta.reshape(self.n, self.J).T
        if covariance:
            return A, self._covariances(I)
        return A

    def state(self):
        '''What a saved model needs (heft_smooth.ipynb adds eps_poly and eps).'''
        return {'beta': self.beta, 'lam': self.lam, 'H': self.H,
                'breaks': self.basis.breaks, 'threshold': self.basis.threshold,
                'm_lo': self.basis.m_lo, 'm_hi': self.basis.m_hi,
                'chi2': self.chi2(), 'lnZ': self.log_evidence()}

    # ------------------------------------------------------------------------
    # Using a saved model
    # ------------------------------------------------------------------------
    @classmethod
    def load(cls, filename):
        '''
        Rebuild a fitted model from the file written by heft_smooth.ipynb
        (runs/SMOOTH_<tag>/smooth_model.npz). No data are needed.

            model = SmoothHEFT.load('runs/SMOOTH_J40/smooth_model.npz')

        A loaded model predicts; chi2() and log_evidence() return the values
        stored at the fit (if the file has them).
        '''
        d = np.load(filename)
        basis = SplineBasis(n_basis=len(d['breaks']) + 2, m_lo=float(d['m_lo']),
                            m_hi=float(d['m_hi']), threshold=bool(d['threshold']))
        if not np.allclose(basis.breaks, d['breaks']):
            raise ValueError('SmoothHEFT.load: the stored breakpoints do not match')

        model = cls(basis)
        model.beta, model.lam, model.H = d['beta'], d['lam'], d['H']
        model.L = np.linalg.cholesky(model.H)
        model._Hinv = None

        # the model-error term: ln epsilon is a quadratic in u = (m - 855 GeV)/600 GeV
        model.eps_poly = d['eps_poly'] if 'eps_poly' in d else None

        # chi2 and ln Z at the fit (files written before Dec 8 2026 lack them)
        model.stored = {key: float(d[key]) for key in ('chi2', 'lnZ') if key in d}
        return model

    def epsilon(self, m):
        '''The model-error coefficient epsilon(m) (a fraction), at the masses m.'''
        if getattr(self, 'eps_poly', None) is None:
            raise ValueError('this model has no model-error term stored')
        return np.exp(np.polyval(self.eps_poly, (np.asarray(m, np.float64) - 855.0) / 600.0))

    def spectrum(self, theta, edges=255.0 + 15.0 * np.arange(81), model_error=True,
                 discrepancy=None):
        '''
        The cross section (pb) in the bins [edges[k], edges[k+1]] for each HEFT
        point theta = (klambda, ct, ctt, cggh, cgghh), with its uncertainty.

        Arguments
        ---------
        theta       : array [5] or [N, 5].
        edges       : bin edges in GeV, within 250-1455 GeV (default: the 80
                      bins of 15 GeV from 255 to 1455 GeV).
        model_error : include the model-error term in the uncertainty.
        discrepancy : the old name of model_error, still accepted.

        Returns (sigma, sd), each of shape [N, n_bins]: the posterior mean and
        the standard deviation of the model (fit uncertainty, and if asked the
        model-error term). The Poisson noise of a POWHEG sample is NOT
        included.

        The model-error term of a bin is epsilon(m) * sum_i |C_i A_ki|, with
        epsilon taken at the bin centre: meant for bins of about 15 GeV. For a
        wide bin, sum the 15 GeV bins instead.
        '''
        if discrepancy is not None:
            model_error = discrepancy

        theta = np.atleast_2d(np.asarray(theta, np.float64))
        edges = np.asarray(edges, np.float64)
        C = heft_monomials(theta)                               # [N, 23]
        I = self.basis.integrals(edges)                         # [K, J]
        F, V = self.predict(C, I)

        if model_error:
            # sum_i |C_i A_ki| = (|C| @ |A|^T)_sk
            A = self.coefficient_integrals(I)                   # [K, 23]
            S = np.abs(C) @ np.abs(A).T
            eps = self.epsilon(0.5 * (edges[:-1] + edges[1:]))  # at the bin centres
            V = V + (eps[None] * S)**2

        return F, np.sqrt(V)

    def dsigma_dm(self, theta, m):
        '''
        The density d sigma / dm (pb/GeV) at the masses m for each HEFT point:
        arrays [N, len(m)] of the posterior mean and its standard deviation
        (fit uncertainty only).
        '''
        C = heft_monomials(theta)
        F, V = self.density(C, m)
        return F, np.sqrt(V)


def heft_monomials(theta):
    '''
    The 23 monomials C_i(theta) of HEFTNet, in the same order, for
    theta = (klambda, ct, ctt, cggh, cgghh): an array [N, 23].
    (Kept identical to heftnet.HEFTNet.forward; code/smooth_toy.py and
    heft_smooth.ipynb use HEFTNet itself.)
    '''
    t = np.atleast_2d(np.asarray(theta, np.float64))
    kl, ct, ctt, cggh, cgghh = t.T
    return np.column_stack((
        ct**4, ctt**2, ct**2*kl**2, cggh**2*kl**2, cgghh**2,
        ctt*ct**2, kl*ct**3, ct*kl*ctt, cggh*kl*ctt, ctt*cgghh,
        cggh*kl*ct**2, cgghh*ct**2, kl**2*cggh*ct, cgghh*ct*kl, cggh*cgghh*kl,
        ct**3*cggh, ct*ctt*cggh, ct*cggh**2*kl, ct*cggh*cgghh, ct**2*cggh**2,
        ctt*cggh**2, cggh**3*kl, cggh**2*cgghh))
