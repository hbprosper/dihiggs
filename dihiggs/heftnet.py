# ----------------------------------------------------------
# heftnet.py: physics-structured networks for the HEFT di-Higgs cross section
#
#   d sigma / d m (m; theta) = sum_i C_i(theta) a_i(m),   i = 1, ..., 23,
#
# where the 23 monomials C_i(theta) of theta = (klambda, ct, ctt, cggh, cgghh)
# are known exactly and the 23 functions a_i(m) are given by a network.
#
#   HEFTNet      the original model: forward(x) is the cross section in the
#                15 GeV bin whose centre is x (docs/dihiggs_model.pdf, sec. 9).
#   HEFTDensity  the network as a density: a_i(m) in pb/GeV, and forward(x)
#                is the INTEGRAL of the density over the bin of x, computed by
#                Gauss-Legendre quadrature (docs/density/density_plan.pdf).
#
# Both take the same input rows x = (mhh, klambda, CT, CTT, CGGH, CGGHH), with
# mhh = (m - 255 GeV)/1500 GeV at the bin centre, and return pb per bin, so the
# training notebooks, drwho's tools and finetune.py work with either.
#
# Notation (as in the paper and in dihiggs/smooth.py): a_i(m) are the
# coefficient FUNCTIONS (values at a mass m); A_ki is the integral of a_i over
# bin k, so that the cross section of a HEFT point in bin k is
# f_k = sum_i C_i A_ki, and for many points at once F = C @ A.T.
#
# Updated: Tue Dec 08 2026 HBP: layers built from a list (no exec); a = values,
#          A = bin integrals throughout; spectrum and coefficient_integrals
#          take any bin edges, as in smooth.py
# Updated: Thu Dec 17 2026 HBP: HEFTDensity.quadratic_penalty, the smooth
#          model's prior sum_i lam_i beta_i^T Q beta_i applied to the network's
#          functions (docs/density/curvature_Q_plan.pdf)
# Updated: Fri Dec 18 2026 HBP: input_map='sqrt255', z = 2 sqrt((m - 255)/1200) - 1
#          on the fitted range (docs/density/single_stage_plan.pdf)
#          The featured network now uses 'sqrt255' (two-stage training)
# ----------------------------------------------------------
import torch
import torch.nn as nn
import numpy as np
from drwho import nn as mlp
from dihiggs.quadrature import bin_nodes
# ----------------------------------------------------------
NAME     = 'heftnet'
FEATURES = ['mhh', 'klambda', 'CT', 'CTT', 'CGGH', 'CGGHH']
TARGET   = 'sigma'

WIDTH    = 25
HIDDEN   =  5
ACTIVATION = 'nn.ReLU'           # HEFTNet (kept, so that saved models load)
DENSITY_ACTIVATION = 'nn.SiLU'   # HEFTDensity: a smooth activation, so d sigma/dm is smooth

M_LO    = 255.0                  # GeV: lower edge of the first bin
M_SCALE = 1500.0                 # GeV: mhh = (m - M_LO) / M_SCALE
M_H     = 125.0                  # GeV: Higgs boson mass, for the threshold factor
EDGES   = M_LO + 15.0 * np.arange(81)   # the 80 bins of 15 GeV, 255-1455 GeV
# ----------------------------------------------------------
class Sin(nn.Module):
    def __init__(self):
        # initial base class (nn.Module)
        super().__init__()

    def forward(self, x):
        return torch.sin(x)


def activation_class(name):
    '''
    The activation layer named by a string, as stored in the run configs:
    'nn.ReLU', 'nn.SiLU', 'nn.Tanh' (classes of torch.nn) or 'Sin' (above).
    getattr(nn, 'SiLU') is the same as writing nn.SiLU.
    '''
    if name == 'Sin':
        return Sin
    if name.startswith('nn.'):
        return getattr(nn, name[len('nn.'):])
    raise ValueError(f'unknown activation {name!r}')


def monomials(theta):
    '''
    The 23 monomials C_i(theta), in the order of Eq. (4.1) of arXiv:2304.01968
    (and of smooth.heft_monomials), for theta [N, 5] = (klambda, ct, ctt,
    cggh, cgghh): a tensor [N, 23].
    '''
    # NOTE: TorchScript cannot unpack a Tensor directly into a tuple of
    # variables ("Tensor cannot be used as a tuple"), so index explicitly.
    tt = theta.transpose(1, 0)
    klambda= tt[0]
    ct     = tt[1]
    ctt    = tt[2]
    cggh   = tt[3]
    cgghh  = tt[4]
    return torch.column_stack((
         ct**4,
         ctt**2,
         ct**2*klambda**2,
         cggh**2*klambda**2,
         cgghh**2,
         ctt*ct**2,
         klambda*ct**3,
         ct*klambda*ctt,
         cggh*klambda*ctt,
         ctt*cgghh,
         cggh*klambda*ct**2,
         cgghh*ct**2,
         klambda**2*cggh*ct,
         cgghh*ct*klambda,
         cggh*cgghh*klambda,
         ct**3*cggh,
         ct*ctt*cggh,
         ct*cggh**2*klambda,
         ct*cggh*cgghh,
         ct**2*cggh**2,
         ctt*cggh**2,
         cggh**3*klambda,
         cggh**2*cgghh))


class HEFTNet(mlp.Model):

    def __init__(self, width=WIDTH, hidden=HIDDEN, activation=ACTIVATION,
                 n_coeffs=23, monomial_fn=monomials):
        # n_coeffs and monomial_fn exist only for tests with other functional
        # forms (code/density_toy.py); for HEFT keep the defaults.

        # initial base class (nn.Module)
        super().__init__()
        self.n_coeffs = n_coeffs
        self.monomial_fn = monomial_fn

        # model the 23 functions a_i(m_hh) with a simple deep neural network:
        # P has an input layer, `hidden` hidden layers and an output layer of
        # n_coeffs values in (-1, 1) (tanh); Q is a single linear layer.
        Act = activation_class(activation)

        layers = [nn.Linear(1, width), Act()]
        for _ in range(hidden):
            layers += [nn.Linear(width, width), Act()]
        layers += [nn.Linear(width, n_coeffs), nn.Tanh()]

        # nn.Sequential(*layers) applies the layers in order; the * passes the
        # list's elements as separate arguments. The layers are numbered 0, 1,
        # 2, ... in this order, which fixes the parameter names in saved files
        # (P.0.weight, P.0.bias, P.2.weight, ...).
        self.P = nn.Sequential(*layers)

        self.Q = nn.Linear(1, n_coeffs)

    def forward(self, x):
        # x.shape: [N, 6], where N is the batch size
        mhh = x[:, 0]

        # vector of the 23 monomials C_i(theta), [N, 23]
        C = self.monomial_fn(x[:, 1:])

        # the 23 coefficient functions a_i at each row's mhh, [N, 23]. HEFTNet
        # reads them as the cross section per 15 GeV bin at the bin centre (a
        # VALUE, not an integral: see HEFTDensity for the integral)
        a = self.coeffs(mhh)

        # cross section per 15 GeV bin, sum_i C_i a_i, for each row
        cross_section = (C * a).sum(dim=1)

        return cross_section

    def coeffs(self, x):
        # the network's functions P_i(x) exp(Q_i(x)) at the inputs x: [N, n_coeffs].
        # The layers take one input per row, so reshape x from (N, ) to (N, 1)
        x = x.view(-1, 1)
        P = self.P(x)
        Q = self.Q(x)
        return P * torch.exp(Q)


# ----------------------------------------------------------
# The smooth model's prior, for the network's functions
# (docs/density/curvature_Q_plan.pdf)
# ----------------------------------------------------------
def smooth_prior_matrices(n_basis=38, m_lo=255.0, m_hi=1455.0):
    '''
    What HEFTDensity.quadratic_penalty needs to apply the smooth model's
    prior (dihiggs/smooth.py) to a function g(m) given by the network:

        m_star [J]     the Greville abscissae of the smooth model's J cubic
                       B-splines: B_j's three interior knots, averaged. A
                       B-spline coefficient is close to the function's value
                       there (equal for linear functions).
        Dt     [J, J]  D X^{-1}, where X[j, l] = B_l(m_star[j]) and D is the
                       smooth model's anchored second-difference matrix. For
                       g_hat = g(m_star), beta_hat = X^{-1} g_hat are the
                       coefficients of the spline that passes through the J
                       values (X is invertible: Schoenberg-Whitney), so
                       |Dt g_hat|^2 = beta_hat^T Q beta_hat, Q = D^T D: exactly
                       the smooth model's penalty when g is a spline of its
                       basis.

    The basis is built as in smooth.SplineBasis (breakpoints uniform in
    sqrt(m - m_lo), clamped knot vector), with NumPy only, so that this
    module does not need SciPy. Returns numpy arrays (m_star, Dt).
    '''
    k = 3                                              # cubic
    J = n_basis
    n_break = J - k + 1                                # breakpoints, both ends included

    # breakpoints and the clamped knot vector, as in smooth.SplineBasis
    u = np.linspace(0.0, np.sqrt(m_hi - m_lo), n_break)
    breaks = m_lo + u**2
    breaks[0], breaks[-1] = m_lo, m_hi                 # exact ends (rounding)
    t = np.r_[[m_lo] * k, breaks, [m_hi] * k]          # J + k + 1 knots

    # Greville abscissae: for B_j (knots t[j], ..., t[j+4], zero-based j)
    # the mean of its three interior knots t[j+1], t[j+2], t[j+3]
    m_star = np.array([t[j + 1:j + 4].mean() for j in range(J)])

    # X[j, l] = B_l(m_star[j]) by the Cox-de Boor recursion. Degree 0: the
    # indicator of [t_l, t_{l+1}); the last non-empty interval is closed at
    # m_hi, so that the B-splines sum to 1 at the upper end as well.
    x = m_star
    B = np.zeros((len(x), len(t) - 1))
    for l in range(len(t) - 1):
        if t[l] < t[l + 1]:
            B[:, l] = (x >= t[l]) & (x < t[l + 1])
    last = np.nonzero(t[:-1] < t[1:])[0][-1]           # the last non-empty interval
    B[x == m_hi, last] = 1.0

    for p in range(1, k + 1):
        # B_{l,p} = (x - t_l)/(t_{l+p} - t_l) B_{l,p-1}
        #         + (t_{l+p+1} - x)/(t_{l+p+1} - t_{l+1}) B_{l+1,p-1}, with 0/0 = 0
        new = np.zeros((len(x), len(t) - 1 - p))
        for l in range(len(t) - 1 - p):
            d1 = t[l + p] - t[l]
            d2 = t[l + p + 1] - t[l + 1]
            if d1 > 0:
                new[:, l] += (x - t[l]) / d1 * B[:, l]
            if d2 > 0:
                new[:, l] += (t[l + p + 1] - x) / d2 * B[:, l + 1]
        B = new
    X = B                                              # [J, J]

    # the smooth model's anchored second-difference matrix (smooth.py):
    # J - 2 second differences, then beta_J and beta_{J-1} - 2 beta_J
    D = np.diff(np.eye(J), n=2, axis=0)
    end = np.zeros((2, J))
    end[0, J - 1] = 1.0
    end[1, J - 2], end[1, J - 1] = 1.0, -2.0
    D = np.vstack([D, end])                            # [J, J], |det D| = 1

    # D X^{-1}, by solving X^T Dt^T = D^T (better than forming the inverse)
    Dt = np.linalg.solve(X.T, D.T).T
    return m_star, Dt


class HEFTDensity(HEFTNet):
    '''
    HEFTNet as a density.

    The network gives the 23 coefficient functions as densities (pb/GeV),
        a_i(m) = phi(m) * P_i(z) * exp(Q_i(z)),   z = 2 sqrt((m - 250)/1205) - 1,
    with phi(m) = sqrt(1 - 4 m_h^2/m^2) the two-body threshold factor (if
    threshold=True). forward(x) returns, for each input row, the integral of
    d sigma/dm = sum_i C_i(theta) a_i(m) over the bin whose centre is x:
        f_k(theta) = sum_i C_i(theta) A_ki,   A_ki = integral of a_i over bin k,
    and A_ki is computed by n_nodes-point Gauss-Legendre quadrature in each bin.

    Because the a_i depend on m only, the network is evaluated at the fixed
    n_bins * n_nodes nodes once per call, however many rows there are; each
    row then only picks row k of the table A [n_bins, 23].

    Arguments
    ---------
    width, hidden, activation : as for HEFTNet; the default activation is
                    SiLU, so that the density is smooth (no kinks).
    n_nodes       : Gauss-Legendre nodes per bin (8 is accurate to < 3e-5).
    threshold     : multiply the a_i by the threshold factor phi(m).
    input_map     : 'sqrt' (from 250 GeV; the class default, kept so that
                    older runs load as they were trained), 'sqrt255' (from
                    255 GeV; the default of heft_train and heft_finetune since
                    Dec 18 2026) or 'linear': the network's input variable;
                    see network_input.
    edges         : bin edges in GeV (default: the 80 bins of 15 GeV).
    n_coeffs, monomial_fn : for tests with other functional forms only.
    '''
    def __init__(self, width=WIDTH, hidden=HIDDEN, activation=DENSITY_ACTIVATION,
                 n_nodes=8, threshold=True, input_map='sqrt', edges=EDGES,
                 n_coeffs=23, monomial_fn=monomials):
        super().__init__(width=width, hidden=hidden, activation=activation,
                         n_coeffs=n_coeffs, monomial_fn=monomial_fn)
        edges = np.asarray(edges, dtype=np.float64)
        m, w = bin_nodes(edges, n_nodes)
        # register_buffer: tensors that move with model.to(device) and are
        # saved with the parameters, but are not trained
        self.register_buffer('m_nodes', m.float())
        self.register_buffer('w_nodes', w.float())
        self.register_buffer('edges', torch.tensor(edges, dtype=torch.float32))
        self.n_bins    = len(edges) - 1
        self.n_nodes   = n_nodes
        self.threshold = threshold
        assert input_map in ('sqrt', 'sqrt255', 'linear'), input_map
        self.input_map = input_map

    # ---- the density --------------------------------------------------------
    def phi(self, m):
        '''Threshold factor sqrt(1 - 4 m_h^2/m^2) (0 below threshold).'''
        return torch.sqrt(torch.clamp(1 - 4 * M_H**2 / m**2, min=0.0))

    def network_input(self, m):
        '''
        The network's input variable for the masses m (GeV).
        'sqrt'   : z = 2 sqrt((m - 250)/(1455 - 250)) - 1, from -0.87 at 255 GeV to
                   1 at 1455 GeV. Like the spline knots, it stretches the threshold
                   region, where the functions change fastest: 255-435 GeV is a
                   third of the range of z, against 12% of the range of x below.
        'sqrt255': z = 2 sqrt((m - 255)/(1455 - 255)) - 1, from exactly -1 at
                   255 GeV to 1 at 1455 GeV: the same square-root stretch, on the
                   fitted range (as the smooth model's knots). Note that a part
                   of the network's function linear in z is proportional to
                   sqrt(m - 255) in m, with an infinite slope at 255 GeV
                   (docs/density/single_stage_plan.pdf).
        'linear' : x = (m - 255)/1500, the input of HEFTNet.
        '''
        if self.input_map == 'sqrt':
            return 2 * torch.sqrt(torch.clamp(m - 2 * M_H, min=0.0) / (EDGES[-1] - 2 * M_H)) - 1
        if self.input_map == 'sqrt255':
            return 2 * torch.sqrt(torch.clamp(m - M_LO, min=0.0) / (EDGES[-1] - M_LO)) - 1
        return (m - M_LO) / M_SCALE

    def density_coeffs(self, m):
        '''The 23 functions a_i(m) in pb/GeV at the masses m (GeV): [len(m), 23].'''
        a = self.coeffs(self.network_input(m))           # P * exp(Q)
        if self.threshold:
            a = a * self.phi(m)[:, None]                 # [M, 1] broadcasts over the 23 columns
        return a

    def bin_integrals(self, edges=None):
        '''
        The table A [n_bins, 23] of the integrals of the a_i over the bins
        (pb), A_ki = sum over the nodes m_g of bin k of w_g a_i(m_g). A tensor,
        differentiable (used in training).

        edges : None (default) for the model's own bins, whose nodes are
                stored; or any bin edges in GeV, whose nodes are computed here
                with the same n_nodes-point rule.
        '''
        if edges is None:
            m, w = self.m_nodes, self.w_nodes
        else:
            m, w = bin_nodes(np.asarray(edges, dtype=np.float64), self.n_nodes)
            m, w = m.to(self.m_nodes), w.to(self.w_nodes)    # same dtype and device as the model's

        a = self.density_coeffs(m) * w[:, None]              # [n_bins * n_nodes, 23]

        # rows are ordered bin by bin, n_nodes per bin: sum over the nodes of each bin
        return a.view(-1, self.n_nodes, self.n_coeffs).sum(dim=1)

    # ---- the smoothness (curvature) penalty ---------------------------------
    # The same second differences as the spline model's prior: smooth.py
    # penalises ||D beta_i||^2, the curvature of each function's spline
    # COEFFICIENTS, with D = np.diff(np.eye(J), n=2, axis=0); here the same D
    # acts on the network's function VALUES on a uniform grid,
    # torch.diff(g, n=2, dim=0) = D g. Both act in the variable sqrt(m - 250).
    def curvature_penalty(self, n_points=1201):
        '''
        The mean over the functions of the relative curvature of the network's
        own part of each coefficient function, g_i = P_i e^{Q_i} (that is,
        a_i without the threshold factor, which is physics):

            R = (1/n) sum_i  sum_j (d^2 g_i/dz^2 at z_j)^2 / sum_j g_i(z_j)^2,

        on n_points equally spaced values z_j (spacing h) of the network's input
        variable from 255 GeV to 1455 GeV, the second derivative by second
        differences, d^2 g/dz^2 at z_j = (g_{j+1} - 2 g_j + g_{j-1}) / h^2.
        The points z_j are uniform in the network's own input, from its value
        at 255 GeV to 1 (at 1455 GeV). With input_map='sqrt255' (the featured
        network since Dec 18 2026) that is z = 2 sqrt((m - 255)/1200) - 1 on
        [-1, 1], the variable in which the smooth model's knots are uniform,
        so both models measure smoothness in the same variable. The denominator is held fixed (detach), so the
        penalty discourages curvature without shrinking the functions.
        Multiply by a strength lambda and add it to the loss (finetune.py,
        argument curvature). See docs/density/density_plan.pdf, section 6.
        '''
        p = next(self.parameters())
        lo = float(self.network_input(torch.tensor([M_LO], dtype=torch.float64)))
        hi = float(self.network_input(torch.tensor([EDGES[-1]], dtype=torch.float64)))
        z = torch.linspace(lo, hi, n_points, dtype=p.dtype, device=p.device)
        h = (hi - lo) / (n_points - 1)
        g = self.coeffs(z)                                    # [n_points, n_coeffs]
        d2 = torch.diff(g, n=2, dim=0) / h**2                 # g[j+2] - 2 g[j+1] + g[j], over h^2
        return ((d2**2).sum(0) / (g.detach()**2).sum(0)).mean()

    def smoothness_terms(self):
        '''
        For each of the 23 functions, the smooth model's prior penalty of the
        network's part g_i = P_i e^{Q_i} (a_i without the threshold factor,
        as the spline part of the smooth model is sum_j beta_ij B_j):

            Pi_i = beta_hat_i^T Q beta_hat_i = |Dt g_i(m_star)|^2,

        where beta_hat_i are the coefficients of the smooth model's spline
        through the values of g_i at its 38 Greville abscissae m_star (see
        smooth_prior_matrices). A tensor [23], differentiable. The quadratic
        form is evaluated in double precision: the second differences of a
        smooth function are small differences of large numbers.
        '''
        p = next(self.parameters())

        # m_star and Dt are computed once and kept (not saved with the
        # parameters, so saved models load as before)
        if getattr(self, '_prior_cache', None) is None or self._prior_cache[0].device != p.device:
            m_star, Dt = smooth_prior_matrices()
            self._prior_cache = (torch.tensor(m_star, dtype=torch.float64, device=p.device),
                                 torch.tensor(Dt, dtype=torch.float64, device=p.device))
        m_star, Dt = self._prior_cache

        g = self.coeffs(self.network_input(m_star.to(p.dtype)))     # [38, 23]
        r = Dt @ g.double()                                          # [38, 23]: D beta_hat
        return (r**2).sum(dim=0)                                     # [23]

    def quadratic_penalty(self, lam):
        '''
        The smooth model's prior for the network's functions:

            (1/2) sum_i lam_i Pi_i,     Pi_i = smoothness_terms()[i],

        with lam a number (the same strength for every function) or 23
        numbers. finetune.py divides it by the number of training rows,
        because its data loss is a mean over the rows, so that lam is on the
        scale of the smooth model's strengths (about 1e8 to 1e15).
        '''
        terms = self.smoothness_terms()
        lam = torch.as_tensor(lam, dtype=terms.dtype, device=terms.device)
        return 0.5 * (lam * terms).sum().to(next(self.parameters()).dtype)

    # ---- the prediction for training rows -----------------------------------
    def forward(self, x):
        # x.shape: [N, 6]; x[:, 0] = (m - 255 GeV)/1500 GeV at the centre of a
        # bin. The bin index k is found from the bin edges: bucketize returns,
        # for each m, the number of interior edges at or below it, which is the
        # index of the bin that contains m (points outside the range go to the
        # first or last bin). This works for any binning, e.g. 30 GeV bins.
        # (For the 15 GeV bins it gives the same index as the notebooks'
        # np.rint(100 * mhh - 0.5), which assumes those bins.)
        m = M_LO + M_SCALE * x[:, 0]
        k = torch.bucketize(m, self.edges[1:-1].to(m.dtype), right=True)
        A = self.bin_integrals()                          # [n_bins, 23]
        C = self.monomial_fn(x[:, 1:])                    # [N, 23]
        return (C * A[k]).sum(dim=1)                      # A[k]: row k of A for each input row

    # ---- using the model ----------------------------------------------------
    def _tensor(self, v):
        p = next(self.parameters())
        return torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=p.dtype, device=p.device)

    def dsigma_dm(self, theta, m):
        '''
        d sigma/dm (pb/GeV) at the masses m (GeV) for each HEFT point theta
        (array [5] or [N, 5]): a numpy array [N, len(m)].
        '''
        with torch.no_grad():
            th = self._tensor(np.atleast_2d(theta))
            a = self.density_coeffs(self._tensor(np.atleast_1d(m)))   # [M, 23]
            return (self.monomial_fn(th) @ a.T).cpu().numpy()          # [N, 23] @ [23, M]

    def coefficients(self, m):
        '''The 23 functions a_i(m) (pb/GeV) at the masses m: a numpy array [len(m), 23].'''
        with torch.no_grad():
            return self.density_coeffs(self._tensor(np.atleast_1d(m))).cpu().numpy()

    def coefficient_integrals(self, edges=None):
        '''
        The integrals A_ki of the 23 a_i over the bins: a numpy array
        [n_bins, 23] (pb). edges: None for the model's own bins, or any bin
        edges in GeV (as in SmoothHEFT.coefficient_integrals).
        '''
        with torch.no_grad():
            return self.bin_integrals(edges).cpu().numpy()

    def spectrum(self, theta, edges=None):
        '''
        The cross section (pb) in each bin for each HEFT point theta (array
        [5] or [N, 5]): a numpy array [N, n_bins], F = C @ A.T. edges: None for
        the model's own bins, or any bin edges in GeV (as in
        SmoothHEFT.spectrum, which also returns an uncertainty).
        '''
        with torch.no_grad():
            th = self._tensor(np.atleast_2d(theta))
            return (self.monomial_fn(th) @ self.bin_integrals(edges).T).cpu().numpy()
