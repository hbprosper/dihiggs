# ------------------------------------------------------------------------------
# make_models.py: write the data files of the stand-alone models in models/ from
# the trained models in code/runs, and check that the stand-alone versions
# reproduce the originals. Run it again whenever a featured model changes.
#
#   models/spline/spline_model.txt, spline_fit_covariance.bin, reference.txt
#   models/nn/nn_model.txt, reference.txt
#
# The reference values are computed with the original code (dihiggs.smooth and
# dihiggs.heftnet), not with the stand-alone versions.
#
# Run from code:   python make_models.py      (needs PyTorch and drwho; a few seconds)
# Created: Thu Dec 24 2026
# ------------------------------------------------------------------------------
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

CODE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(CODE)
sys.path.insert(0, REPO)                       # use the repository's dihiggs package

from dihiggs.smooth import SmoothHEFT, heft_monomials
from dihiggs.heftnet import HEFTDensity

SPLINE_RUN  = 'SMOOTH_J38'
NETWORK_RUN = 'FTD_SiLU_huber_d2_pearson_curv1e-06_sqrt255'

SPLINE_DIR  = os.path.join(REPO, 'models', 'spline')
NETWORK_DIR = os.path.join(REPO, 'models', 'nn')

EDGES   = 255.0 + 15.0 * np.arange(81)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])

# the HEFT points of the reference values: (kappa_lambda, c_t, c_tt, c_ggh, c_gghh)
THETAS = np.array([[ 1.00,  1.00,  0.00,  0.00,  0.00],      # the Standard Model
                   [ 5.00,  1.00,  0.00,  0.00,  0.00],
                   [-0.38,  0.76,  3.05, -1.53,  4.54],      # weak cancellation     (Fig. 4 of the paper,
                   [ 8.47,  0.97, -0.75, -1.99, -0.97],      # typical                rounded)
                   [-5.53, -2.74, -1.16, -0.91, -1.88]])     # strong cancellation


def write_model(filename, title, entries):
    '''"name n" followed by n numbers, for each entry; 17 digits, so that nothing is lost.'''
    with open(filename, 'w') as f:
        f.write(title)
        for name, comment, values in entries:
            values = np.ravel(values)
            f.write(f'\n# {comment}\n{name} {len(values)}\n')
            for k in range(0, len(values), 5):
                f.write(' '.join(f'{v:.17g}' for v in values[k:k + 5]) + '\n')


def write_reference(filename, columns, tables):
    '''One line per HEFT point and bin: theta, the bin edges, and the tables [N, 80] in fb.'''
    with open(filename, 'w') as f:
        f.write('# kappa_lambda c_t c_tt c_ggh c_gghh  m_lo m_hi (GeV)  ' + ' '.join(columns) + ' (fb)\n')
        for s, theta in enumerate(THETAS):
            for k in range(80):
                row = [f'{v:g}' for v in np.r_[theta, EDGES[k:k + 2]]] + [f'{1e3 * t[s, k]:.12e}' for t in tables]
                f.write(' '.join(row) + '\n')


# ---- the B-spline model --------------------------------------------------------
model = SmoothHEFT.load(os.path.join(CODE, 'runs', SPLINE_RUN, 'smooth_model.npz'))
basis = model.basis

common = [('range', 'the range of the model (GeV)', [basis.m_lo, basis.m_hi]),
          ('m_h', 'the Higgs boson mass (GeV)', [125.0]),
          ('eps_poly', 'the relative systematic uncertainty: ln epsilon = c2 u^2 + c1 u + c0, u = (m - 855)/600; c2 c1 c0',
           model.eps_poly)]

write_model(os.path.join(SPLINE_DIR, 'spline_model.txt'),
            f'# The B-spline model of the di-Higgs spectrum (run {SPLINE_RUN}); written by code/make_models.py\n',
            common + [('breaks', 'the breakpoints of the cubic B-splines (GeV)', basis.breaks),
                      ('beta', 'the coefficients beta_ij (pb/GeV), j = 1 ... 38 for each i = 1 ... 23', model.beta)])

# The posterior covariance of beta is H^-1 = U^T U, with U = L^-1 and H = L L^T
U = np.linalg.inv(model.L)
U[np.tril_indices(model.P)].astype('<f8').tofile(os.path.join(SPLINE_DIR, 'spline_fit_covariance.bin'))

sigma, fit = model.spectrum(THETAS, model_error=False)
total      = model.spectrum(THETAS)[1]
A    = model.coefficient_integrals(basis.integrals(EDGES))
syst = model.epsilon(CENTRES) * (np.abs(heft_monomials(THETAS)) @ np.abs(A).T)
assert np.allclose(np.hypot(fit, syst), total, rtol=1e-10)

write_reference(os.path.join(SPLINE_DIR, 'reference.txt'), ['sigma', 'fit', 'syst'], [sigma, fit, syst])

# ---- the neural network model -----------------------------------------------------
folder  = os.path.join(CODE, 'runs', NETWORK_RUN)
config  = yaml.safe_load(open(os.path.join(folder, 'dihiggs_config.yaml')))
density = config['density']

# the stand-alone version is written for exactly this kind of network
assert config['model'] == 'density' and config['activation'] == 'nn.SiLU'
assert density['threshold'] and density['input_map'] == 'sqrt255' and density['n_nodes'] == 8

network = HEFTDensity(activation=config['activation'], threshold=density['threshold'],
                      n_nodes=density['n_nodes'], input_map=density['input_map'])
network.load(os.path.join(folder, 'dihiggs_params.pth'))
network = network.double()

state  = {k: v.detach().cpu().numpy() for k, v in network.state_dict().items()}
layers = sorted({int(k.split('.')[1]) for k in state if k.startswith('P.')})

entries = common + [('n_layers', 'the number of layers of P', [len(layers)])]
for n, k in enumerate(layers):
    entries += [(f'P{n}.weight', f'layer {n + 1} of P: weights, one row per output', state[f'P.{k}.weight']),
                (f'P{n}.bias',   f'layer {n + 1} of P: biases', state[f'P.{k}.bias'])]
entries += [('Q.weight', 'Q: weights', state['Q.weight']), ('Q.bias', 'Q: biases', state['Q.bias'])]

write_model(os.path.join(NETWORK_DIR, 'nn_model.txt'),
            f'# The neural network model of the di-Higgs spectrum (run {NETWORK_RUN}); written by code/make_models.py\n', entries)

A_nn    = network.coefficient_integrals(EDGES)
syst_nn = model.epsilon(CENTRES) * (np.abs(heft_monomials(THETAS)) @ np.abs(A_nn).T)
write_reference(os.path.join(NETWORK_DIR, 'reference.txt'), ['sigma', 'syst'], [network.spectrum(THETAS, EDGES), syst_nn])

# ---- check the stand-alone versions --------------------------------------------------
subprocess.run([sys.executable, 'dihiggs_spline.py'], cwd=SPLINE_DIR, check=True)
subprocess.run([sys.executable, 'dihiggs_nn.py'], cwd=NETWORK_DIR, check=True)

compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
if compiler:
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, 'test_spline')
        subprocess.run([compiler, '-std=c++11', '-O2', '-Wall', '-o', exe, 'test_spline.cpp'], cwd=SPLINE_DIR, check=True)
        subprocess.run([exe], cwd=SPLINE_DIR, check=True)
else:
    print('no C++ compiler found: the C++ version was not checked')
