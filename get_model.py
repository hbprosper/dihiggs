#!/usr/bin/env python3
# ------------------------------------------------------------------------------
# get_model.py: download only what is needed to use a model of the di-Higgs
# spectrum, and check that it works.
#
#     git clone --depth 1 --filter=blob:none --sparse https://github.com/hbprosper/dihiggs
#     cd dihiggs
#     python get_model.py spline         # the B-spline model (recommended): Python and C++
#     python get_model.py nn             # the neural network model: Python
#     python get_model.py both
#
# The clone command brings only the files at the top of the repository. This script
# adds the folder models/spline or models/nn, using git's "sparse checkout". To get
# the whole repository later:   git sparse-checkout disable
#
# Needs git 2.26 or later and Python 3.7 or later; the models need NumPy.
# ------------------------------------------------------------------------------
import argparse
import os
import subprocess
import sys

REPO   = os.path.dirname(os.path.abspath(__file__))
MODELS = {'spline': 'dihiggs_spline.py', 'nn': 'dihiggs_nn.py'}      # the folder in models/, and its test


def git(*args):
    '''Run a git command in the repository; returns (succeeded, output).'''
    try:
        r = subprocess.run(['git', *args], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError:
        sys.exit('git was not found: please install it first')
    return r.returncode == 0, r.stdout.decode(errors='replace').strip()


def download(name):
    '''Add the folder models/<name> to the checkout, unless it is there already.'''
    folder = os.path.join(REPO, 'models', name)
    if os.path.exists(os.path.join(folder, MODELS[name])):
        print(f'models/{name} is already here')
        return

    # In a full clone nothing is missing, and the checkout must not be changed
    if git('config', '--get', 'core.sparseCheckout')[1].lower() != 'true':
        sys.exit(f'models/{name} is missing, although this is not a sparse clone. Try:  git checkout -- models/{name}')

    print(f'downloading models/{name} ...')
    for command in (['sparse-checkout', 'init', '--cone'], ['sparse-checkout', 'add', f'models/{name}']):
        ok, output = git(*command)
        if not ok:
            sys.exit(f'git {" ".join(command)} failed:\n{output}')
    if not os.path.exists(os.path.join(folder, MODELS[name])):
        sys.exit(f'git did not bring models/{name}; is the clone up to date?')


def check(name):
    '''Compare the model with its reference values.'''
    try:
        import numpy                                   # noqa: F401
    except ImportError:
        print('NumPy is not installed, so the model was not checked. The Python version needs it:  pip install numpy')
        return
    if subprocess.run([sys.executable, MODELS[name]], cwd=os.path.join(REPO, 'models', name)).returncode != 0:
        sys.exit(f'the check of models/{name} failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download a model of the di-Higgs spectrum and check it.')
    parser.add_argument('model', choices=['spline', 'nn', 'both'],
                        help='spline: the B-spline model (recommended); nn: the neural network model')
    choice = parser.parse_args().model

    names = list(MODELS) if choice == 'both' else [choice]
    for name in names:
        download(name)
        check(name)
    print('\nReady. See ' + ' and '.join(f'models/{n}/README.md' for n in names) + ', and example.py there.')
