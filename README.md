# dihiggs
Modeling the di-Higgs cross section as a function of the parameters of the Higgs effective field theory (HEFT).

**New here?** Open [`guide.html`](guide.html) in a browser (download it, or clone the repository): a one-page guide to what to read first, which notebooks to run in which order, and where everything lives.


## I just want to use a model
This downloads only the few files you need, not the whole repository, and checks that they work:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/hbprosper/dihiggs
cd dihiggs
python get_model.py spline
```

| __command__ | __model__ | __needs__ |
| :--- | :--- | :--- |
| `python get_model.py spline` | the B-spline model (**recommended**), in Python and C++ (also in ROOT) | NumPy, or a C++11 compiler |
| `python get_model.py nn` | the neural network model, in Python | NumPy (not PyTorch) |

Then see [`models/spline/README.md`](models/spline/README.md) or [`models/nn/README.md`](models/nn/README.md). In Python, for example:

```python
import sys; sys.path.append('models/spline')
from dihiggs_spline import DiHiggsSpline

model = DiHiggsSpline()
sigma, sd = model.spectrum([1, 1, 0, 0, 0])      # the Standard Model: fb in 80 bins of 15 GeV
```

The rest of this page is for those who want to train the models or repeat the studies.

## Dependencies
The notebooks, and `dihiggs` module, in this repository depend on one or more well-known
well-engineered and Python modules.

| __modules__   | __description__     |
| :---          | :---        |
| pytorch       | a powerful, flexible, research-level machine learning toolkit |
| numpy         | array manipulation and numerical analysis   |
| matplotlib    | a widely used plotting module for producing high quality plots |
| sympy         | an excellent symbolic mathematics module |
| scipy         | scientific computing    |
| pandas        | data table manipulation, often with data loaded from csv files |
| imageio      | photo-quality image display module |
| iminuit | a rewrite of the venerable CERN minimizer Minuit |
| emcee | one of many, many, Markov chain Monte Carlo modules |
| tqdm         | progress bar |
| joblib | module to save and load Python objects |
| importlib | importing and re-importing modules |

## Running on Google Colab
Each notebook in `code/` can be run on Google Colab without installing anything:

| __notebook__ | |
| :--- | :--- |
| `heft_prepare_data.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/heft_prepare_data.ipynb) |
| `heft_train.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/heft_train.ipynb) |
| `heft_test.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/heft_test.ipynb) |
| `heft_export.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/heft_export.ipynb) |
| `hmc_toy.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/hmc_toy.ipynb) |
| `heft_train_bnn.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/heft_train_bnn.ipynb) |
| `heft_train_ensemble.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/heft_train_ensemble.ipynb) |
| `heft_finetune.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hbprosper/dihiggs/blob/main/code/heft_finetune.ipynb) |

The first code cell of each notebook clones this repository, installs the `dihiggs` package (which also installs `drwho`), and makes `dihiggs/code` the working directory; outside Colab it does nothing. A few points to note:

1. Each Colab notebook runs on its own temporary machine. So that `heft_test.ipynb` can find the model trained by `heft_train.ipynb`, both notebooks set `USE_DRIVE = True`, which keeps the `runs/` folder in your Google Drive (`MyDrive/dihiggs/runs`). You will be asked to allow access to your Drive.
2. Training is much faster on a GPU: choose __Runtime > Change runtime type > GPU__.
3. On Colab, the files written by `heft_prepare_data.ipynb` last only as long as the runtime; `heft_train.ipynb` uses the data files in the repository.

## Exporting the original bin-by-bin network
This is for the original `HEFTNet` only. For the current models without PyTorch, see [`models/`](models/README.md).

`heft_export.ipynb` (or `python -m dihiggs.convert runs/L1Loss/dihiggs_config.yaml --out exported`, run in `code/`) writes two self-contained copies of the trained model for colleagues who do not use PyTorch:

| __folder__ | __the model__ | __needs__ |
| :--- | :--- | :--- |
| `exported/python/` | `heftnet_numpy.py` | numpy and the Python standard library |
| `exported/cpp/` | `heftnet.hpp` (header only; also works in ROOT) | the C++17 standard library |

Both read the trained parameters from a plain-text file, `heftnet_weights.txt`, take the di-Higgs mass in GeV, and return the cross section in pb per 15 GeV bin. Each folder has a README, an example program, and `reference.txt`, values from the PyTorch model that the example program uses to check the copy. The converter validates both copies against the PyTorch model before finishing.

The model itself is described in [`docs/dihiggs_model.pdf`](docs/dihiggs_model.pdf).

## Bayesian neural network
`dihiggs/hmc.py` samples the parameters of a model from their posterior density with Hamiltonian Monte Carlo, following Radford Neal, and computes posterior means, standard deviations and credible intervals of its output. It works with any deterministic PyTorch model and imports nothing from `dihiggs`. `code/hmc_toy.ipynb` checks it on problems with known answers (about a minute on a CPU); `code/heft_train_bnn.ipynb` applies it to `HEFTNet` (use a GPU). The design is described in [`docs/bnn/bnn_plan.pdf`](docs/bnn/bnn_plan.pdf).

## Bootstrap ensemble
`code/heft_train_ensemble.ipynb` trains an ensemble of `HEFTNet` models, either with different random seeds (`MODE = 'seeds'`) or, in addition, on bootstrap resamples of the training rows (`MODE = 'bootstrap'`), and tests on the holdout spectra whether the spread of the members accounts for the model's actual errors. `dihiggs/ensemble.py` provides the `Ensemble` class, with the same methods as `hmc.BNN`. The plan, including a discussion of the choice of reference ensemble, is [`docs/ensemble/ensemble_plan.pdf`](docs/ensemble/ensemble_plan.pdf).

## Huber-pull fine-tune
`code/heft_finetune.ipynb` fine-tunes a trained L1 model with the Huber loss applied to the pulls, the residuals in units of the POWHEG noise of each bin, using full-batch gradients, and compares the results on the holdout spectra. `dihiggs/finetune.py` holds the noise model, the loss and the fine-tune. The plan is [`docs/huber/huber_plan.pdf`](docs/huber/huber_plan.pdf).

##  Installation
The simplest way to install these Python modules is first to install a software environment system. 
You could just bite the bullet and install Anaconda! However, it may be better to install
**miniconda3**, which is a very slim version of Anaconda, on your laptop. Do so by following the instructions at:

https://www.anaconda.com/docs/getting-started/miniconda/system-requirements

Software environment systems such as Anaconda (__conda__ for short) make
it possible to have several separate self-consistent named
**environments** on a single machine, say your laptop. For example, you
may need to use Python 3.11.8 and an associated set of compatible
packages and at other times you may need to use Python 3.12.4 with
packages that require that particular version of Python.  If you install software without using environments there is
the danger that the software on your laptop will eventually become
inconsistent. Anaconda (and its lightweight companion miniconda)
provide a way, for example, to create a software environment
consistent with Python 3.11.8 and another that is consistent with
Python 3.12.4 without conflict.  

Of course, like anything humans make, miniconda3 is not
perfect. There are times when the only solution is to delete an
environment and rebuild by reinstalling the desired packages.

### Miniconda3

After installing miniconda3, it is a good idea to update conda using the command
```bash
conda update conda
```
#### Step 1 
Assuming conda is properly installed and initialized on your laptop, you can create an environment, here called *hh* using the command
```bash
conda create --name hh
```
and activate it by doing
```bash
conda activate hh
```
You need create the environment only once, but you must activate the desired environment whenever you create a new terminal window.

#### Step 2 
First install **pytorch**. (Tip: search the web for **conda install** and the
module name to get the exact syntax just in case it has changed.)
```
	conda install pytorch –c pytorch
```
The installation of **pytorch** will install some of the modules listed below, so check the list of modules as they scroll past.

#### Step 3
Install *jupyterlab*, *matplotlib*,  etc.
```bash
	conda install jupyterlab notebook
	conda install matplotlib
	conda install pandas
	conda install sympy
	conda install imageio
	conda install tqdm
```
Again be sure to check the exact syntax. This does change from time to time!

#### Step 4
Install __git__ if it is not yet on your system, then clone the **dihiggs** package.
```bash
	conda install git
	mkdir Projects
	cd Projects
	git clone https://github.com/hbprosper/dihiggs
	cd dihiggs
	pip install -e .
```
In the above the GitHub package *dihiggs* has been cloned into a folder/directory called *Projects* and installed so that it is available from any other folder on your machine.
