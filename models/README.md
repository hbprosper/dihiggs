# The di-Higgs models, ready to use

Two stand-alone models of the gluon-fusion di-Higgs spectrum, dσ/dm<sub>hh</sub>, at NLO in QCD and √s = 13 TeV, as a function of the five HEFT parameters.

| __folder__ | __model__ | __languages__ | __needs__ |
| :--- | :--- | :--- | :--- |
| [`spline/`](spline/README.md) | the B-spline model (**recommended**) | Python, C++ (also in ROOT) | NumPy, or a C++11 compiler |
| [`nn/`](nn/README.md) | the neural network model, an independent check | Python | NumPy |

Each folder is complete in itself: you can copy it anywhere. To download only these folders, see the top of the [main README](../README.md).

For the authors: `code/make_models.py` writes the data files here from the trained models in `code/runs`, and checks that the stand-alone versions reproduce the originals. Do not edit the data files by hand.
