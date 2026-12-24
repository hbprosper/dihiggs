# The neural network model of the di-Higgs spectrum

An independent check of the [B-spline model](https://github.com/hbprosper/dihiggs/tree/main/models/spline), which is the recommended one. It needs only NumPy, not PyTorch.

```python
from dihiggs_nn import DiHiggsNN

model = DiHiggsNN()
sigma, sd = model.spectrum([1, 1, 0, 0, 0])                    # 80 bins of 15 GeV
sigma, sd = model.spectrum([1, 1, 0, 0, 0], [300, 400, 600])   # your own bins
density, sd = model.density([1, 1, 0, 0, 0], [350, 400])       # at given masses
```

`theta` can also be an array of many points, [N, 5]. See `example.py`.

## What it gives

* **θ** is always (κ<sub>λ</sub>, c<sub>t</sub>, c<sub>tt</sub>, c<sub>ggh</sub>, c<sub>gghh</sub>), in this order. The Standard Model is (1, 1, 0, 0, 0).
* **Units:** masses in GeV, cross sections in a bin in fb, densities in fb/GeV.
* **Range:** 255 to 1455 GeV; a mass outside it is refused. The part of the spectrum outside this range is not included.
* **Bins:** any increasing bin edges in this range. The default is the 80 bins of 15 GeV used in the fit.

## Before you use it

* The model was fitted to POWHEG spectra with θ drawn from a broad Gaussian around the Standard Model. The central 99% of the points lie within about −13 < κ<sub>λ</sub> < 15, −4.5 < c<sub>t</sub> < 6, and c<sub>tt</sub>, c<sub>ggh</sub>, c<sub>gghh</sub> within ±5.5.
* Where the terms of the cross section cancel strongly, the prediction can be very small, or even slightly negative. Look at its uncertainty there.
* The uncertainty is that of this model of the NLO calculation. The uncertainties of the calculation itself (scales, parton distributions, top-quark mass scheme) are **not** included.

## The uncertainty

`sd` is the systematic uncertainty only, with the relative uncertainty ε(m) of the B-spline model. The network is a single fit and has no fit uncertainty of its own. The systematic uncertainty is defined for bins of 15 GeV; for a wider bin, those of its 15 GeV pieces are added linearly, as if they were fully correlated, which is the conservative choice. The model is described in appendix B of the paper.

## Test

```
python dihiggs_nn.py
```

This compares the model with the values in `reference.txt`, computed with the original PyTorch code, and prints PASS or FAIL.
