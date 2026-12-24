# The B-spline model of the di-Higgs spectrum

## Python

Needs only NumPy.

```python
from dihiggs_spline import DiHiggsSpline

model = DiHiggsSpline()
sigma, sd = model.spectrum([1, 1, 0, 0, 0])                    # 80 bins of 15 GeV
sigma, sd = model.spectrum([1, 1, 0, 0, 0], [300, 400, 600])   # your own bins
```

`theta` can also be an array of many points, [N, 5]. See `example.py`.

| __method__ | __returns__ |
| :--- | :--- |
| `spectrum(theta, edges)` | cross section in each bin, and its uncertainty |
| `uncertainties(theta, edges)` | cross section, fit uncertainty, systematic uncertainty |
| `density(theta, m)` | dσ/dm at the masses `m`, and its uncertainty |

## C++

One header, `dihiggs_spline.hpp`, which needs only the C++11 standard library. See `example.cpp`.

```cpp
#include "dihiggs_spline.hpp"

dihiggs::Spline model("models/spline");              // the folder with the data files
dihiggs::Prediction p = model.spectrum({1, 1, 0, 0, 0});
// p.sigma[k] and p.sd[k] for the bin from p.edges[k] to p.edges[k+1]
```

```
g++ -std=c++11 -O2 -o example example.cpp && ./example
```

In ROOT, use the same `#include` in a macro, or type `root -l -q example.cpp`.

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

`sd` is the fit uncertainty and the systematic uncertainty added in quadrature. The fit uncertainty is exact for any bins. The systematic uncertainty is defined for bins of 15 GeV; for a wider bin, those of its 15 GeV pieces are added linearly, as if they were fully correlated, which is the conservative choice. The method is described in appendix A of the paper.

## Test

```
python dihiggs_spline.py                                              # Python
g++ -std=c++11 -O2 -o test_spline test_spline.cpp && ./test_spline    # C++
```

Each compares the model with the values in `reference.txt`, computed with the original code, and prints PASS or FAIL.

## Files

| __file__ | |
| :--- | :--- |
| `dihiggs_spline.py`, `dihiggs_spline.hpp` | the model in Python and in C++ |
| `spline_model.txt` | the parameters |
| `spline_fit_covariance.bin` | the covariance of the fit (3 MB), for the fit uncertainty |
| `reference.txt`, `test_spline.cpp` | for the tests |
