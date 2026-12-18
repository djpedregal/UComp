<img src="https://raw.githubusercontent.com/djpedregal/UComp/master/logo_UComp.png" alt="UComp logo" width="160" align="right"/>

# UComp for Python

UComp identifies, estimates and forecasts univariate time series models automatically:
Unobserved Components (UC), ExponenTial Smoothing (ETS) and Tobit ETS (TETS) models for censored
series. This is the Python version of the R package
[UComp](https://CRAN.R-project.org/package=UComp) 7.0.0. It calls the same C++ core and has
the same functions, arguments, defaults, results and printed output, so that anyone who knows
UComp in R can use it here, and the other way round.

See the [GitHub repository](https://github.com/djpedregal/UComp) for a description of the models.

## Installation

```
pip install UComp
```

Python 3.10 or later, with numpy, scipy, pandas and matplotlib. There are compiled wheels for
Windows (x64), Linux (x86_64) and macOS (Apple silicon and Intel, macOS 11 or later); they carry
everything they need, BLAS and LAPACK included. Elsewhere pip builds the package from its source
distribution, which needs a C++17 compiler, CMake and a BLAS/LAPACK library (OpenBLAS, or
Accelerate on macOS).

### Upgrading from UComp 1.x

Version 7 replaces the Python package UComp 1.1.7 with a new interface, the one of the R
package: code written for 1.x does not run unchanged (for example, UC models take the seasonal
periods in `periods`, the Box-Cox parameter is `lambda_`, and ARIMA and PTS models are no longer
included). To keep using the old version: `pip install "UComp<7"`.

## Quick example

```python
import numpy as np
from UComp import UC, ETS, TETS, tests, load_data

y = np.log(load_data("airpas"))   # monthly pandas Series with a PeriodIndex
m = UC(y)                         # automatic identification of a UC model
print(m)                          # table of results
fig = m.plot()                    # estimated components
e = ETS(y, h=24)
e.yFor                            # forecasts (a Series with dates)
out = tests(y)                    # diagnostic tests and plots
print("".join(out))
yc = np.maximum(y, 6)             # censored from below at 6
t = TETS(yc, model="AAA", Ymin=6)
```

## Functions

| Group | Functions |
|---|---|
| UC | `UC`, `UCsetup`, `UCforecast`, `UCestim`, `UCvalidate`, `UCcomponents`, `UCfilter`, `UCsmooth`, `UCdisturb`, `UCcommand`, `UChp`, `getp0`, `coef` |
| ETS | `ETS`, `ETSsetup`, `ETSforecast`, `ETSestim`, `ETSvalidate`, `ETScomponents` |
| TETS | `TETS`, `TETSsetup`, `TETSforecast`, `TETSestim`, `TETSvalidate`, `TETScomponents` |
| Methods of the models | `summary`, `plot`, `fitted`, `residuals` (and `print(m)`); for UC also `logLik`, `AIC`, `BIC`, `predict`, `tsdiag` |
| Box-Cox | `box_cox`, `inv_box_cox`, `invBoxCox`, `auxInvBoxCox` |
| Forecast evaluation | `Accuracy`, `slide`, `slideAux`, `plotSlide` |
| Diagnostics | `tests`, `tsDisplay`, `sumStats`, `gaussTest`, `ident`, `plotBar`, `plotAcfPacf`, `cusum`, `varTest` |
| Data | `load_data` (`airpas`, `ch4`, `gdp`, `ipi`, `OECDgdp`, `sales`, `USgdp`) |

Each function has its help (`help(UComp.ETS)`), translated from the R documentation, with
examples. Errors raise `UCompError` with the message of R, and the warnings of R are
`UCompWarning`.

## Time series and results

- A time series is a `pandas.Series` with a `PeriodIndex` (or a regular `DatetimeIndex`), the
  `ts` of R: its period is deduced from the dates (monthly 12, quarterly 4, annual 1). A numeric
  vector (a list or an `ndarray`) works too, with the period given in `s` (ETS, TETS) or
  `periods` (UC).
- Results with dates are `Series` or `DataFrame` with the dates that follow those of the series.
  Named vectors of R (the parameters `p` of UC) are `Series`; tables are `DataFrame`; `NA` is
  `NaN` and `NULL` is `None`.
- The models are objects of the classes `UComp`, `ETS` and `TETS`, whose attributes are the
  fields of the R lists, with the same names (`m.yFor`, `m.comp`, `m.p`...). As in R, the
  functions return a modified copy: `m2 = UCestim(m1)` does not change `m1`.

## Differences from R

- Arguments with a dot in R use an underscore: `box.cox` is `box_cox`, `inv.box.cox` is
  `inv_box_cox`, `n.ahead` is `n_ahead` and `gof.lag` is `gof_lag`. `lambda` is a reserved word
  in Python: the argument and the attribute are `lambda_`.
- Methods of R are methods of the classes: `m.plot()`, `m.fitted()`, `m.predict()`...
  `print(m)` (or `m` in the console) and `m.summary()` print the table of results. `coef` is a
  function: `coef(m)`. `m.logLik()` returns a number with the attributes `df` and `nobs`.
- Plots are matplotlib figures, not ggplot2; the plotting functions return them.
- `slide` returns a numpy array whose attribute `methods` has the names of the methods (its
  dimnames in R). With `parallel=True` it runs in several processes, so the forecasting function
  must be defined in a module (not a `lambda`).
- `tests` returns a list of lines: `print("".join(out))` is `cat(out)` in R.
- The bootstrap of ETS and TETS uses another random number generator: its simulations differ
  from those of R; `numpy.random.seed` makes them reproducible.
- The estimation runs in compiled code: Ctrl-C does not stop it.
- `DAYforecast` and `WEEKforecast` (experimental in R) are not included.

Estimates may differ from those of R in the last digits (another compiler and another BLAS).

## Tests

The tests compare the results with reference results written by the R package (the folder
`reference/` of the [repository](https://github.com/djpedregal/UComp)). From `Python-package/`
in a copy of the repository, with the package installed:

```
pip install pytest
pytest
```

## License and author

GPL-3 (see [LICENSE](https://github.com/djpedregal/UComp/blob/master/Python-package/LICENSE)).
Diego J. Pedregal, Universidad de Castilla-La Mancha.

The compiled extension contains [Armadillo](https://arma.sourceforge.net) (Apache License 2.0)
and the wheels for Windows and Linux contain [OpenBLAS](https://www.openmathlib.org/OpenBLAS)
(BSD license): see
[LICENSES_bundled.txt](https://github.com/djpedregal/UComp/blob/master/Python-package/LICENSES_bundled.txt).
