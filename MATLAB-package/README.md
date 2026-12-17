<img src="logo_UComp.png" alt="UComp logo" width="160" align="right"/>

# UComp for MATLAB

UComp identifies, estimates and forecasts univariate time series models automatically:
Unobserved Components (UC), ExponenTial Smoothing (ETS) and Tobit ETS (TETS) models for censored
series. This is the MATLAB version of the R package
[UComp](https://CRAN.R-project.org/package=UComp) 7.0.0. It calls the same C++ core through a
MEX file and has the same functions, arguments, defaults, results and printed output, so that
anyone who knows UComp in R can use it here, and the other way round.

See the [GitHub repository](https://github.com/djpedregal/UComp) for a description of the models.

## Requirements

- MATLAB R2022b or later. No other toolbox is needed. With Parallel Computing Toolbox,
  `slide(..., parallel=true)` runs in parallel; without it, in series.
- The toolbox file has the compiled MEX file for Windows (64 bits), Linux (64 bits) and macOS on
  Apple silicon (MATLAB R2023b or later, the first native release). On Intel Macs, or wherever
  that MEX file cannot be loaded, it is compiled automatically the first time a function needs
  it (only once; it takes about a minute), from the C++ sources the toolbox file carries. That
  needs a C++17 compiler set up for MATLAB: Xcode on macOS, g++ on Linux, Visual Studio on
  Windows, and `mex -setup C++`.

## Installation

Download `UComp.mltbx` from the
[releases of the repository](https://github.com/djpedregal/UComp/releases) (or from the Add-On
Explorer of MATLAB) and open it in MATLAB. Check it with:

```matlab
which ETS        % the class ETS of UComp
help ETS
```

From the sources (needs a C++17 compiler set up with `mex -setup C++` and the headers of
[Armadillo](https://arma.sourceforge.net) 15.6.0):

```matlab
% from MATLAB-package/ in a copy of the repository
setenv("ARMADILLO_INCLUDE", "/path/to/armadillo-15.6.0/include")
buildtool mex    % copies the core from ../R-package/src and compiles private/UComp_mex
addpath(pwd)
```

`buildtool test` runs the tests, which compare the results with the reference results written
by the R package (`../reference`).

## Quick example

```matlab
y = load_data("airpas");          % monthly timetable
y.airpas = log(y.airpas);
m = UC(y)                         % automatic identification of a UC model
plot(m)                           % estimated components
e = ETS(y, h=24);
e.yFor                            % forecasts (a timetable)
tests(y);                         % diagnostic tests and plots
y.airpas = max(y.airpas, 6);      % censored from below at 6
t = TETS(y, model="AAA", Ymin=6);
```

## Functions

| Group | Functions |
|---|---|
| UC | `UC`, `UCsetup`, `UCforecast`, `UCestim`, `UCvalidate`, `UCcomponents`, `UCfilter`, `UCsmooth`, `UCdisturb`, `UCcommand`, `UChp`, `getp0`, `coef` |
| ETS | `ETS`, `ETSsetup`, `ETSforecast`, `ETSestim`, `ETSvalidate`, `ETScomponents` |
| TETS | `TETS`, `TETSsetup`, `TETSforecast`, `TETSestim`, `TETSvalidate`, `TETScomponents` |
| Methods of the models | `disp`, `summary`, `plot`, `fitted`, `residuals`; for UC also `logLik`, `AIC`, `BIC`, `predict`, `tsdiag` |
| Box-Cox | `box_cox`, `inv_box_cox`, `invBoxCox`, `auxInvBoxCox` |
| Forecast evaluation | `Accuracy`, `slide`, `plotSlide` |
| Diagnostics | `tests`, `tsDisplay`, `sumStats`, `gaussTest`, `ident`, `plotBar`, `plotAcfPacf`, `cusum`, `varTest` |
| Data | `load_data` (`airpas`, `ch4`, `gdp`, `ipi`, `OECDgdp`, `sales`, `USgdp`) |

Each function has its help (`help ETS`, `doc ETS`), translated from the R documentation, with
examples. `Contents.m` lists them all.

## Differences from R

- Time series are numeric vectors, with the period in `s` (ETS, TETS) or `periods` (UC), or
  regular timetables, whose period is deduced from the dates (monthly 12, quarterly 4, annual 1).
  Results with dates are timetables; `NA` is `NaN` and `NULL` is `[]`.
- Optional arguments are given as `name=value`. Names with dots in R use an underscore:
  `box.cox` is `box_cox`, `inv.box.cox` is `inv_box_cox`, `n.ahead` is `n_ahead` and `gof.lag`
  is `gof_lag`.
- `UComp`, `ETS` and `TETS` are classes; `print` is `disp` (typing the name of a model prints
  its table, as in R). `logLik` returns a number (`[ll, df, nobs] = logLik(m)`). `coef` is a
  function for UC models.
- `slide` returns the names of the methods as a second output, `plotSlide` takes them with
  `methods=` and its argument `step` cannot be omitted.
- Plots are MATLAB graphics, not ggplot2.
- The bootstrap of ETS and TETS uses another random number generator: its simulations differ
  from those of R, and `rng` makes them reproducible.
- The estimation runs in compiled code: Ctrl-C does not stop it.
- `DAYforecast` and `WEEKforecast` (experimental in R) are not included.

Estimates may differ from those of R in the last digits (another compiler and another BLAS).

## Name clashes

`cusum`, `ident`, `varTest`, `gaussTest` and `sumStats` keep their names from R, but other
toolboxes have functions with the same name (`cusum` of Signal Processing Toolbox, `ident` of
System Identification Toolbox and, on Windows and macOS, where file names are not case
sensitive, `vartest` of Statistics and Machine Learning Toolbox). Which one runs depends on the
order of the MATLAB path: check it with `which -all cusum`, and put UComp first if needed. The
functions of UComp always use their own versions internally, whatever the order.

## License and author

GPL-3 (see [LICENSE](LICENSE)). Diego J. Pedregal, Universidad de Castilla-La Mancha.

The toolbox file also carries, to compile the MEX file, the headers of
[Armadillo](https://arma.sourceforge.net) (Apache License 2.0; its license and notice are in
`src/armadillo`).
