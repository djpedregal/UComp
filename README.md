<img src="logo_UComp.png" alt="UComp logo" width="160" align="right"/>

# UComp

UComp identifies, estimates and forecasts univariate time series models automatically. Given a
series, it searches among many candidate models, picks the best one by an information criterion
(AIC, BIC or AICc), estimates it by maximum likelihood and returns forecasts with their
uncertainty, the estimated components and diagnostics. The user may let UComp decide everything,
fix some parts of the model and let it choose the rest, or fix the whole model.

The core is written in C++ for speed and is shared by the interfaces to each language.

## Model families

**Unobserved Components (UC)**, in the spirit of Harvey (1989). The series is decomposed into
components with a direct interpretation, each one modelled in state space form and estimated
with the Kalman filter and smoother:

- trend: random walk, integrated random walk, local linear trend or damped trend;
- seasonal: trigonometric, with equal or different variances by harmonic;
- cycles: of fixed period or with the period estimated, with a test for their presence;
- irregular: white noise or ARMA;
- exogenous inputs, automatic detection of outliers (additive outliers, level shifts and slope
  changes) and time-varying parameters.

The search over trend, seasonal and irregular specifications may be exhaustive or stepwise.

**ExponenTial Smoothing (ETS)**, in the spirit of Hyndman et al. (2008). Each model combines an
additive or multiplicative error, a trend (none, additive or multiplicative, possibly damped) and
a seasonal component (none, additive or multiplicative). By default UComp searches all of them
except those with multiplicative trend and the numerically unstable ANM, AAM and AAdM; all 30
can be searched on request. It also handles ARMA errors, exogenous inputs, missing values and short series.
Forecast intervals are analytic or obtained by bootstrap simulation.

**Tobit ETS (TETS)**: ETS models for censored series, where the observations are limited from
below, from above or both (for example, sales that cannot be negative or demand limited by
capacity). The limits may be constant or change over time, and the model is identified
automatically as in ETS.

## Tools

- Box-Cox transformations, with the parameter estimated automatically if wanted.
- Forecast accuracy measures (`Accuracy`): bias, MAE, RMSE, MASE, RMSSE and, given forecast
  standard deviations, interval coverage, width, interval score and pinball losses.
- Rolling-origin forecast evaluation of any set of methods, in parallel if wanted (`slide`).
- Diagnostic tests on residuals (autocorrelation, Gaussianity, heteroscedasticity, CUSUM).
- Experimental forecasting of weekly and daily series with several seasonal patterns.

## Repository layout

| Folder | Contents |
|---|---|
| [`R-package/`](R-package) | R package (on [CRAN](https://CRAN.R-project.org/package=UComp)) |
| [`dev/`](dev) | Benchmarks and reference results used during development |

Python (PyPI) and MATLAB (MATLAB Central) versions built on the same C++ core are in preparation.

## Installation

R, from CRAN:

```r
install.packages("UComp")
```

R, development version from this repository:

```r
remotes::install_github("djpedregal/UComp", subdir = "R-package")
```

## Quick example (R)

```r
library(UComp)
m <- UC(log(AirPassengers))   # automatic identification of a UC model
m
plot(m)                       # estimated components
e <- ETS(AirPassengers, h = 24)
e$yFor                        # forecasts
```

## References

Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*.
Cambridge University Press.

Hyndman, R. J., Koehler, A. B., Ord, J. K. & Snyder, R. D. (2008). *Forecasting with Exponential
Smoothing: The State Space Approach*. Springer.

de Jong, P. & Penzer, J. (1998). Diagnosing shocks in time series. *Journal of the American
Statistical Association*, 93(442), 796–806.

Pedregal, D. J. & Young, P. C. (2002). Statistical approaches to modelling and forecasting time
series. In M. Clements & D. Hendry (Eds.), *Companion to Economic Forecasting* (pp. 69–104).
Blackwell.

Durbin, J. & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*. Oxford
University Press.

## Author

Diego J. Pedregal, Universidad de Castilla-La Mancha.

## License

GPL-3. See [LICENSE](LICENSE).
