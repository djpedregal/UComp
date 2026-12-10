# UComp (R package)

Automatic identification, estimation and forecasting of univariate time series models. The
computations are done by a C++ core (Rcpp and RcppArmadillo).

- **UC**: Unobserved Components models in the spirit of Harvey (1989): trend, seasonal,
  irregular (white noise or ARMA), cycles, exogenous inputs and outliers. The model may be
  identified automatically by information criteria, in full or for some components only.
- **ETS**: ExponenTial Smoothing models in the spirit of Hyndman et al. (2008), with automatic
  identification, exogenous inputs, ARMA errors and missing values.
- **TETS**: Tobit (censored) ExponenTial Smoothing, with limits from below (`Ymin`) and above
  (`Ymax`).

## Installation

From CRAN:

```r
install.packages("UComp")
```

Development version from GitHub:

```r
remotes::install_github("djpedregal/UComp", subdir = "R-package")
```

## Examples

```r
library(UComp)

# UC model, automatically identified, with 24 months of forecasts
m <- UC(log(AirPassengers), h = 24)
m                 # estimation summary
plot(m)           # estimated components

# ETS model, automatically identified
e <- ETS(AirPassengers, h = 24)
e$yFor            # forecasts
sqrt(e$yForV)     # forecast standard deviations

# Tobit ETS, with the series censored from below
t <- TETS(AirPassengers, Ymin = 150)

# Forecast accuracy on the last two years, with 95% interval measures
y <- window(AirPassengers, end = c(1958, 12))
e2 <- ETS(y, h = 24)
Accuracy(cbind(ETS = e2$yFor), AirPassengers, cbind(ETS = sqrt(e2$yForV)))
```

## Main functions

| Family | Functions |
|---|---|
| UC | `UC`, `UCsetup`, `UCestim`, `UCvalidate`, `UCfilter`, `UCsmooth`, `UCdisturb`, `UCcomponents`, `UChp` |
| ETS | `ETS`, `ETSsetup`, `ETSestim`, `ETSvalidate`, `ETScomponents`, `ETSforecast` |
| TETS | `TETS`, `TETSsetup`, `TETSestim`, `TETSvalidate`, `TETScomponents`, `TETSforecast` |
| Tools | `Accuracy`, `slide`, `plotSlide`, `tests`, `tsDisplay`, `box.cox`, `inv.box.cox` |

All models have `print`, `summary`, `plot`, `fitted` and `residuals` methods; UC models also have
`predict`, `coef`, `AIC`, `BIC`, `logLik` and `tsdiag`.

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

## License

GPL-3.
