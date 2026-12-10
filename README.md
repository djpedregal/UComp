<img src="logo_UComp.png" alt="UComp logo" width="160" align="right"/>

# UComp

UComp identifies, estimates and forecasts univariate time series models automatically:

- **UC**: Unobserved Components models in the spirit of Harvey (1989), automatically identified
  by information criteria.
- **ETS**: ExponenTial Smoothing models in the spirit of Hyndman et al. (2008).
- **TETS**: Tobit (censored) ExponenTial Smoothing, with constraints from above and below.

The core is written in C++ and is shared by the interfaces to each language.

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
