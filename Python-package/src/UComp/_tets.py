"""TOBIT ETS (TETS) models: TETSmodel.R, TETSestim.R, TETSvalidate.R,
TETScomponents.R and the methods of TETSS3functions.R of the R package."""

import copy
import warnings

import numpy as np
import pandas as pd

from ._errors import UCompWarning
from ._ets import (ETS, ETSestim, ETSsetup, ETSvalidate, _components, _ets_call,
                   _forecast_fields)
from ._ts import ts_data

_PARAMS = """\
    y : pandas.Series or array_like
        a time series to forecast: a ``Series`` with a ``PeriodIndex`` (or a
        regular ``DatetimeIndex``), or a numerical vector. This is the only
        input required. If a vector, the additional input ``s`` should be
        supplied compulsorily (see below).
    u : array_like, optional
        a matrix of input time series. If the output wanted to be forecast,
        matrix ``u`` should contain future values for inputs. A vector is
        one input; in a matrix, one input per row or per column.
    model : str, default "???"
        the model to estimate. It is a single string indicating the type of
        model for each component with one or two letters:

        - Error: ? / A
        - Trend: ? / N / A / Ad
        - Seasonal: ? / N / A
    s : int, optional
        seasonal period of time series (1 for annual, 4 for quarterly, ...).
        Default: the frequency of the dates of ``y`` (12 monthly, 4
        quarterly, 1 annual), or 1 for a numerical vector.
    h : int, optional
        forecast horizon. If the model includes inputs h is not used, the
        length of u is used instead. Default: {h_default}.
    criterion : str, default "aicc"
        information criterion for identification ("aic", "bic" or "aicc").
    forIntervals : bool, default False
        estimate forecasting intervals.
    bootstrap : bool, default False
        use bootstrap simulation for predictive distributions. The seed of
        the simulations is drawn from numpy's global generator, so
        ``numpy.random.seed()`` makes them reproducible (they do not match
        those of R).
    nSimul : int, default 5000
        number of simulation runs for bootstrap simulation of predictive
        distributions.
    verbose : bool, default False
        intermediate estimation output.
    alphaL : array_like, default (0, 1)
        constraints limits for alpha parameter.
    betaL : array_like, optional
        constraints limits for beta parameter. Default ``alphaL``.
    gammaL : array_like, optional
        constraints limits for gamma parameter. Default ``alphaL``.
    phiL : array_like, default (0.8, 0.98)
        constraints limits for phi parameter.
    p0 : array_like, default -99999 (none)
        initial values for parameter search (alpha, beta, phi, gamma,
        sigma2; four or five values) with constraints:

        - 0 < alpha < 1
        - 0 < beta < alpha
        - 0 < phi < 1
        - 0 < gamma < 1 - alpha
        - sigma2 > 0
    Ymin : float or array_like, default -inf
        scalar or vector of time varying censoring values from below.
    Ymax : float or array_like, default inf
        scalar or vector of time varying censoring values from above."""

_VALUE = """\
    TETS or ETS
        An object of class ``TETS`` (a subclass of ``ETS``), or of class
        ``ETS`` if no observation is at a limit (see above). Its attributes
        are all the inputs and the outputs listed below (as the fields of the
        R list). All the functions in this package fill in part of the
        attributes of any ``TETS`` object as specified in what follows
        (``TETS`` fills in all of them at once).

        After running ``TETSforecast`` or ``TETSestim``:

        - ``p``: Estimated parameters
        - ``truep``: Estimated smoothing parameters in their natural scale
        - ``criteria``: Values for estimation criteria (LogLik, AIC, BIC,
          AICc)
        - ``yFor``: Forecasted values of output
        - ``yForV``: Variance of forecasted values of output
        - ``ySimul``: Bootstrap simulations for forecasting distribution
          evaluation (one column per simulation)

        After running ``TETSvalidate``:

        - ``table``: Estimation and validation table (a list of lines;
          empty if not validated)
        - ``comp``: Estimated components in matrix form (a ``DataFrame``,
          one column per component)

        After running ``TETScomponents``:

        - ``comp``: Estimated components in matrix form

        ``TETS`` also sets ``v``, the first component (the innovations).

        ``yFor``, ``yForV``, ``ySimul``, ``comp`` and ``v`` have the dates
        that follow those of ``y`` (a ``PeriodIndex``) or, if ``y`` is a
        numerical vector, the times of R's ``as.ts(y)``: 1, 2, ... for ``y``
        and n + 1, n + 2, ... for the forecasts."""

_CENSORED = """\
    If no observation is at a limit (``min(Ymax - y)`` and ``min(y - Ymin)``
    are not 0), the data are not censored: the model is an ETS model and the
    result is an object of class ``ETS`` (with the attributes ``Ymin`` and
    ``Ymax``), as in R."""

_NOARG = object()


def _doc(f, h_default="2 * s"):
    f.__doc__ = f.__doc__.format(params=_PARAMS.format(h_default=h_default), value=_VALUE,
                                 censored=_CENSORED)
    return f


class TETS(ETS):
    """Runs all relevant functions for TETS modelling.

    ``TETS(y, Ymin=low)`` identifies, estimates, validates and forecasts a
    TOBIT ETS (TETS) model for the time series ``y`` censored from below at
    ``low``: it does what the R function ``TETS`` does (``TETSsetup`` and
    ``TETSvalidate``). See :func:`TETSforecast` for details.

{censored} ``TETS(...)`` returns then an ``ETS`` object, estimated with
    ``ETSvalidate``.

    The estimation runs in compiled code: Ctrl-C does not stop it.

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    Methods: those of ``ETS`` (``summary()``, ``print(m)``, ``plot()``,
    ``fitted()``, ``residuals()``), with ``TETSvalidate`` and
    ``TETScomponents``.

    See Also
    --------
    TETSforecast, TETSsetup, TETSestim, TETSvalidate, TETScomponents, ETS

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import TETS, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = TETS(y)
    >>> m1 = TETS(y, model="MAM")
    >>> yc = y.clip(lower=6)       # censored from below at 6
    >>> m1 = TETS(yc, model="ANA", Ymin=6)
    """

    def __new__(cls, y=_NOARG, u=None, model="???", s=None, h=None, criterion="aicc",
                forIntervals=False, bootstrap=False, nSimul=5000, verbose=False,
                alphaL=(0, 1), betaL=None, gammaL=None, phiL=(0.8, 0.98), p0=-99999,
                Ymin=-np.inf, Ymax=np.inf):
        if y is _NOARG:
            # empty object (copies, TETSsetup)
            return super().__new__(cls)
        m1 = TETSsetup(y, u, model, s, h, criterion, forIntervals, bootstrap, nSimul,
                       verbose, alphaL, betaL, gammaL, phiL, p0, Ymin, Ymax)
        if isinstance(m1, TETS):
            m1 = TETSvalidate(m1)
        else:
            m1 = ETSvalidate(m1)
        m1.v = m1.comp.iloc[:, 0]
        if m1.verbose:
            print(" ".join(m1.table), end="")
        return m1

    def __init__(self, y=_NOARG, u=None, model="???", s=None, h=None, criterion="aicc",
                 forIntervals=False, bootstrap=False, nSimul=5000, verbose=False,
                 alphaL=(0, 1), betaL=None, gammaL=None, phiL=(0.8, 0.98), p0=-99999,
                 Ymin=-np.inf, Ymax=np.inf):
        pass    # everything is done in __new__

    def _validated(self):
        return TETSvalidate(self)

    def _components(self):
        return TETScomponents(self)


_doc(TETS)


# ---- the test of censoring of TETSsetup -------------------------------------------

def _values(x):
    if x is None:
        return np.zeros(0)
    if isinstance(x, (pd.Series, pd.DataFrame)):
        x = x.to_numpy(dtype=float, na_value=np.nan)
    return np.asarray(x, dtype=float).ravel()


def _minus(a, b):
    """a - b in R: the shorter vector is recycled, with R's warning when the
    lengths are not multiples."""
    a, b = _values(a), _values(b)
    if a.size == 0 or b.size == 0:
        return np.zeros(0)
    n = max(a.size, b.size)
    if n % a.size or n % b.size:
        warnings.warn("longer object length is not a multiple of shorter object length",
                      UCompWarning, stacklevel=4)
    i = np.arange(n)
    return a[i % a.size] - b[i % b.size]


def _min(x):
    """min(x, na.rm = TRUE) in R (Inf, with R's warning, if nothing is left)."""
    x = x[~np.isnan(x)]
    if x.size == 0:
        warnings.warn("no non-missing arguments to min; returning Inf", UCompWarning,
                      stacklevel=4)
        return np.inf
    return x.min()


def _censored(y, Ymin, Ymax):
    """Not (min(Ymax - y) != 0 && min(y - Ymin) != 0), as TETSsetup in R."""
    return not (_min(_minus(Ymax, y)) != 0 and _min(_minus(y, Ymin)) != 0)


# ---- functions --------------------------------------------------------------------

def TETSsetup(y, u=None, model="???", s=None, h=None, criterion="aicc",
              forIntervals=False, bootstrap=False, nSimul=5000, verbose=False,
              alphaL=(0, 1), betaL=None, gammaL=None, phiL=(0.8, 0.98), p0=-99999,
              Ymin=-np.inf, Ymax=np.inf):
    """Sets up TOBIT TETS general univariate models.

    Creates a ``TETS`` object with the options given, without estimating it.
    See :func:`TETSforecast` for details.

{censored}

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    See Also
    --------
    TETS, TETSforecast, TETSvalidate, TETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import TETSsetup, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = TETSsetup(y)
    >>> m1 = TETSsetup(y, model="???")
    >>> m1 = TETSsetup(y, model="?AA")
    """
    out = ETSsetup(y, u, model, s, h, criterion, 1, False, False, forIntervals, bootstrap,
                   nSimul, verbose, alphaL, betaL, gammaL, phiL, p0)
    out.Ymin = Ymin
    out.Ymax = Ymax
    if not _censored(ts_data(y).values, Ymin, Ymax):
        return out
    m = TETS.__new__(TETS)
    m.__dict__.update(out.__dict__)
    return m


_doc(TETSsetup)


def TETSforecast(y, u=None, model="???", s=None, h=None, criterion="aicc",
                 forIntervals=False, bootstrap=False, nSimul=5000, verbose=False,
                 alphaL=(0, 1), betaL=None, gammaL=None, phiL=(0.8, 0.98), p0=-99999,
                 Ymin=-np.inf, Ymax=np.inf):
    """Estimates and forecasts TOBIT TETS general univariate models.

    ``TETSforecast`` is a function for modelling and forecasting univariate
    time series with TOBIT ExponenTial Smoothing (TETS) time series models.
    It sets up the model with a number of control variables that govern the
    way the rest of functions in the package will work. It also estimates the
    model parameters by Maximum Likelihood and forecasts the data.

{censored} It is estimated then with ``ETSestim``.

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    See Also
    --------
    TETS, TETSvalidate, TETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import TETSforecast, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = TETSforecast(y)
    >>> m1 = TETSforecast(y, model="A?A")
    """
    if h is None:
        ss = s if s is not None else ts_data(y, "TETSforecast").frequency
        if ss is not None:
            h = max(2 * ss, 6)
    m1 = TETSsetup(y, u, model, s, h, criterion, forIntervals, bootstrap, nSimul, verbose,
                   alphaL, betaL, gammaL, phiL, p0, Ymin, Ymax)
    if isinstance(m1, TETS):
        m1 = TETSestim(m1)
    else:
        m1 = ETSestim(m1)
    if m1.verbose:
        print(" ".join(m1.table), end="")
    return m1


_doc(TETSforecast, "max(2 * s, 6)")


def _limits(m):
    # m$Ymin, m$Ymax (NULL in an ETS object from ETSsetup)
    return tuple(None if getattr(m, f, None) is None else _values(getattr(m, f))
                 for f in ("Ymin", "Ymax"))


def _tets_call(m, command):
    """TETSc for a TETS object; ETSc for an ETS one (inherits(m, "ETS") in R)."""
    if isinstance(m, TETS):
        return _ets_call(m, command, "TETSc", _limits(m))
    return _ets_call(m, command)


def TETSestim(m):
    """Estimates and forecasts TOBIT TETS models.

    ``TETSestim`` estimates and forecasts a time series using a TOBIT TETS
    model.

    Parameters
    ----------
    m : TETS
        an object of type ``TETS`` created with ``TETSsetup`` or
        ``TETSforecast``.

    Returns
    -------
    TETS
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``p``: Estimated parameters
        - ``yFor``: Forecasted values of output
        - ``yForV``: Variance of forecasted values of output
        - ``ySimul``: Bootstrap simulations for forecasting distribution
          evaluation

    See Also
    --------
    TETS, TETSforecast, TETSvalidate, TETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import TETSsetup, TETSestim, load_data
    >>> m1 = TETSsetup(np.log(load_data("gdp")))
    >>> m1 = TETSestim(m1)
    """
    m = copy.deepcopy(m)
    output, d = _ets_call(m, "estimate", "TETSc", _limits(m))
    return _forecast_fields(m, output, d)


def TETSvalidate(m):
    """Shows a table of estimation and diagnostics results for TOBIT TETS
    models.

    An ``ETS`` object (``TETSsetup`` returns one when the data are not
    censored) is estimated as an ETS model, as in R.

    Parameters
    ----------
    m : TETS
        an object of type ``TETS`` created with ``TETSsetup`` or
        ``TETSforecast``.

    Returns
    -------
    TETS
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``table``: Estimation and validation table (``print(m)`` prints
          it)
        - ``comp``: Estimated components

    See Also
    --------
    TETS, TETSforecast, TETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import TETSforecast, TETSvalidate, load_data
    >>> m1 = TETSforecast(np.log(load_data("gdp")))
    >>> m1 = TETSvalidate(m1)
    """
    m = copy.deepcopy(m)
    output, d = _tets_call(m, "validate")
    m.comp = _components(output, d)
    m.table = list(output["table"])
    return _forecast_fields(m, output, d)


def TETScomponents(m):
    """Estimates components of TOBIT TETS models.

    An ``ETS`` object (``TETSsetup`` returns one when the data are not
    censored) is estimated as an ETS model, as in R.

    Parameters
    ----------
    m : TETS
        an object of type ``TETS`` created with ``TETSsetup`` or
        ``TETSforecast``.

    Returns
    -------
    TETS
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``comp``: Estimated components in matrix form (a ``DataFrame`` with
          one column per component: Error, Fit, Level, Slope, Seasonal and
          the effects of the inputs)

    See Also
    --------
    TETS, TETSforecast, TETSvalidate

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import TETS, TETScomponents, load_data
    >>> m1 = TETS(np.log(load_data("gdp")))
    >>> m1 = TETScomponents(m1)
    """
    m = copy.deepcopy(m)
    output, d = _tets_call(m, "components")
    m.comp = _components(output, d)
    return m
