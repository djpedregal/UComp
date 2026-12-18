"""ETS models: ETSmodel.R, ETSestim.R, ETSvalidate.R, ETScomponents.R and the
methods of ETSS3functions.R of the R package."""

import copy

import numpy as np
import pandas as pd

from . import _core
from ._errors import UCompError
from ._ts import ts_data, ts_out

# Fields of an ETS object, in the order of the R list (lambda is lambda_ in
# Python, where lambda is a reserved word)
_FIELDS = ("y", "u", "model", "s", "h", "p0", "criterion", "lambda_", "armaIdent",
           "identAll", "forIntervals", "bootstrap", "nSimul", "verbose", "alphaL",
           "betaL", "gammaL", "phiL",
           # outputs
           "criteria", "yFor", "yForV", "comp", "ySimul", "table", "p", "truep", "v")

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

        - Error: ? / A / M
        - Trend: ? / N / A / Ad / M / Md
        - Seasonal: ? / N / A / M
    s : int, optional
        seasonal period of time series (1 for annual, 4 for quarterly, ...).
        Default: the frequency of the dates of ``y`` (12 monthly, 4
        quarterly, 1 annual), or 1 for a numerical vector.
    h : int, optional
        forecast horizon. If the model includes inputs h is not used, the
        length of u is used instead. Default: {h_default}.
    criterion : str, default "aicc"
        information criterion for identification ("aic", "bic" or "aicc").
    lambda_ : float or None, default 1
        Box-Cox lambda parameter (None: estimate). ``lambda`` in R.
    armaIdent : bool, default False
        check for arma models for error component.
    identAll : bool, default False
        run all models to identify the best one.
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
    alphaL : array_like, default (1e-8, 1 - 1e-8)
        constraints limits for alpha parameter.
    betaL : array_like, optional
        constraints limits for beta parameter. Default ``alphaL``.
    gammaL : array_like, optional
        constraints limits for gamma parameter. Default ``alphaL``.
    phiL : array_like, default (0.8, 0.98)
        constraints limits for phi parameter.
    p0 : array_like, default -99999 (none)
        initial values for parameter search (alpha, beta, phi, gamma; always
        four values) with constraints:

        - 0 < alpha < 1
        - 0 < beta < alpha
        - 0 < phi < 1
        - 0 < gamma < 1 - alpha"""

_VALUE = """\
    ETS
        An object of class ``ETS``. Its attributes are all the inputs and the
        outputs listed below (as the fields of the R list). All the functions
        in this package fill in part of the attributes of any ``ETS`` object
        as specified in what follows (``ETS`` fills in all of them at once).

        After running ``ETSforecast`` or ``ETSestim``:

        - ``p``: Estimated parameters
        - ``truep``: Estimated smoothing parameters (alpha, beta, phi,
          gamma) in their natural scale
        - ``criteria``: Values for estimation criteria (LogLik, AIC, BIC,
          AICc)
        - ``yFor``: Forecasted values of output
        - ``yForV``: Variance of forecasted values of output
        - ``ySimul``: Bootstrap simulations for forecasting distribution
          evaluation (one column per simulation)

        After running ``ETSvalidate``:

        - ``table``: Estimation and validation table (a list of lines;
          empty if not validated)
        - ``comp``: Estimated components in matrix form (a ``DataFrame``,
          one column per component)

        After running ``ETScomponents``:

        - ``comp``: Estimated components in matrix form

        ``ETS`` also sets ``v``, the first component (the innovations).

        ``yFor``, ``yForV``, ``ySimul``, ``comp`` and ``v`` have the dates
        that follow those of ``y`` (a ``PeriodIndex``) or, if ``y`` is a
        numerical vector, the times of R's ``as.ts(y)``: 1, 2, ... for ``y``
        and n + 1, n + 2, ... for the forecasts."""


def _doc(**parts):
    def deco(f):
        f.__doc__ = f.__doc__.format(params=_PARAMS.format(**parts), value=_VALUE)
        return f
    return deco


class ETS:
    """Runs all relevant functions for ETS modelling.

    ``ETS(y, ...)`` identifies, estimates, validates and forecasts an ETS
    (ExponenTial Smoothing) model for the time series ``y``: it does what the
    R function ``ETS`` does (``ETSsetup`` and ``ETSvalidate``). See
    :func:`ETSforecast` for details.

    The estimation runs in compiled code: Ctrl-C does not stop it.

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    Methods: ``summary()`` and ``print(m)`` (or ``m`` at the prompt) print
    the estimation and validation table; ``plot()`` plots the components;
    ``fitted()`` and ``residuals()`` give the fitted values and the
    residuals (innovations).

    See Also
    --------
    ETSforecast, ETSsetup, ETSestim, ETSvalidate, ETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import ETS, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = ETS(y)
    >>> m1 = ETS(y, model="MAM")
    """

    def __init__(self, y, u=None, model="???", s=None, h=None, criterion="aicc",
                 lambda_=1, armaIdent=False, identAll=False, forIntervals=False,
                 bootstrap=False, nSimul=5000, verbose=False, alphaL=(1e-8, 1 - 1e-8),
                 betaL=None, gammaL=None, phiL=(0.8, 0.98), p0=-99999):
        m1 = ETSsetup(y, u, model, s, h, criterion, lambda_, armaIdent, identAll,
                      forIntervals, bootstrap, nSimul, verbose, alphaL, betaL, gammaL,
                      phiL, p0)
        m1 = ETSvalidate(m1)
        m1.v = m1.comp.iloc[:, 0]
        if m1.verbose:
            print(" ".join(m1.table), end="")
        self.__dict__.update(m1.__dict__)

    # Validation and components of the class (TETS uses its own)
    def _validated(self):
        return ETSvalidate(self)

    def _components(self):
        return ETScomponents(self)

    def __repr__(self):
        # print.ETS: the table, validating the model first if it was not
        x = self if len(self.table) >= 3 else self._validated()
        return " ".join(x.table).rstrip("\n")

    __str__ = __repr__

    def summary(self):
        """Prints the estimation and validation table (``summary`` in R:
        the same as ``print``)."""
        print(self)

    def plot(self):
        """Plots the components (estimating them first if they were not),
        one panel each, with the title "Time Series Decomposition".

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        x = self if _has_comp(self) else self._components()
        comp = x.comp
        k = comp.shape[1]
        fig, axes = plt.subplots(k, 1, sharex=True, squeeze=False,
                                 figsize=(8, 1.5 * k + 1))
        t = comp.index.to_timestamp() if isinstance(comp.index, pd.PeriodIndex) \
            else comp.index
        for ax, name in zip(axes[:, 0], comp.columns):
            ax.plot(t, comp[name].to_numpy())
            ax.set_ylabel(name)
        axes[-1, 0].set_xlabel("Time")
        fig.suptitle("Time Series Decomposition")
        return fig

    def fitted(self):
        """Fitted output values (the component ``Fit``), estimating the
        components first if they were not.

        Returns
        -------
        pandas.Series
        """
        x = self if _has_comp(self) else self._components()
        return x.comp.iloc[:, 1]

    def residuals(self):
        """Residuals (innovations, the component ``Error``), estimating the
        components first if they were not.

        Returns
        -------
        pandas.Series
        """
        x = self if _has_comp(self) else self._components()
        return x.comp.iloc[:, 0]


ETS.__doc__ = ETS.__doc__.format(params=_PARAMS.format(h_default="2 * s"), value=_VALUE)


def _has_comp(m):
    # length(x$comp) >= 2 in R
    return m.comp is not None and np.size(m.comp) >= 2


def _limits(x):
    return np.asarray(x, dtype=float).ravel()


@_doc(h_default="2 * s")
def ETSsetup(y, u=None, model="???", s=None, h=None, criterion="aicc", lambda_=1,
             armaIdent=False, identAll=False, forIntervals=False, bootstrap=False,
             nSimul=5000, verbose=False, alphaL=(1e-8, 1 - 1e-8), betaL=None,
             gammaL=None, phiL=(0.8, 0.98), p0=-99999):
    """Sets up ETS general univariate models.

    Creates an ``ETS`` object with the options given, without estimating it.
    See :func:`ETSforecast` for details.

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    See Also
    --------
    ETS, ETSforecast, ETSvalidate, ETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import ETSsetup, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = ETSsetup(y)
    >>> m1 = ETSsetup(y, model="???")
    >>> m1 = ETSsetup(y, model="?AA")
    """
    d = ts_data(y, "ETSsetup")
    if s is None:
        if d.frequency is None:
            raise UCompError("The frequency of y cannot be deduced from its dates: supply s!!")
        s = d.frequency
    if h is None:
        h = 2 * s
    alphaL = _limits(alphaL)
    betaL = alphaL.copy() if betaL is None else _limits(betaL)
    gammaL = alphaL.copy() if gammaL is None else _limits(gammaL)
    phiL = _limits(phiL)
    if alphaL[0] >= alphaL[1]:
        raise UCompError("Wrong alpha limits!!")
    if betaL[0] >= betaL[1]:
        raise UCompError("Wrong beta limits!!")
    if gammaL[0] >= gammaL[1]:
        raise UCompError("Wrong gamma limits!!")
    if phiL[0] >= phiL[1]:
        raise UCompError("Wrong phi limits!!")
    if s > 24:
        raise UCompError("Data with period greater than 24 are not allowed!!")
    if lambda_ is None:
        lambda_ = 9999.9
    m = ETS.__new__(ETS)
    values = dict(y=d.y, u=u, model=str(model), s=s, h=h, p0=p0, criterion=str(criterion),
                  lambda_=lambda_, armaIdent=bool(armaIdent), identAll=bool(identAll),
                  forIntervals=bool(forIntervals), bootstrap=bool(bootstrap),
                  nSimul=nSimul, verbose=bool(verbose), alphaL=alphaL, betaL=betaL,
                  gammaL=gammaL, phiL=phiL, table=[])
    for f in _FIELDS:
        setattr(m, f, values.get(f))
    return m


@_doc(h_default="max(2 * s, 6)")
def ETSforecast(y, u=None, model="???", s=None, h=None, criterion="aicc", lambda_=1,
                armaIdent=False, identAll=False, forIntervals=False, bootstrap=False,
                nSimul=5000, verbose=False, alphaL=(1e-8, 1 - 1e-8), betaL=None,
                gammaL=None, phiL=(0.8, 0.98), p0=-99999):
    """Estimates and forecasts ETS general univariate models.

    ``ETSforecast`` is a function for modelling and forecasting univariate
    time series with ExponenTial Smoothing (ETS) time series models. It sets
    up the model with a number of control variables that govern the way the
    rest of functions in the package will work. It also estimates the model
    parameters by Maximum Likelihood and forecasts the data.

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    See Also
    --------
    ETS, ETSvalidate, ETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import ETSforecast, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = ETSforecast(y)
    >>> m1 = ETSforecast(y, model="A?A")
    """
    if h is None:
        ss = s if s is not None else ts_data(y, "ETSforecast").frequency
        if ss is not None:
            h = max(2 * ss, 6)
    m1 = ETSsetup(y, u, model, s, h, criterion, lambda_, armaIdent, identAll,
                  forIntervals, bootstrap, nSimul, verbose, alphaL, betaL, gammaL, phiL, p0)
    m1 = ETSestim(m1)
    if m1.verbose:
        print(" ".join(m1.table), end="")
    return m1


# ---- calls to the core ------------------------------------------------------------

def _input_matrix(u):
    """u as ETSestim passes it to ETSc: NULL stays NULL, a vector is a row,
    a matrix goes as it is (the core transposes it if it has more rows than
    columns)."""
    if u is None:
        return None
    if isinstance(u, (pd.DataFrame, pd.Series)):
        u = u.to_numpy(dtype=float, na_value=np.nan)
    u = np.asarray(u, dtype=float)
    if u.ndim <= 1:
        u = u.reshape(1, -1)
    return u


def _input_length(u):
    """size(u)[1] in R: the length of a vector, the rows of a matrix."""
    if u is None:
        return 0
    if isinstance(u, (pd.DataFrame, pd.Series)):
        return u.shape[0]
    u = np.asarray(u)
    return u.size if u.ndim <= 1 else u.shape[0]


def _ets_call(m, command, core="ETSc", extra=()):
    """Run a command of the ETS (or TETS) core as ETSestim, ETSvalidate and
    ETScomponents do in R; the errors of the core stop with its message."""
    d = ts_data(m.y)
    args = [command, d.values, _input_matrix(m.u), m.model, m.s, m.h, m.criterion,
            m.armaIdent, m.identAll, m.forIntervals, m.bootstrap, m.nSimul, m.verbose,
            m.lambda_, m.alphaL, m.betaL, m.gammaL, m.phiL,
            np.asarray(m.p0, dtype=float)]
    args.extend(extra)
    if m.bootstrap:
        args.append(int(np.random.randint(1, 2**31 - 1)))
    output = getattr(_core, core)(*args)
    if "errorExit" in output:
        raise UCompError(output["errorText"])
    return output, d


def _vector(x):
    return np.asarray(x, dtype=float).ravel()


def _forecast_fields(m, output, d):
    """Second half of ETSestim and ETSvalidate: model, lambda, parameters,
    forecasts (with the dates after the end of y) and criteria."""
    m.model = output["model"]
    m.lambda_ = output["lambda"]
    m.p = _vector(output["p"])
    m.truep = _vector(output["truep"])
    lu = _input_length(m.u)
    if lu > 0:
        m.h = lu - d.n
    if m.h > 0:
        m.yFor = ts_out(output["yFor"], d, d.n)
        m.yForV = ts_out(output["yForV"], d, d.n)
        if m.bootstrap:
            m.ySimul = ts_out(output["ySimul"], d, d.n, columns=True)
    m.criteria = _vector(output["criteria"])
    return m


def _components(output, d):
    return ts_out(output["comp"], d, 0, columns=output["compNames"].split("/"))


def ETSestim(m):
    """Estimates and forecasts ETS models.

    ``ETSestim`` estimates and forecasts a time series using an ETS model.

    Parameters
    ----------
    m : ETS
        an object of type ``ETS`` created with ``ETSsetup`` or
        ``ETSforecast``.

    Returns
    -------
    ETS
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``p``: Estimated parameters
        - ``yFor``: Forecasted values of output
        - ``yForV``: Variance of forecasted values of output
        - ``ySimul``: Bootstrap simulations for forecasting distribution
          evaluation

    See Also
    --------
    ETS, ETSforecast, ETSvalidate, ETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import ETSsetup, ETSestim, load_data
    >>> m1 = ETSsetup(np.log(load_data("gdp")))
    >>> m1 = ETSestim(m1)
    """
    m = copy.deepcopy(m)
    output, d = _ets_call(m, "estimate")
    return _forecast_fields(m, output, d)


def ETSvalidate(m):
    """Shows a table of estimation and diagnostics results for ETS models.

    Parameters
    ----------
    m : ETS
        an object of type ``ETS`` created with ``ETSsetup`` or
        ``ETSforecast``.

    Returns
    -------
    ETS
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``table``: Estimation and validation table (``print(m)`` prints
          it)
        - ``comp``: Estimated components

    See Also
    --------
    ETS, ETSforecast, ETScomponents

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import ETSforecast, ETSvalidate, load_data
    >>> m1 = ETSforecast(np.log(load_data("gdp")))
    >>> m1 = ETSvalidate(m1)
    """
    m = copy.deepcopy(m)
    output, d = _ets_call(m, "validate")
    m.comp = _components(output, d)
    m.table = list(output["table"])
    return _forecast_fields(m, output, d)


def ETScomponents(m):
    """Estimates components of ETS models.

    Parameters
    ----------
    m : ETS
        an object of type ``ETS`` created with ``ETSsetup`` or
        ``ETSforecast``.

    Returns
    -------
    ETS
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``comp``: Estimated components in matrix form (a ``DataFrame`` with
          one column per component: Error, Fit, Level, Slope, Seasonal and
          the effects of the inputs)

    See Also
    --------
    ETS, ETSforecast, ETSvalidate

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import ETS, ETScomponents, load_data
    >>> m1 = ETS(np.log(load_data("gdp")))
    >>> m1 = ETScomponents(m1)
    """
    m = copy.deepcopy(m)
    output, d = _ets_call(m, "components")
    m.comp = _components(output, d)
    return m
