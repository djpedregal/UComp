"""UC models: UCmodel.R, UCestim.R, UCS3functions.R and getp0 (tools.R) of the
R package."""

import copy
import math
import warnings

import numpy as np
import pandas as pd

from . import _core
from ._errors import UCompError, UCompWarning
from ._stats import acf_na_pass, box_test
from ._ts import ts_data, ts_index

_NOT_VALID = "ERROR: Model is not valid!!"

# Fields that R adds to (hidden, compV) or removes from (u) the list: absent,
# they are NULL
_OPTIONAL = ("u", "hidden", "compV")


class LogLik(float):
    """Log-likelihood of a UComp object: a ``float`` with the attributes of the
    R ``logLik`` object, ``df`` (number of parameters minus one) and ``nobs``
    (number of observations)."""

    def __new__(cls, value, df, nobs):
        x = super().__new__(cls, value)
        x.df = df
        x.nobs = nobs
        return x

    def __repr__(self):
        return "'log Lik.' %.7g (df=%d)" % (float(self), self.df)

    __str__ = __repr__


class UComp:
    """Class of the Unobserved Components (UC) models of UComp.

    A ``UComp`` object holds a UC model: its inputs (the options of ``UC``)
    and the outputs of the functions that estimate, validate and decompose
    it. It is made by ``UC``, ``UCforecast`` or ``UCsetup`` (see :func:`UC`
    for its attributes, the fields of the R list), and the other functions of
    the UC family fill in its attributes. As in R, ``UC`` and ``UCforecast``
    remove ``u`` when it was not given, and ``UCcommand`` adds ``hidden`` and
    ``compV``: absent, they are ``None`` (``NULL`` in R).

    Standard methods applicable to UComp objects are ``print`` (``m`` at the
    prompt), ``summary``, ``plot``, ``fitted``, ``residuals``, ``logLik``,
    ``AIC``, ``BIC``, ``predict``, ``tsdiag``, and the function ``coef``:

    - ``print(m)``, ``m.summary()``: validate the model and print the
      estimation and validation table (``UCvalidate``; the model is
      estimated again, as in R)
    - ``m.plot()``: plot the components (``UCcomponents`` first, if needed)
    - ``m.fitted()``: fitted values of the output (``yFit``)
    - ``m.residuals()``: standardised innovations (``v``; ``UCfilter``
      first, if needed)
    - ``m.logLik()``: log-likelihood, with the attributes ``df`` and
      ``nobs``
    - ``m.AIC()``, ``m.BIC()``: information criteria (divided by the number
      of observations)
    - ``coef(m)``: estimated parameters (``p``; ``UCvalidate`` first, if
      needed). A function of the package, because ``m.coef`` is the field
      ``coef`` of R
    - ``m.predict(newdata=None, n_ahead=None, level=0.95)``: forecasts with
      prediction intervals
    - ``m.tsdiag(gof_lag=None)``: diagnostic plots

    See Also
    --------
    UC, UCforecast, UCsetup, UCvalidate, UCcomponents, UCfilter, UCsmooth,
    UCdisturb, coef

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UCforecast, coef, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = UCforecast(y, model="llt/equal/arma(0,0)")
    >>> p = coef(m1)
    >>> f1 = m1.predict()
    """

    def __getattr__(self, name):
        if name in _OPTIONAL:
            return None
        raise AttributeError("'UComp' object has no attribute '%s'" % name)

    def _check(self):
        if self.model == "error":
            raise UCompError(_NOT_VALID)

    def __repr__(self):
        # print.UComp: UCvalidate (estimating again) and its table
        self._check()
        x = UCvalidate(self, printScreen=False)
        return _table_text(x.table).rstrip("\n")

    __str__ = __repr__

    def summary(self):
        """Validates the model and prints the estimation and validation
        table (the same as ``print``)."""
        print(self)

    def plot(self):
        """Plots the components (estimating them first if they were not),
        one panel each, with the title "Time Series Decomposition".

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        self._check()
        x = self if np.size(self.comp) >= 2 else _quiet("components", self)
        comp = x.comp
        k = comp.shape[1]
        fig, axes = plt.subplots(k, 1, sharex=True, squeeze=False, figsize=(8, 1.5 * k + 1))
        t = comp.index.to_timestamp() if isinstance(comp.index, pd.PeriodIndex) \
            else comp.index
        for ax, name in zip(axes[:, 0], comp.columns):
            ax.plot(t, comp[name].to_numpy())
            ax.set_ylabel(name)
        axes[-1, 0].set_xlabel("Time")
        fig.suptitle("Time Series Decomposition")
        return fig

    def fitted(self):
        """Fitted output values (``yFit``).

        As in R, it stops with "object 'x' not found" when the object has no
        fitted values (an object of ``UCforecast`` or ``UCestim``): the R
        method refers to an object ``x`` that does not exist before it could
        run ``UCsmooth``.
        """
        self._check()
        if np.size(self.yFit) < 2:
            raise UCompError("object 'x' not found")
        return self.yFit

    def residuals(self):
        """Standardised innovations (``v``), running ``UCfilter`` first if
        the object has no fitted values."""
        self._check()
        x = self if np.size(self.yFit) >= 2 else _quiet("filter", self)
        return x.v

    def logLik(self):
        """Log-likelihood at the optimum: a ``LogLik`` (a ``float``) with the
        attributes ``df`` (number of parameters minus one) and ``nobs``
        (number of observations)."""
        self._check()
        return LogLik(_vector(self.criteria)[0], np.size(self.p) - 1, np.size(self.y))

    def AIC(self):
        """Akaike information criterion: AIC = -2 (ln(L) - k) / n, where
        ln(L) is the log-likelihood at the optimum, k is the number of
        parameters plus non-stationary states and n is the number of
        observations. Mind that this formulation differs from the usual
        definition that does not divide by n."""
        self._check()
        return float(_vector(self.criteria)[1])

    def BIC(self):
        """Bayesian (Schwarz) information criterion: BIC = (-2 ln(L) +
        k ln(n)) / n, with the same notation as ``AIC``. Mind that this
        formulation differs from the usual definition that does not divide
        by n."""
        self._check()
        return float(_vector(self.criteria)[2])

    def predict(self, newdata=None, n_ahead=None, level=0.95):
        """Forecasts with prediction intervals.

        Parameters
        ----------
        newdata : pandas.Series or array_like, optional
            new data for the output (it replaces ``y``).
        n_ahead : int or array_like, optional
            the forecast horizon (a number) or the inputs with their future
            values (a matrix). ``n.ahead`` in R.
        level : float, default 0.95
            confidence level of the intervals (Student t with the number of
            observations of ``y`` minus the number of parameters as degrees
            of freedom).

        Returns
        -------
        pandas.DataFrame
            columns ``frcst``, ``lower`` and ``upper``, with the dates after
            the end of the output.
        """
        from scipy.stats import t as student
        self._check()
        obj = copy.deepcopy(self)
        dof = np.size(obj.y) - np.size(obj.p)
        cnst = student.ppf(level + (1 - level) / 2, dof) if dof > 0 else np.nan
        if newdata is not None:
            obj.y = ts_data(newdata, "predict").y
        if n_ahead is not None and np.ndim(n_ahead) <= 1:
            obj.h = n_ahead
        if n_ahead is not None and np.ndim(n_ahead) > 1:
            obj.u = n_ahead
        m = _quiet("filter", obj)
        pred = _vector(m.yFit)[-m.h:]
        predS = np.sqrt(_vector(m.yFitV)[-m.h:])
        out = np.column_stack([pred, pred - cnst * predS, pred + cnst * predS])
        d = ts_data(obj.y)
        index = ts_index(d, d.n, out.shape[0]) if d.index is not None else None
        return pd.DataFrame(out, index=index, columns=["frcst", "lower", "upper"])

    def tsdiag(self, gof_lag=None):
        """Diagnostic plots of the innovations, as ``tsdiag`` of R for an
        ARIMA model: the standardised residuals, their autocorrelation
        function and the p values of the Ljung-Box statistic for lags 1 to
        ``gof_lag`` (default 10). ``gof.lag`` in R.

        As in R, it stops with "argument is of length zero" when the object
        has no ``u`` (objects of ``UC`` and ``UCforecast`` without inputs).

        Returns
        -------
        matplotlib.figure.Figure
        """
        self._check()
        obj = self if np.size(self.v) >= 2 else _quiet("filter", self)
        if obj.u is None:
            raise UCompError("argument is of length zero")
        return _tsdiag_plot(obj.v, 10 if gof_lag is None else int(gof_lag))


# ---- helpers ----------------------------------------------------------------------

def _vector(x):
    return np.asarray(x, dtype=float).ravel()


def _table_text(table):
    """cat(table) in R: the lines joined by spaces; NA if there is none."""
    if isinstance(table, (list, tuple)):
        return " ".join(table)
    return "NA"


def _cat(table):
    print(_table_text(table), end="")


def _strsplit(s):
    """strsplit(s, "/")[[1]] in R (a trailing empty string is dropped)."""
    parts = str(s).split("/")
    if parts and parts[-1] == "":
        parts.pop()
    return parts


def _r_matrix(x, nr, nc):
    """matrix(x, nr, nc) in R: x by columns, recycled, with R's warnings."""
    x = np.asarray(x, dtype=float).ravel(order="F")
    n = x.size
    nrc = nr * nc
    if n > 1 and nrc % n != 0:
        if (n > nr and n % nr) or (n < nr and nr % n):
            warnings.warn("data length [%d] is not a sub-multiple or multiple of the number "
                          "of rows [%d]" % (n, nr), UCompWarning, stacklevel=4)
        elif (n > nc and n % nc) or (n < nc and nc % n):
            warnings.warn("data length [%d] is not a sub-multiple or multiple of the number "
                          "of columns [%d]" % (n, nc), UCompWarning, stacklevel=4)
    elif n > 1 and nrc == 0:
        warnings.warn("non-empty data for zero-extent matrix", UCompWarning, stacklevel=4)
    elif n > nrc:
        warnings.warn("data length differs from size of matrix: [%d != %d x %d]"
                      % (n, nr, nc), UCompWarning, stacklevel=4)
    if n == 0:
        return np.full((nr, nc), np.nan)
    return x[np.arange(nrc) % n].reshape((nr, nc), order="F")


def _ts_vector(x, d, first, name):
    """A vector result: a Series with the dates from observation first + 1 if
    y has dates (a ts in R), a numerical vector otherwise."""
    x = _vector(x)
    if d.index is None:
        return x
    return pd.Series(x, index=ts_index(d, first, x.size), name=name)


def _ts_matrix(x, d, first, names, name=None):
    """A matrix result: a DataFrame with columns ``names`` (and the dates if
    y has dates). Without names, as a ts of R without column names: one
    column is a Series called ``name``, several are "Series 1", "Series
    2", ...; without dates, a matrix."""
    x = np.asarray(x, dtype=float)
    dated = d.index is not None
    index = ts_index(d, first, x.shape[0]) if dated else None
    if names is None:
        if not dated:
            return x
        if x.shape[1] == 1 and name is not None:
            return pd.Series(x[:, 0], index=index, name=name)
        names = ["Series %d" % (i + 1) for i in range(x.shape[1])]
    names = list(names) + ["NA"] * (x.shape[1] - len(names))
    return pd.DataFrame(x, index=index, columns=names[:x.shape[1]])


def _input_matrix(u):
    if isinstance(u, (pd.DataFrame, pd.Series)):
        u = u.to_numpy(dtype=float, na_value=np.nan)
    return np.asarray(u, dtype=float)


def _longest_run(ok):
    n = run = 0
    for i in ok:
        run = run + 1 if i else 0
        n = max(n, run)
    return n


def _quiet(command, sys):
    """The verbs of R: verbose off, UCcommand on a copy, verbose restored."""
    sys = copy.deepcopy(sys)
    verbose = sys.verbose
    sys.verbose = False
    sys = _uc_command(command, sys)
    sys.verbose = verbose
    return sys


# ---- UCsetup, UCforecast, UC -------------------------------------------------------

_UC_PARAMS = """\
    y : pandas.Series or array_like
        a time series to forecast (it may be either a numerical vector or a
        ``Series`` with a ``PeriodIndex`` or a regular ``DatetimeIndex``).
        This is the only input required. If a vector, the additional input
        ``periods`` should be supplied compulsorily (see below).
    u : array_like, optional
        a matrix of external regressors included only in the observation
        equation (one per row or per column; a vector is one input). If the
        output wanted to be forecast, matrix ``u`` should contain future
        values for inputs.
    model : str, default "?/none/?/?"
        the model to estimate. It is a single string indicating the type of
        model for each component. It allows two formats
        "trend/seasonal/irregular" or "trend/cycle/seasonal/irregular". The
        possibilities available for each component are:

        - Trend: ? / none / rw / irw / llt / dt / td;
        - Seasonal: ? / none / equal / different;
        - Irregular: ? / none / arma(0, 0) / arma(p, q) - with p and q
          integer positive orders;
        - Cycles: ? / none / combination of positive or negative numbers.
          Positive numbers fix the period of the cycle while negative values
          estimate the period taking as initial condition the absolute value
          of the period supplied. Several cycles with positive or negative
          values are possible and if a question mark is included, the model
          test for the existence of the cycles specified. The following are
          valid examples with different meanings: 48, 48?, -48, -48?, 48+60,
          -48+60, -48-60, 48-60, 48+60?, -48+60?, -48-60?, 48-60?.
    h : int, default 24
        forecast horizon. If the model includes inputs h is not used, the
        length of u is used instead.
    lambda_ : float or None, default 1
        Box-Cox transformation lambda, None for automatic estimation.
        ``lambda`` in R.
    outlier : float, default 9999
        critical level of outlier tests. If NA it does not carry out any
        outlier detection (default). A positive value indicates the critical
        minimum t test for outlier detection in any model during
        identification. Three types of outliers are identified, namely
        Additive Outliers (AO), Level Shifts (LS) and Slope Change (SC).
    tTest : bool, default False
        augmented Dickey Fuller test for unit roots used in stepwise
        algorithm. The number of models to search for is reduced, depending
        on the result of this test.
    criterion : str, default "aic"
        information criterion for identification ("aic", "bic" or "aicc").
    periods : array_like, optional
        vector of fundamental period and harmonics required. Default (NA in
        R): from the frequency of the dates of ``y``.
    verbose : bool, default False
        intermediate results shown about progress of estimation.
    stepwise : bool, default False
        stepwise identification procedure.
    p0 : array_like, default -9999.9
        initial parameter vector for optimisation search.
    arma : bool, default False
        check for arma models for irregular components.
    TVP : array_like, optional
        vector of zeros and ones to indicate TVP parameters.
    trendOptions : str, default "none/rw/llt/dt"
        trend models to select amongst (e.g., "rw/llt").
    seasonalOptions : str, default "none/equal/different"
        seasonal models to select amongst (e.g., "none/different").
    irregularOptions : str, default "none/arma(0,0)"
        irregular models to select amongst (e.g., "none/arma(0,1)")."""

_UC_VALUE = """\
    UComp
        An object of class ``UComp``. Its attributes are all the inputs and
        the outputs listed below (the fields of the R list). All the
        functions in this package fill in part of the attributes of any
        ``UComp`` object as specified in what follows (``UC`` fills in all of
        them at once):

        After running ``UCforecast`` or ``UCestim``:

        - ``p``: Estimated parameters (a ``Series`` with their names)
        - ``yFor``: Forecasted values of output
        - ``yForV``: Variance of forecasted values of output
        - ``criteria``: Value of criteria for estimated model

        After running ``UCvalidate``:

        - ``table``: Estimation and validation table (a list of lines)
        - ``v``: Estimated innovations (white noise in correctly specified
          models)
        - ``covp``: Covariance matrix of parameters (a ``DataFrame``)
        - ``coef``: Estimated coefficients

        After running ``UCcomponents``:

        - ``comp``: Estimated components in matrix form (a ``DataFrame``)
        - ``compV``: Estimated components variance in matrix form

        After running ``UCfilter``, ``UCsmooth`` or ``UCdisturb``:

        - ``yFit``: Fitted values of output
        - ``yFitV``: Variance of fitted values of output
        - ``a``: State estimates (a ``DataFrame``)
        - ``P``: Variance of state estimates (diagonal of covariance
          matrices)

        After running ``UCdisturb``:

        - ``eta``: State perturbations estimates
        - ``eps``: Observed perturbations estimates

        The fields not computed are NaN (NA in R). If ``y`` has dates, the
        results are ``Series`` and ``DataFrame`` with dates (the forecasts,
        after the end of ``y``; the states and components, from the first
        observation); otherwise they are numerical vectors and matrices, as
        in R."""


def _doc(f):
    f.__doc__ = f.__doc__.format(params=_UC_PARAMS, value=_UC_VALUE)
    return f


def _uc_setup(y, u, model, h, lambda_, outlier, tTest, criterion, periods, verbose,
              stepwise, p0, arma, TVP, trendOptions, seasonalOptions, irregularOptions):
    d = ts_data(y, "UCsetup")
    dated = d.index is not None
    # Converting u vector to matrix
    if u is not None:
        u = _input_matrix(u)
        if u.ndim <= 1:
            u = u.reshape(1, -1) if u.size > 0 else None
        if u is not None and u.shape[0] > u.shape[1]:
            u = u.T
    if TVP is None and u is not None:
        TVP = np.zeros(u.shape[0])
    if TVP is None and u is None:
        TVP = -9999.9
    if u is None:
        u = np.zeros((1, 2))
    if lambda_ is None:
        lambda_ = 9999.9
    freq = d.frequency if dated else 1
    seas = freq if freq is not None else 1
    na = periods is None or bool(np.any(np.isnan(np.asarray(periods, dtype=float))))
    if dated and na and freq is None:
        raise UCompError("The frequency of y cannot be deduced from its dates: supply periods!!")
    if dated and na and freq > 1:
        seas = freq
        periods = seas / np.arange(1, math.floor(seas / 2) + 1)
    elif dated and na:
        periods = 1
        seas = 1
    elif not dated and na:
        raise UCompError('Input "periods" should be supplied!!')
    periods = _vector(periods)
    rhos = np.ones(periods.size)
    # Estimation starts at the first run of 2 * length(periods) + 3 consecutive observations
    nRun = 2 * periods.size + 3
    if _longest_run(~np.isnan(d.values)) < nRun:
        raise UCompError("Error: Not enough consecutive data to estimate model: at least %d "
                         "observations in a row without missing values are needed!!" % nRun)
    out = UComp()
    fields = dict(y=d.y, u=u, model=str(model), h=h, lambda_=lambda_, arma=bool(arma),
                  outlier=-abs(outlier), tTest=bool(tTest), criterion=str(criterion),
                  periods=periods, rhos=rhos, verbose=bool(verbose), stepwise=bool(stepwise),
                  p0=p0, criteria=np.nan, TVP=TVP, trendOptions=str(trendOptions),
                  seasonalOptions=str(seasonalOptions), irregularOptions=str(irregularOptions),
                  seas=seas)
    for k, v in fields.items():
        setattr(out, k, v)
    for k in ("comp", "compPlus", "compMinus", "coef", "p", "covp", "v", "yFit", "yFor",
              "yFitV", "yForV", "a", "P", "eta", "eps"):
        setattr(out, k, np.nan)
    out.estimOk = "Not estimated"
    out.table = np.nan
    return out


@_doc
def UCsetup(y, u=None, model="?/none/?/?", h=24, lambda_=1, outlier=9999, tTest=False,
            criterion="aic", periods=None, verbose=False, stepwise=False, p0=-9999.9,
            arma=False, TVP=None, trendOptions="none/rw/llt/dt",
            seasonalOptions="none/equal/different", irregularOptions="none/arma(0,0)"):
    """Sets up UC general univariate models.

    Creates a ``UComp`` object with the options given, without estimating
    it. See :func:`UC` for details.

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    See Also
    --------
    UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents,
    UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UCsetup, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = UCsetup(y)
    >>> m1 = UCsetup(y, outlier=4)
    >>> m1 = UCsetup(y, model="llt/equal/arma(0,0)")
    >>> m1 = UCsetup(y, model="?/?/?/?")
    >>> m1 = UCsetup(y, model="llt/?/equal/?", outlier=4)
    """
    return _uc_setup(y, u, model, h, lambda_, outlier, tTest, criterion, periods, verbose,
                     stepwise, p0, arma, TVP, trendOptions, seasonalOptions, irregularOptions)


@_doc
def UCforecast(y, u=None, model="?/none/?/?", h=24, lambda_=1, outlier=9999, tTest=False,
               criterion="aic", periods=None, verbose=False, stepwise=False, p0=-9999.9,
               arma=False, TVP=None, trendOptions="none/rw/llt/dt",
               seasonalOptions="none/equal/different", irregularOptions="none/arma(0,0)"):
    """Estimates and forecasts UC general univariate models.

    ``UCforecast`` is a function for modelling and forecasting univariate
    time series according to Unobserved Components models (UC). It sets up
    the model with a number of control variables that govern the way the
    rest of functions in the package work. It also estimates the model
    parameters by Maximum Likelihood and forecasts the data. Standard
    methods applicable to UComp objects are print, summary, plot, fitted,
    residuals, logLik, AIC, BIC, coef, predict, tsdiag (see :class:`UComp`).

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    See Also
    --------
    UC, UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents, UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UCforecast, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = UCforecast(y)
    >>> m1 = UCforecast(y, model="llt/equal/arma(0,0)")
    """
    m = _uc_setup(y, u, model, h, lambda_, outlier, tTest, criterion, periods, verbose,
                  stepwise, p0, arma, TVP, trendOptions, seasonalOptions, irregularOptions)
    m = UCestim(m)
    if u is None:
        _remove_u(m)
    return m


@_doc
def UC(y, u=None, model="?/none/?/?", h=24, lambda_=1, outlier=9999, tTest=False,
       criterion="aic", periods=None, verbose=False, stepwise=False, p0=-9999.9, arma=False,
       TVP=None, trendOptions="none/rw/llt/dt", seasonalOptions="none/equal/different",
       irregularOptions="none/arma(0,0)"):
    """Runs all relevant functions for UC modelling.

    ``UC`` is a function for modelling and forecasting univariate time
    series according to Unobserved Components models (UC). It sets up the
    model with a number of control variables that govern the way the rest of
    functions in the package work. It also estimates the model parameters by
    Maximum Likelihood, forecasts the data, performs smoothing, estimates
    model disturbances, estimates components and shows statistical
    diagnostics. Standard methods applicable to UComp objects are print,
    summary, plot, fitted, residuals, logLik, AIC, BIC, coef, predict,
    tsdiag (see :class:`UComp`).

    The estimation runs in compiled code: Ctrl-C does not stop it.

    Parameters
    ----------
{params}

    Returns
    -------
{value}

    See Also
    --------
    UCforecast, UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents, UChp,
    UComp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UC, load_data
    >>> y = np.log(load_data("airpas"))
    >>> m1 = UC(y)
    >>> m1 = UC(y, model="llt/different/arma(0,0)")
    """
    m = _uc_setup(y, u, model, h, lambda_, outlier, tTest, criterion, periods, verbose,
                  stepwise, p0, arma, TVP, trendOptions, seasonalOptions, irregularOptions)
    m = _uc_command("all", m)
    if u is None:
        _remove_u(m)
    if verbose:
        _cat(m.table)
    return m


def _remove_u(m):
    # m$u = NULL in R: the field disappears
    m.__dict__.pop("u", None)


# ---- UCcommand ---------------------------------------------------------------------

def _uc_command(command, sys):
    """UCcommand of R, on sys itself (the callers pass a copy)."""
    isnullu = sys.u is None
    if isnullu:
        sys.u = np.zeros((1, 2))
    if sys.model == "error":
        raise UCompError("ERROR: Model not specified or estimation failed!!\n")
    d = ts_data(sys.y, "UCcommand")
    dated = d.index is not None
    y = d.values
    seas = d.frequency if dated else None
    u = _input_matrix(sys.u)
    if np.any(_vector(sys.rhos) < 0):
        if np.any(_vector(sys.rhos) == 1):
            sys.periods = np.ones(1)
            sys.rhos = np.ones(1)
        else:
            sys.periods = seas / np.arange(1, math.floor(seas / 2) + 1)
            sys.rhos = np.ones(sys.periods.size)
    p0 = sys.p0
    if isinstance(p0, pd.Series):
        p0 = p0.to_numpy(dtype=float)
    output = _core.UCompC(command, y, u, sys.model, sys.h, sys.lambda_, sys.outlier,
                          sys.tTest, sys.criterion, _vector(sys.periods), _vector(sys.rhos),
                          sys.verbose, sys.stepwise, np.asarray(p0, dtype=float), sys.arma,
                          np.asarray(sys.TVP, dtype=float), sys.seas, sys.trendOptions,
                          sys.seasonalOptions, sys.irregularOptions)
    if output["model"] == "error":
        sys.model = "error"
        return sys
    if np.size(output["yFor"]) > 0:
        sys.yFor = _ts_vector(output["yFor"], d, d.n, "yFor")
        sys.yForV = _ts_vector(output["yForV"], d, d.n, "yForV")
    sys.model = output["model"]
    sys.h = output["h"]
    if sys.hidden is None:
        sys.hidden = {}
    sys.hidden["estimOk"] = output["estimOk"]
    sys.criteria = _vector(output["criteria"])
    sys.lambda_ = output["lambda"]
    sys.periods = _vector(output["periods"])
    sys.rhos = _vector(output["rhos"])
    parNames = list(output["parNames"])
    p = _vector(output["p"])
    sys.p = pd.Series(p, index=parNames[:p.size], name="p")
    nNan = int(np.argmax(~np.isnan(y))) if dated else 0
    if command in ("validate", "all"):
        sys.table = list(output["table"])
        sys.v = _vector(output["v"])
        k = np.shape(output["covp"])[0]
        sys.covp = pd.DataFrame(np.asarray(output["covp"], dtype=float),
                                index=parNames[:k], columns=parNames[:k])
        coef = _vector(output["coef"])
        sys.coef = pd.Series(coef, index=parNames[:coef.size], name="coef")
    if command in ("components", "all"):
        m = int(output["m"])
        n = np.size(output["comp"]) // m
        comp = _r_matrix(output["comp"], m, n).T
        compV = _r_matrix(output["compV"], m, n).T
        names1 = _strsplit(output["compNames"])[:comp.shape[1]]
        sys.comp = _ts_matrix(comp, d, nNan, names1)
        sys.compV = _ts_matrix(compV, d, nNan, names1)
    if command in ("filter", "smooth", "disturb", "all"):
        m, n = np.shape(output["a"])
        if command == "disturb":
            n = y.size
            if dated:
                mEta = np.size(output["eta"]) // n
                sys.eta = _ts_matrix(_r_matrix(output["eta"], mEta, n).T, d, nNan, None, "eta")
                sys.eps = _ts_matrix(_r_matrix(output["eps"], 1, n).T, d, nNan, None, "eps")
            else:
                sys.eta = _r_matrix(output["eta"], m, n).T
                sys.eps = _r_matrix(output["eps"], 1, n).T
        else:
            a = _r_matrix(output["a"], m, n).T
            P = _r_matrix(output["P"], m, n).T
            names1 = _strsplit(output["stateNames"])
            if a.shape[1] >= len(names1):
                a = a[:, :len(names1)]
                P = P[:, :len(names1)]
            else:
                names1 = None
            sys.a = _ts_matrix(a, d, nNan, names1)
            sys.P = _ts_matrix(P, d, nNan, names1)
            sys.yFit = _ts_vector(output["yFit"], d, nNan, "yFit")
            sys.yFitV = _ts_vector(output["yFitV"], d, nNan, "yFitV")
            v = _vector(output["v"])
            sys.v = _ts_vector(v, d, nNan + y.size - v.size, "v")
    if isnullu:
        _remove_u(sys)
    return sys


def UCcommand(command, sys):
    """Auxiliary function for UC modelling.

    Runs ``command`` on the ``UComp`` object ``sys`` (created with ``UC``,
    ``UCforecast`` or ``UCsetup``) and fills in the appropriate attributes.
    ``command`` is "forecast", "validate", "filter", "smooth", "disturb",
    "components" or "all". The model is estimated (identified, if it has
    any "?") every time. ``UCestim``, ``UCvalidate``, ``UCcomponents``,
    ``UCfilter``, ``UCsmooth``, ``UCdisturb`` and ``UC`` call it.

    Parameters
    ----------
    command : str
        the command to run.
    sys : UComp
        an object of type ``UComp``.

    Returns
    -------
    UComp
        A copy of the input object with the appropriate fields filled in.

    See Also
    --------
    UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCcomponents, UCdisturb

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UCsetup, UCcommand, load_data
    >>> m1 = UCsetup(np.log(load_data("gdp")), model="llt/equal/arma(0,0)")
    >>> m1 = UCcommand("forecast", m1)
    """
    return _uc_command(str(command), copy.deepcopy(sys))


# ---- the verbs ---------------------------------------------------------------------

def UCestim(sys):
    """Estimates and forecasts UC models.

    Estimates and forecasts a time series using a UC model. The optimization
    method is a BFGS quasi-Newton algorithm with a backtracking line search
    using Armijo conditions. Parameter names in output table are the
    following:

    - Damping: Damping factor for DT trend.
    - Level: Variance of level disturbance.
    - Slope: Variance of slope disturbance.
    - Rho(#): Damping factor of cycle #.
    - Period(#): Estimated period of cycle #.
    - Var(#): Variance of cycle #.
    - Seas(#): Seasonal harmonic with period #.
    - Irregular: Variance of irregular component.
    - AR(#): AR parameter of lag #.
    - MA(#): MA parameter of lag #.
    - AO#: Additive outlier in observation #.
    - LS#: Level shift outlier in observation #.
    - SC#: Slope change outlier in observation #.
    - Beta(#): Beta parameter of input #.
    - Cnst: Constant.

    Standard methods applicable to UComp objects are print, summary, plot,
    fitted, residuals, logLik, AIC, BIC, coef, predict, tsdiag (see
    :class:`UComp`).

    Parameters
    ----------
    sys : UComp
        an object of type ``UComp`` created with ``UC`` or ``UCsetup``.

    Returns
    -------
    UComp
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``p``: Estimated transformed parameters
        - ``yFor``: Forecast values of output
        - ``yForV``: Forecasted values variance
        - ``criteria``: Value of criteria for estimated model

    See Also
    --------
    UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents,
    UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UCsetup, UCestim, load_data
    >>> m1 = UCsetup(np.log(load_data("airpas")))
    >>> m1 = UCestim(m1)
    """
    return _uc_command("forecast", copy.deepcopy(sys))


def UCvalidate(sys, printScreen=True):
    """Shows a table of estimation and diagnostics results for UC models.

    Estimates the model, prints the table of estimation and validation
    results (if ``printScreen``) and stores it in ``table``. Equivalent to
    ``print`` or ``summary``.

    The table shows information in four sections: Firstly, information about
    the model estimated, the relevant periods of the seasonal component
    included, and further information about convergence. Secondly,
    parameters with their names are provided, the asymptotic standard
    errors, the ratio of the two, and the gradient at the optimum. One
    asterisk indicates concentrated-out parameters and two asterisks signals
    parameters constrained during estimation. Thirdly, information criteria
    and the value of the log-likelihood. Finally, diagnostic statistics
    about innovations, namely, the Ljung-Box Q test of absense of
    autocorrelation statistic for several lags, the Jarque-Bera gaussianity
    test, and a standard ratio of variances test.

    Parameters
    ----------
    sys : UComp
        an object of type ``UComp`` created with ``UC``.
    printScreen : bool, default True
        print to screen or just return output table.

    Returns
    -------
    UComp
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``table``: Estimation and validation table

    See Also
    --------
    UC, UCforecast, UCfilter, UCsmooth, UCdisturb, UCcomponents, UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UC, UCvalidate, load_data
    >>> m1 = UC(np.log(load_data("gdp")))
    >>> m1 = UCvalidate(m1)
    """
    sys = _quiet("validate", sys)
    if printScreen:
        _cat(sys.table)
    return sys


def UCcomponents(sys):
    """Estimates unobserved components of UC models.

    Estimates the model and its components. Standard methods applicable to
    UComp objects are print, summary, plot, fitted, residuals, logLik, AIC,
    BIC, coef, predict, tsdiag (see :class:`UComp`).

    Parameters
    ----------
    sys : UComp
        an object of type ``UComp`` created with ``UC`` or ``UCforecast``.

    Returns
    -------
    UComp
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``comp``: Estimated components in matrix form (a ``DataFrame``,
          one column per component)
        - ``compV``: Estimated components variance in matrix form

    See Also
    --------
    UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCdisturb, UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UC, UCcomponents, load_data
    >>> m1 = UC(np.log(load_data("airpas")))
    >>> m1 = UCcomponents(m1)
    """
    return _quiet("components", sys)


def UCfilter(sys):
    """Runs the Kalman Filter for UC models.

    Estimates the model and runs the Kalman Filter. Standard methods
    applicable to UComp objects are print, summary, plot, fitted, residuals,
    logLik, AIC, BIC, coef, predict, tsdiag (see :class:`UComp`).

    Parameters
    ----------
    sys : UComp
        an object of type ``UComp`` created with ``UC``.

    Returns
    -------
    UComp
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``yFit``: Fitted values of output
        - ``yFitV``: Variance of fitted values of output
        - ``a``: State estimates
        - ``P``: Variance of state estimates (diagonal of covariance
          matrices)

    See Also
    --------
    UC, UCforecast, UCvalidate, UCsmooth, UCdisturb, UCcomponents, UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UC, UCfilter, load_data
    >>> m1 = UC(np.log(load_data("airpas")))
    >>> m1 = UCfilter(m1)
    """
    return _quiet("filter", sys)


def UCsmooth(sys):
    """Runs the Fixed Interval Smoother for UC models.

    Estimates the model and runs the Fixed Interval Smoother. Standard
    methods applicable to UComp objects are print, summary, plot, fitted,
    residuals, logLik, AIC, BIC, coef, predict, tsdiag (see :class:`UComp`).

    Parameters
    ----------
    sys : UComp
        an object of type ``UComp`` created with ``UC``.

    Returns
    -------
    UComp
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``yFit``: Fitted values of output
        - ``yFitV``: Variance of fitted values of output
        - ``a``: State estimates
        - ``P``: Variance of state estimates (diagonal of covariance
          matrices)

    See Also
    --------
    UC, UCforecast, UCvalidate, UCfilter, UCdisturb, UCcomponents, UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UC, UCsmooth, load_data
    >>> m1 = UC(np.log(load_data("airpas")))
    >>> m1 = UCsmooth(m1)
    """
    return _quiet("smooth", sys)


def UCdisturb(sys):
    """Runs the Disturbance Smoother for UC models.

    Estimates the model and runs the Disturbance Smoother. Standard methods
    applicable to UComp objects are print, summary, plot, fitted, residuals,
    logLik, AIC, BIC, coef, predict, tsdiag (see :class:`UComp`).

    As in R, with a numerical vector (no dates) ``eta`` has as many columns
    as states, the disturbances recycled, with R's warning (``UCompWarning``).

    Parameters
    ----------
    sys : UComp
        an object of type ``UComp`` created with ``UC``.

    Returns
    -------
    UComp
        A copy of the input object with the appropriate fields filled in, in
        particular:

        - ``eta``: State perturbations estimates
        - ``eps``: Observed perturbations estimates

    See Also
    --------
    UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCcomponents, UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UC, UCdisturb, load_data
    >>> m1 = UC(np.log(load_data("airpas")))
    >>> m1 = UCdisturb(m1)
    """
    return _quiet("disturb", sys)


# ---- UChp, getp0, coef ---------------------------------------------------------------

def UChp(y, lambda_=1600):
    """Hodrick-Prescott filter estimation.

    Estimates the cycle of the time series ``y`` as ``y`` minus the trend of
    an integrated random walk model ("irw/none/arma(0,0)").

    As in R, ``lambda_`` is not used: the R function stores it where the
    core does not read it, so the variances of the model are estimated by
    Maximum Likelihood whatever ``lambda_`` is.

    Parameters
    ----------
    y : pandas.Series
        a time series with dates.
    lambda_ : float, default 1600
        smoothing constant. ``lambda`` in R.

    Returns
    -------
    pandas.Series
        The cycle estimation, with the dates of ``y`` (from its first
        observation).

    See Also
    --------
    UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCcomponents, UCdisturb

    Examples
    --------
    >>> from UComp import UChp, load_data
    >>> cycle = UChp(load_data("USgdp"))
    """
    m = UCsetup(y, model="irw/none/arma(0,0)")
    m.hidden = {"truePar": np.array([math.log(1 / lambda_) / 2, 0])}
    m = UCcomponents(m)
    trend = m.comp.iloc[:, 0]
    yy = m.y
    if isinstance(yy, pd.Series):
        # y - trend of two ts in R: their common times
        idx = yy.index.intersection(trend.index)
        return yy.loc[idx] - trend.loc[idx]
    return yy - trend.to_numpy()[:yy.size]


def getp0(y, model="llt/equal/arma(0,0)", periods=None):
    """Get initial conditions for parameters of a UComp object.

    Provides initial parameters of a given model for the time series. They
    may be changed arbitrarily by the user to include as an input ``p0`` to
    ``UC`` or ``UCforecast`` functions. There is no guarantee that the model
    will converge and selecting initial conditions should be used with care.

    As in R, it stops with "'names' attribute [k] must be the same length as
    the vector [1]" for any model with more than one parameter: the R
    function returns the ``p0`` of the object, the input ``p0`` (-9999.9,
    one value), which ``UCcommand`` does not update, named after the k
    estimated parameters.

    Parameters
    ----------
    y : pandas.Series or array_like
        a time series to forecast.
    model : str, default "llt/equal/arma(0,0)"
        any valid UComp model without any ?.
    periods : array_like, optional
        vector of fundamental period and harmonics required (see ``UC``).

    Returns
    -------
    pandas.Series
        A set of parameters p0 of an object of class ``UComp``, with their
        names, to use as input to ``UC``, ``UCforecast``.

    See Also
    --------
    UC, UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents, UChp

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import getp0, UCompError, load_data
    >>> y = np.log(load_data("airpas"))
    >>> try:
    ...     p0 = getp0(y, model="llt/equal/arma(0,0)")
    ... except UCompError as err:
    ...     print(err)
    'names' attribute [4] must be the same length as the vector [1]
    """
    if model == "error":
        raise UCompError(_NOT_VALID)
    if "?" in model:
        raise UCompError("UComp ERROR: Model should not contain any '?'!!!")
    sys = UCsetup(y, model=model, periods=periods, verbose=False)
    sys = UCestim(sys)
    p0 = _vector(sys.p0)
    p1 = coef(sys)
    if p1.size > p0.size:
        raise UCompError("'names' attribute [%d] must be the same length as the vector [%d]"
                         % (p1.size, p0.size))
    names = list(p1.index) + ["NA"] * (p0.size - p1.size)
    return pd.Series(p0, index=names, name="p0")


def coef(object):
    """Extracts model coefficients of a UComp object.

    Returns the estimated parameters of the ``UComp`` object (its attribute
    ``p``, with their names), validating the model first if it was not
    (``UCvalidate`` without printing).

    It is ``coef`` of UComp objects in R. In Python it is a function, not a
    method of the class ``UComp``, because the class keeps the attribute
    ``coef`` (the field ``coef`` of R).

    Parameters
    ----------
    object : UComp
        an object of class ``UComp`` created with ``UC``, ``UCforecast``...

    Returns
    -------
    pandas.Series
        Estimated coefficients of a UC model.

    See Also
    --------
    UC, UComp, UCforecast, UCvalidate

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import UCforecast, coef, load_data
    >>> m1 = UCforecast(np.log(load_data("airpas")), model="llt/equal/arma(0,0)")
    >>> p = coef(m1)
    """
    if not isinstance(object, UComp):
        raise UCompError("coef: an object of class UComp is needed!!")
    object._check()
    if np.size(object.table) < 2:
        object = UCvalidate(object, printScreen=False)
    return object.p


# ---- tsdiag ------------------------------------------------------------------------

def _tsdiag_plot(v, gof_lag):
    import matplotlib.pyplot as plt
    if isinstance(v, pd.Series):
        x = v.to_numpy(dtype=float)
        idx = v.index
        t = idx.to_timestamp() if isinstance(idx, pd.PeriodIndex) else np.asarray(idx)
        freq = ts_data(v).frequency or 1
    else:
        x = _vector(v)
        t = np.arange(1, x.size + 1)
        freq = 1
    fig, axes = plt.subplots(3, 1, figsize=(8, 9))
    ax = axes[0]
    ax.vlines(t, 0, x, colors="k")
    ax.axhline(0, color="k")
    ax.set_title("Standardized Residuals")
    r, lags, n = acf_na_pass(x)
    ax = axes[1]
    ax.vlines(lags / freq, 0, r, colors="k")
    clim = 1.959963984540054 / math.sqrt(n)
    ax.axhline(0, color="k")
    ax.axhline(clim, color="b", linestyle="--")
    ax.axhline(-clim, color="b", linestyle="--")
    ax.set_xlabel("Lag")
    ax.set_ylabel("ACF")
    ax.set_title("ACF of Residuals")
    pval = [box_test(x, i)[1] for i in range(1, gof_lag + 1)]
    ax = axes[2]
    ax.plot(np.arange(1, gof_lag + 1), pval, "o", color="k")
    ax.set_ylim(0, 1)
    ax.axhline(0.05, color="b", linestyle="--")
    ax.set_xlabel("lag")
    ax.set_ylabel("p value")
    ax.set_title("p values for Ljung-Box statistic")
    fig.tight_layout()
    return fig
