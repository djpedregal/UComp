"""The tools of UComp: Box-Cox (box.cox, inv.box.cox and invBoxCox of
R/tools.R and R/ETSS3functions.R), Accuracy, slide, slideAux and plotSlide,
and the diagnostic tools (tests, tsDisplay, sumStats, gaussTest, ident,
plotBar, plotAcfPacf, cusum, varTest), translated from R/tools.R.

What R takes from its stats package (Shapiro-Wilk, density, Ljung-Box,
var.test) and the formatting of print() are in _stats.py. The plots are
matplotlib figures; their objects carry a ``gid`` ("bars", "band",
"seasonal", "histogram", "density", "normal", "qq", "qqline", "cusum",
"cusumsq", "series") so that their data can be read back.
"""

import math
import warnings

import numpy as np
import pandas as pd

from ._errors import UCompError
from ._ets import ETS
from ._stats import (box_test, density_r, format_pval, quantile7, r_format, r_power,
                     r_print, r_round, shapiro_wilk, var_test)
from ._ts import _months, ts_data
from ._uc import UComp

# ---- Box-Cox ------------------------------------------------------------------------

def _numeric(x):
    """x as a float ndarray, or as it is if it is a pandas object (the
    operations keep its index)."""
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x.astype(float)
    return np.asarray(x, dtype=float)


def _copy(x):
    return x.copy() if hasattr(x, "copy") else x


def box_cox(x, lambda_):
    """Runs Box-Cox transform of a time series.

    ``log(x)`` if ``|lambda_| < 1e-4``, ``x`` if ``lambda_`` is between
    0.99 and 1.01, and ``(x ** lambda_ - 1) / lambda_`` otherwise (NaN for
    negative values, as in R). It is ``box.cox`` of R.

    Parameters
    ----------
    x : array_like, pandas.Series or pandas.DataFrame
        time series (pandas objects keep their index).
    lambda_ : float
        lambda parameter for Box-Cox transform. ``lambda`` in R.

    Returns
    -------
    Box-Cox transformed time series, of the type of ``x`` (an ndarray if it
    is a list).

    See Also
    --------
    inv_box_cox, invBoxCox, auxInvBoxCox, UC, UCforecast, UCvalidate,
    UCfilter, UCsmooth, UCdisturb, UCcomponents

    Examples
    --------
    >>> from UComp import box_cox, load_data
    >>> z = box_cox(load_data("airpas"), 0.5)
    """
    x = _numeric(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        if abs(lambda_) < 1e-4:
            return np.log(x)
        if 0.99 < lambda_ < 1.01:
            return _copy(x)
        return (r_power(x, lambda_) - 1) / lambda_


def inv_box_cox(x, lambda_):
    """Runs inverse of Box-Cox transform of a time series.

    ``exp(x)`` if ``|lambda_| < 1e-4``, ``x`` if ``lambda_`` is between 0.99
    and 1.01, and ``(x * lambda_ + 1) ** (1 / lambda_)`` otherwise. It is
    ``inv.box.cox`` of R.

    Parameters
    ----------
    x : array_like, pandas.Series or pandas.DataFrame
        transformed time series.
    lambda_ : float
        lambda parameter used for Box-Cox transform. ``lambda`` in R.

    Returns
    -------
    Inverse Box-Cox transformed time series, of the type of ``x``.

    See Also
    --------
    box_cox, invBoxCox, auxInvBoxCox, UC, UCforecast, UCvalidate,
    UCfilter, UCsmooth, UCdisturb, UCcomponents

    Examples
    --------
    >>> from UComp import box_cox, inv_box_cox, load_data
    >>> y = inv_box_cox(box_cox(load_data("airpas"), 0.5), 0.5)
    """
    x = _numeric(x)
    with np.errstate(over="ignore", invalid="ignore"):
        if abs(lambda_) < 1e-4:
            return np.exp(x)
        if 0.99 < lambda_ < 1.01:
            return _copy(x)
        return r_power(x * lambda_ + 1, 1 / lambda_)


def auxInvBoxCox(y, lambda_):
    """Inverse of Box-Cox transformation.

    ``exp(y)`` if ``|lambda_| < 0.02``, ``y`` if ``lambda_ > 0.98``, and
    ``(y * lambda_ + 1) ** (1 / lambda_)`` otherwise (other limits than
    ``inv_box_cox``, as in R).

    Parameters
    ----------
    y : array_like, pandas.Series or pandas.DataFrame
        matrix, array or vector.
    lambda_ : float
        lambda parameter of Box-Cox transformation. ``lambda`` in R.

    Returns
    -------
    Inverse of Box-Cox heteroskedasticity transformation, of the type of
    ``y``.

    See Also
    --------
    invBoxCox, inv_box_cox, box_cox

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import auxInvBoxCox
    >>> x = auxInvBoxCox(np.log([10, 20, 30]), 0)
    """
    y = _numeric(y)
    with np.errstate(over="ignore", invalid="ignore"):
        if abs(lambda_) < 0.02:
            return np.exp(y)
        if lambda_ > 0.98:
            return _copy(y)
        return r_power(y * lambda_ + 1, 1 / lambda_)


def invBoxCox(y, yVar, lambda_, const=2):
    """Calculates inverse of Box-Cox transformation with confidence bands,
    calculated as ``const`` times the standard error.

    The bands are the inverses (``auxInvBoxCox``) of
    ``y - const * sqrt(yVar)`` and ``y + const * sqrt(yVar)``.

    Parameters
    ----------
    y : array_like, pandas.Series or pandas.DataFrame
        matrix, array or vector.
    yVar : array_like
        matrix, array or vector of variances of ``y``.
    lambda_ : float
        lambda parameter of Box-Cox transformation. ``lambda`` in R.
    const : float, default 2
        number of standard error for confidence band.

    Returns
    -------
    pandas.DataFrame or dict
        Inverse of Box-Cox heteroskedasticity transformation with confidence
        bands. As in R, for a vector ``y`` (a list or a one-dimensional
        ndarray) a DataFrame with the columns "y", "conf-" and "conf+"; for
        any other ``y`` (a Series, a matrix), a dict with the keys "y",
        "conf-" and "conf+" (a list in R).

    See Also
    --------
    auxInvBoxCox, inv_box_cox, box_cox

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import invBoxCox
    >>> out = invBoxCox(np.log([112, 118, 132, 129, 121]), np.repeat(0.01, 5), 0)
    """
    vector = isinstance(y, (list, tuple)) or (isinstance(y, np.ndarray) and y.ndim == 1)
    y = _numeric(y)
    sd = const * np.sqrt(np.asarray(yVar, dtype=float))
    if np.ndim(sd) > 0 and np.shape(sd) != np.shape(y):
        sd = sd.reshape(np.shape(y))
    if vector:
        return pd.DataFrame({"y": auxInvBoxCox(y, lambda_),
                             "conf-": auxInvBoxCox(y - sd, lambda_),
                             "conf+": auxInvBoxCox(y + sd, lambda_)})
    return {"y": auxInvBoxCox(y, lambda_), "conf-": auxInvBoxCox(y - sd, lambda_),
            "conf+": auxInvBoxCox(y + sd, lambda_)}


# ---- Accuracy -----------------------------------------------------------------------

def _size(x):
    """size() of R/tools.R: dim(x), or length(x) for a vector (a Series or a
    one-dimensional array)."""
    if isinstance(x, pd.Series):
        return (x.size,)
    return np.shape(np.asarray(x))


def _is_ts(x):
    return isinstance(x, (pd.Series, pd.DataFrame)) and isinstance(x.index, pd.PeriodIndex)


def _rtime(index):
    """time() of R for a PeriodIndex: year + (month - 1) / 12."""
    if _months(index.freq) is not None:
        t = index.to_timestamp()
        return np.asarray(t.year + (t.month - 1) / 12, dtype=float)
    return index.asi8.astype(float)


def _frequency(y):
    """frequency(y) of R: that of the dates of y, 1 without them."""
    if _is_ts(y):
        f = ts_data(y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y).frequency
        return f if f is not None else 1
    return 1


def _na_rm(collectFun, v):
    v = np.asarray(v, dtype=float).ravel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return collectFun(v[~np.isnan(v)])


def _col_means(x):
    # colMeans(x, na.rm = TRUE): one value per series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=0)


def Accuracy(py, y, stdpy=None, pval=95, s=None, collectFun=np.mean):
    """Accuracy for 1 time series y and several forecasting methods py and h
    steps ahead; py is h x nMethods x nSeries.

    With errors e = forecast - actual, the measures are:

    * Bias: mean of e.
    * MAE: mean of abs(e).
    * Bias+MAE: abs(Bias) + MAE.
    * RMSE: square root of the mean of e^2.
    * MASE: MAE divided by the in-sample MAE of the seasonal naive forecast
      (only when y is longer than the forecasting horizon).
    * RMSSE: RMSE divided by the in-sample RMSE of the seasonal naive
      forecast (only when y is longer than the forecasting horizon).

    When ``stdpy`` is given, the prediction intervals are
    ``py +/- z * stdpy``, with z the Gaussian quantile for a ``pval``
    percent interval, and with alpha = 1 - ``pval``/100:

    * Coverage: percentage of actual values inside the interval.
    * Range: mean width of the interval (upper - lower).
    * MIS: mean interval score, the mean of (upper - lower), plus
      2/alpha * (lower - y) when y < lower, plus 2/alpha * (y - upper) when
      y > upper.
    * Pinball_lower, Pinball_upper: mean pinball loss of the lower bound
      (quantile alpha/2) and of the upper bound (quantile 1 - alpha/2).

    Each measure is computed for every series (missing values left out) and
    then aggregated across series with ``collectFun``. The last h values of
    ``y`` are the actual values; if ``py`` and ``y`` both have dates, they
    are first cut to their common dates, as in R.

    Parameters
    ----------
    py : pandas.DataFrame or numpy.ndarray
        matrix of forecasts (h x nMethods x nForecasts): a DataFrame (one
        column per method, with dates or not) or a 2-D or 3-D array. A
        vector (a Series or a 1-D array) is an error, as in R.
    y : pandas.Series, pandas.DataFrame or array_like
        a matrix of actual values (n x nForecasts).
    stdpy : same type as py, optional
        standard deviations of the forecasts, of the same dimensions as
        ``py``. If None (the default), the interval measures (Coverage,
        Range, MIS and pinball losses) are not computed.
    pval : float, default 95
        nominal coverage of the prediction intervals, in percent.
    s : int, optional
        seasonal period, number of observations per year (default: the
        frequency of ``y``, 1 without dates).
    collectFun : callable, default numpy.mean
        aggregation function (``numpy.median``, etc.). Missing values are
        removed before calling it (``na.rm = TRUE`` in R).

    Returns
    -------
    pandas.DataFrame
        Table of accuracy results (one row per method, named as the columns
        of ``py`` if it is a DataFrame).

    See Also
    --------
    tests, sumStats, gaussTest, ident, cusum, varTest, slide, plotSlide,
    tsDisplay

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from UComp import Accuracy, load_data
    >>> y = load_data("airpas")
    >>> yt = y.iloc[:621]
    >>> py = pd.DataFrame({"snaive": np.tile(yt.iloc[-12:].to_numpy(), 2),
    ...                    "naive": np.repeat(yt.iloc[-1], 24)}, index=y.index[621:])
    >>> Accuracy(py, y, s=12)
    >>> stdpy = pd.DataFrame({"snaive": np.sqrt(np.arange(1, 25)) * 40,
    ...                       "naive": np.sqrt(np.arange(1, 25)) * 40}, index=py.index)
    >>> Accuracy(py, y, stdpy, pval=90)
    """
    intervals = stdpy is not None
    if intervals:
        if (not isinstance(pval, (int, float, np.number)) or isinstance(pval, bool)
                or np.isnan(pval) or pval <= 0 or pval >= 100):
            raise UCompError("Input 'pval' should be a number between 0 and 100!!!")
        if _size(stdpy) != _size(py):
            raise UCompError("Input 'stdpy' should have the same dimensions as 'py'!!!")
    methods = list(py.columns) if isinstance(py, pd.DataFrame) else None
    spy = len(_size(py))
    if s is None:
        s = _frequency(y)
    if _is_ts(py) and _is_ts(y):
        tpy = _rtime(py.index)
        ty = _rtime(y.index)
        if tpy.min() - ty.max() > 1e-5:
            raise UCompError("No errors to estimate, check dates!!!")
        if tpy.max() - ty.max() > 1e-5:
            # Cut forecasts
            k = int(np.argmin(np.abs(ty.max() - tpy))) + 1
            py = py.iloc[:k]
            if intervals:
                stdpy = stdpy.iloc[:k] if isinstance(stdpy, (pd.Series, pd.DataFrame)) \
                    else np.asarray(stdpy)[:k]
        if ty.max() - tpy.max() > 1e-5:
            # Cut time series
            k = int(np.argmin(np.abs(tpy.max() - ty))) + 1
            y = y.iloc[:k]
    if spy == 1:
        raise UCompError("Input 'py' should be: h x number of methods x number of series!!!")
    py = np.asarray(py, dtype=float)
    if intervals:
        stdpy = np.asarray(stdpy, dtype=float)
    if py.ndim == 2:
        py = py[:, :, None]
        if intervals:
            stdpy = stdpy[:, :, None]
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    h, ny, nSeries = py.shape
    n = y.shape[0]
    insample = False
    if n > h:
        insample = True
    elif n < h:
        raise UCompError("Insample data should be longer than forecasting horizon!!!")
    namesc = ["Bias", "MAE", "Bias+MAE", "RMSE"]
    if insample:
        namesc += ["MASE", "RMSSE"]
    if intervals:
        from scipy.stats import norm
        namesc += ["Coverage", "Range", "MIS", "Pinball_lower", "Pinball_upper"]
        alpha = 1 - pval / 100
        z = norm.ppf(1 - alpha / 2)
    out = np.full((ny, len(namesc)), np.nan)
    yh = y[n - h:, :].reshape(h, nSeries)
    if insample:
        s = int(s)
        fRW = y[s:n - h, :] - y[:n - h - s, :]

    def pinball(y, q, tau):
        # pinball loss of quantile q (probability tau) for actual values y
        return (y >= q) * tau * (y - q) + (y < q) * (1 - tau) * (q - y)

    with np.errstate(invalid="ignore"):
        for i in range(ny):
            f = py[:, i, :].reshape(h, nSeries)
            e = f - yh
            bias = _col_means(e)
            mae = _col_means(np.abs(e))
            rmse = np.sqrt(_col_means(e * e))
            aux = [bias, mae, np.abs(bias) + mae, rmse]
            if insample:
                aux += [mae / _col_means(np.abs(fRW)), rmse / np.sqrt(_col_means(fRW * fRW))]
            if intervals:
                sd = stdpy[:, i, :].reshape(h, nSeries)
                lower = f - z * sd
                upper = f + z * sd
                mis = upper - lower + 2 / alpha * ((lower - yh) * (yh < lower)
                                                   + (yh - upper) * (yh > upper))
                inside = ((yh >= lower) & (yh <= upper)).astype(float)
                inside[np.isnan(yh) | np.isnan(lower) | np.isnan(upper)] = np.nan
                aux += [100 * _col_means(inside), _col_means(upper - lower), _col_means(mis),
                        _col_means(pinball(yh, lower, alpha / 2)),
                        _col_means(pinball(yh, upper, 1 - alpha / 2))]
            out[i, :] = [_na_rm(collectFun, a) for a in aux]
    return pd.DataFrame(out, columns=namesc,
                        index=methods if methods is not None and len(methods) == ny else None)


# ---- slide, slideAux and plotSlide --------------------------------------------------

class SlideArray(np.ndarray):
    """The forecasts of slide: a numpy array (h x nOrigs x nMethods x
    nSeries) with the names of the methods in ``methods`` (the dimnames of
    the third dimension in R; None if forecFun does not give them)."""

    def __new__(cls, a, methods=None):
        obj = np.asarray(a).view(cls)
        obj.methods = methods
        return obj

    def __array_finalize__(self, obj):
        self.methods = getattr(obj, "methods", None)

    def __reduce__(self):
        base = super().__reduce__()
        return base[0], base[1], (base[2], self.methods)

    def __setstate__(self, state):
        super().__setstate__(state[0])
        self.methods = state[1]


def _works(fun, *args, **kwargs):
    try:
        fun(*args, **kwargs)
        return True
    except Exception:  # as tryCatch(..., error = function(e) NULL) in R
        return False


def _as_matrix(x):
    """as.matrix() of a forecast: a vector is a column; the columns of a
    DataFrame are the names of the methods."""
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=float), [str(c) for c in x.columns]
    x = np.asarray(x, dtype=float)
    if x.ndim < 2:
        x = x.reshape(-1, 1)
    return x, None


def _subset(x, start, end):
    """subset(x, start = start, end = end) of a series: observations start
    to end (from 1, both included)."""
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x.iloc[start - 1:end]
    return np.asarray(x)[start - 1:end]


def slideAux(y, orig, forecFun, h=12, step=1, output=True, graph=True, window=np.nan,
             parallel=False, isList=False, *args, **kwargs):
    """Auxiliary function run from slide (one time series).

    Runs the rolling forecasts of the series ``y[0]`` (``y`` is a list, with
    the series first). As in R, the forecasts of the first origin use the
    whole series, and the data of origin j + 1 end at observation
    ``orig + j`` (from ``orig - window + step`` with a window). ``output``,
    ``graph`` and ``parallel`` are not used.

    Parameters
    ----------
    y : list
        a list with the time series first (and, if ``isList``, the rest of
        the data for ``forecFun``).
    orig : int
        starting forecasting origin.
    forecFun : callable
        user function that implements forecasting methods.
    h : int, default 12
        forecasting horizon.
    step : int, default 1
        observations ahead to move the forecasting origin.
    output, graph : bool
        not used.
    window : float, default numpy.nan
        fixed window width in number of observations (NaN for non fixed).
    parallel : bool, default False
        not used.
    isList : bool, default False
        whether ``forecFun`` takes the list ``y`` (True) or the series
        (False).
    *args, **kwargs
        rest of inputs to ``forecFun``.

    Returns
    -------
    SlideArray
        Forecasts of dimensions (h x nOrigs x nMethods), with the names of
        the methods in its attribute ``methods``.

    See Also
    --------
    slide, plotSlide

    Examples
    --------
    >>> import numpy as np
    >>> from UComp import slideAux, load_data
    >>> forecFun = lambda y, h: np.repeat(y.mean(), h)
    >>> py = slideAux([load_data("airpas")], 600, forecFun, h=6)
    """
    n = len(y[0])
    if (n - h - orig) * step < 0:
        raise UCompError("wrong sign in 'by' argument")
    nOr = len(range(orig, n - h + 1, step))
    outi = forecFun(y if isList else y[0], h, *args, **kwargs)
    outi, names = _as_matrix(outi)
    nMethods = outi.shape[1]
    out = np.full((h, nOr, nMethods), np.nan)
    if outi.shape != (h, nMethods):
        raise UCompError("number of items to replace is not a multiple of replacement length")
    out[:, 0, :] = outi
    for j in range(1, nOr):
        if np.isnan(window):
            data = _subset(y[0], 1, orig + j)
        else:
            data = _subset(y[0], int(orig - window + step), orig + j)
        if isList:
            yj = list(y)
            yj[0] = data
            data = yj
        f, _ = _as_matrix(forecFun(data, h, *args, **kwargs))
        if f.size != h * nMethods:
            raise UCompError("number of items to replace is not a multiple of replacement length")
        out[:, j, :] = f.reshape(h, nMethods)
    return SlideArray(out, names)


def _slide_one(job):
    y, orig, forecFun, h, step, output, window, isList, args, kwargs = job
    return slideAux(y, orig, forecFun, h, step, output, False, window, False, isList,
                    *args, **kwargs)


def slide(y, orig, forecFun, *args, h=12, step=1, output=True, window=np.nan, parallel=False,
          **kwargs):
    """Rolling forecasting of a matrix of time series.

    Takes time series and runs forecasting methods implemented in function
    ``forecFun`` ``h`` steps ahead along the time series ``y``, starting at
    forecasting origin ``orig``, and moving ``step`` observations ahead.
    Forecasts may be run in parallel by setting ``parallel`` to True. A
    fixed window width may be specified with input ``window``. The output is
    of dimensions (h, nOrigs, nModels, nSeries).

    ``forecFun`` is called as ``forecFun(data, h, *args, **kwargs)`` and
    returns an h x nModels matrix of forecasts (an array, or a DataFrame
    whose column names are the names of the methods). ``data`` is the series
    up to the origin (a Series or an ndarray, as given), or, if ``y`` is a
    list of lists, the list of that series with the series up to the origin
    first (the type of input is detected by calling ``forecFun`` with both,
    as in R).

    As in R, the forecasts of the first origin use the whole series (not the
    data up to ``orig``), the data of the later origins end at ``orig + 1``,
    ``orig + 2``, ... whatever ``step`` is, and with ``window`` they start at
    ``orig - window + step``.

    Parameters
    ----------
    y : pandas.Series, pandas.DataFrame, array_like or list
        a vector, a matrix (one series per column; a DataFrame, one per
        column) or a list of time series (all of the same length), or a list
        of lists whose first element is the series.
    orig : int
        starting forecasting origin.
    forecFun : callable
        user function that implements forecasting methods. With
        ``parallel=True`` it must be picklable (defined at the top level of
        a module, not a lambda).
    *args, **kwargs
        rest of inputs to ``forecFun`` (``...`` in R).
    h : int, default 12
        forecasting horizon.
    step : int, default 1
        observations ahead to move the forecasting origin.
    output : bool, default True
        output True/False (not used, as in R).
    window : float, default numpy.nan
        fixed window width in number of observations (NaN for non fixed).
    parallel : bool, default False
        run the forecasts of several series in parallel (processes, one less
        than the number of processors, as in R).

    Returns
    -------
    SlideArray
        An array of forecasts of dimensions (horizon x nOrigs x nModels x
        nSeries): a numpy array with the names of the models in its
        attribute ``methods`` (the dimnames of the third dimension in R).

    See Also
    --------
    tests, sumStats, gaussTest, ident, cusum, varTest, plotSlide,
    Accuracy, tsDisplay

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from UComp import slide, load_data
    >>> def forecFun(y, h):
    ...     return pd.DataFrame({"mean": np.repeat(y.mean(), h),
    ...                          "naive": np.repeat(y.iloc[-1], h)})
    >>> py = slide(load_data("airpas"), 600, forecFun, h=6)
    >>> py.shape, py.methods
    """
    # Data preparation
    yisList = isinstance(y, (list, tuple))
    yisListList = yisList and isinstance(y[0], (list, tuple))
    if not yisList:
        if isinstance(y, pd.DataFrame):
            nSeries = y.shape[1]
            y = [[y.iloc[:, k]] for k in range(nSeries)]
        elif not isinstance(y, pd.Series) and np.ndim(y) == 2:
            y = np.asarray(y, dtype=float)
            nSeries = y.shape[1]
            y = [[y[:, k]] for k in range(nSeries)]
        else:
            nSeries = 1
            if not isinstance(y, pd.Series):
                y = np.asarray(y, dtype=float).ravel()
            y = [[y]]
    elif not yisListList:
        nSeries = len(y)
        y = [[x] for x in y]
    else:
        nSeries = len(y)
        y = [list(x) for x in y]
    # Kind of input of forecFun
    test1 = _works(forecFun, y[0], h, *args, **kwargs)
    test2 = _works(forecFun, y[0][0], h, *args, **kwargs)
    if test1 and not test2:
        isList = True
    elif not test1 and test2:
        isList = False
    else:
        isList = yisList
    # Running
    jobs = [(yk, orig, forecFun, h, step, output, window, isList, args, kwargs) for yk in y]
    if parallel and nSeries > 1:
        import os
        from concurrent.futures import ProcessPoolExecutor
        cores = max(1, (os.cpu_count() or 2) - 1)
        with ProcessPoolExecutor(max_workers=min(cores, nSeries)) as ex:
            listOut = list(ex.map(_slide_one, jobs))
    else:
        listOut = [_slide_one(job) for job in jobs]
    # Output array
    shape = listOut[0].shape
    out = np.full(shape + (nSeries,), np.nan)
    for i, o in enumerate(listOut):
        if o.shape != shape:
            raise UCompError("number of items to replace is not a multiple of replacement "
                             "length")
        out[:, :, :, i] = o
    return SlideArray(out, listOut[0].methods)


def _head(x, k):
    """subset(x, end = k): the first k observations of a series."""
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x.iloc[:k]
    return np.asarray(x)[:k]


def _column(x, k):
    """as.vector(x[, k]): the values of column k."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 2:
        x = x.reshape(-1, 1)
    return x[:, k]


def plotSlide(py1, y, orig, step=1, errorFun=None, collectFun=np.mean):
    """Plot summarised results from slide.

    Computes the forecasting errors of the output of ``slide`` with the
    function ``errorFun`` and plots them aggregated (mean by default) across
    origins and series, by horizon, one line per method (in a new figure,
    with the names of the methods of ``py1`` in the legend).

    ``errorFun`` is called as ``errorFun(f, actual)``, with ``f`` the h
    forecasts of one method at one origin and ``actual`` the series from its
    start to the end of the forecasts (``orig + (i - 1) * step + h`` for
    origin i): the series as given for one series, its values (an ndarray)
    for several. It returns h errors.

    Parameters
    ----------
    py1 : numpy.ndarray
        output from slide function.
    y : pandas.Series, pandas.DataFrame, array_like or list
        a vector, matrix or list of time series (the same used in slide
        call).
    orig : int
        starting forecasting origin (the same used in slide call).
    step : int, default 1
        observations ahead to move the forecasting origin (the same used in
        slide call).
    errorFun : callable
        user function to calculate error measures (required).
    collectFun : callable, default numpy.mean
        aggregation function (``numpy.median``, etc.). Missing values are
        removed before calling it.

    Returns
    -------
    numpy.ndarray
        An array of forecasting errors of dimensions (horizon x nOrigs x
        nModels x nSeries).

    See Also
    --------
    tests, sumStats, gaussTest, ident, cusum, varTest, slide,
    Accuracy, tsDisplay

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from UComp import slide, plotSlide, load_data
    >>> y = load_data("airpas")
    >>> def forecFun(y, h):
    ...     return pd.DataFrame({"mean": np.repeat(y.mean(), h),
    ...                          "naive": np.repeat(y.iloc[-1], h)})
    >>> py = slide(y, 600, forecFun, h=6)
    >>> errorFun = lambda f, y: f - np.asarray(y)[-len(f):]
    >>> e = plotSlide(py, y, 600, 1, errorFun)
    """
    import matplotlib.pyplot as plt
    if errorFun is None:
        raise UCompError('argument "errorFun" is missing, with no default')
    methods = getattr(py1, "methods", None)
    py = np.asarray(py1, dtype=float)
    if py.ndim == 3:
        py = py[:, :, :, None]
    h, nOrigs, nMethods, nSeries = py.shape
    outj = np.full((h, nOrigs, nMethods, nSeries), np.nan)
    # Converting list of lists to just a list of time series
    yisList = isinstance(y, (list, tuple))
    if yisList and isinstance(y[0], (list, tuple)):
        y = [x[0] for x in y]
    for i in range(nOrigs):
        last = orig + i * step + h
        actuali = [_head(serie, last) for serie in y] if yisList else _head(y, last)
        aux = py[:, i, :, :]
        if nSeries == 1:
            for j in range(nMethods):
                outj[:, i, j, 0] = errorFun(aux[:, j, 0], actuali)
        else:
            for k in range(nSeries):
                for j in range(nMethods):
                    auxx = np.asarray(actuali[k], dtype=float).ravel() if yisList \
                        else _column(actuali, k)
                    outj[:, i, j, k] = errorFun(aux[:, j, k], auxx)
    metrics = np.full((h, nMethods), np.nan)
    for m in range(nMethods):
        for j in range(h):
            metrics[j, m] = _na_rm(collectFun, outj[j, :, m, :])
    names = methods if methods is not None else ["Series %d" % (m + 1) for m in range(nMethods)]
    fig, ax = plt.subplots()
    for m in range(nMethods):
        ax.plot(np.arange(1, h + 1), metrics[:, m], label=names[m])
    ax.legend()
    ax.set_xlabel("Time")
    return outj


# ---- diagnostic tools ---------------------------------------------------------------

class _Diag:
    """The series of a diagnostic tool, as as.ts(y) in R: values x, times
    (dates, or 1, 2, ...), frequency (1 without dates or if unknown),
    whether y is a model, and length(y) and sum(is.na(y)) of R (for a model,
    the number of its fields and of those that are a single NA)."""


def _is_na(v):
    # is.na() of a field of a list: TRUE if it is a single NA
    if isinstance(v, (str, bytes, list, tuple, dict)) or v is None:
        return False
    try:
        return np.size(v) == 1 and bool(np.isnan(np.asarray(v, dtype=float)).all())
    except (TypeError, ValueError):
        return False


def _diag_series(y):
    d = _Diag()
    d.is_model = isinstance(y, (ETS, UComp))
    if d.is_model:
        fields = vars(y)
        d.length = len(fields)
        d.missing = sum(1 for v in fields.values() if _is_na(v))
        y = y.residuals()
    if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
        y = y.iloc[:, 0]
    d.frequency = 1
    try:
        if isinstance(y, pd.Series) and isinstance(y.index, (pd.PeriodIndex, pd.DatetimeIndex)):
            td = ts_data(y)
            d.x = np.asarray(td.values, dtype=float)
            d.time = td.index.to_timestamp()
            d.frequency = td.frequency if td.frequency is not None else 1
        else:
            if isinstance(y, (pd.Series, pd.DataFrame)):
                y = y.to_numpy(dtype=float)
            d.x = np.asarray(y, dtype=float).ravel(order="F")
            d.time = np.arange(1, d.x.size + 1)
    except (TypeError, ValueError):
        raise UCompError("Input y should be a numeric vector, a pandas Series or a "
                         "model!!") from None
    if not d.is_model:
        d.length = d.x.size
        d.missing = int(np.isnan(d.x).sum())
    return d


def _trim(d):
    """removeNaNs() of R: the values (and times) from the first to the last
    that are not missing."""
    ind = np.flatnonzero(~np.isnan(d.x))
    if ind.size == 0:
        raise UCompError("No data in y!!")
    return d.x[ind[0]:ind[-1] + 1], d.time[ind[0]:ind[-1] + 1]


_SUM_NAMES = ["Data points: ", "Missing: ", "Minimum: ", "1st quartile: ", "Mean: ",
              "P(Mean = 0): ", "Median: ", "3rd quartile:", "Maximum: ",
              "Interquartile range: ", "Range: ", "Satandard deviation: ", "Variance: ",
              "Skewness: ", "Kurtosis: "]


def _sum_stats_table(d, decimals):
    from scipy.stats import t
    x, _ = _trim(d)
    q25, q75 = quantile7(x, [0.25, 0.75])
    maxx = np.nanmax(x)
    minx = np.nanmin(x)
    meanx = np.nanmean(x)
    sdx = np.nanstd(x, ddof=1)
    ind = ~np.isnan(x)
    n = int(ind.sum())
    m1 = x[ind] - meanx
    m2 = np.sum(m1 ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        skewness = (np.sum(m1 ** 3) / n) / ((m2 / n) ** 1.5)
        kurtosis = (np.sum(m1 ** 4) / n) / ((m2 / n) ** 2) - 3
        pmean = 2 * t.cdf(-abs(meanx / (sdx / math.sqrt(n))), n - 1)
    aux = [d.length, d.missing, minx, q25, meanx, pmean, np.nanmedian(x), q75, maxx,
           q75 - q25, maxx - minx, sdx, sdx * sdx, skewness, kurtosis]
    return pd.DataFrame({"Serie 1": r_round(np.array(aux, dtype=float), decimals)},
                        index=_SUM_NAMES)


def sumStats(y, decimals=5):
    """Summary statistics of a matrix of variables.

    Position, dispersion, skewness, kurtosis, etc. Missing values at the
    start and at the end are left out (``removeNaNs`` in R).

    Parameters
    ----------
    y : pandas.Series, array_like or model
        a vector, matrix of time series, or a model (``ETS``, ``TETS`` or
        ``UComp`` object: its residuals). With a model, as in R, "Data
        points" and "Missing" are those of the object (its number of fields,
        and of fields that are a single NaN), not of its residuals.
    decimals : int, default 5
        number of decimals for table.

    Returns
    -------
    pandas.DataFrame
        Table of values: one column, "Serie 1", with the names of the
        statistics as index (as the row names in R, with their final
        space).

    See Also
    --------
    tests, gaussTest, ident, cusum, varTest, slide, plotSlide,
    Accuracy, tsDisplay

    Examples
    --------
    >>> from UComp import sumStats, load_data
    >>> s = sumStats(load_data("airpas"))
    """
    return _sum_stats_table(_diag_series(y), decimals)


def _ident_table(d, nCoef, nPar):
    nCoef = int(max(nCoef, d.frequency))
    x, _ = _trim(d)
    x = x - np.nanmean(x)
    n = x.size
    aux = np.zeros(nCoef + 1)
    for i in range(nCoef + 1):
        prod = x[:n - i] * x[i:]
        aux[i] = np.sum(prod[~np.isnan(prod)])
    aux = aux / aux[0]
    ACF = aux[1:]
    # PACF from ACF
    PACF = ACF.copy()
    fi = np.zeros(nCoef)
    fi[0] = ACF[0]
    for i in range(1, nCoef):
        fi[i] = (ACF[i] - np.sum(fi[:i] * ACF[:i][::-1])) / (1 - np.sum(fi * ACF[:nCoef]))
        PACF[i] = fi[i]
        fi[:i] = fi[:i] - fi[i] * fi[:i][::-1]
    BAND = 2 / math.sqrt(n)
    SIGa = np.where(ACF > BAND, "+", np.where(ACF < -BAND, "-", "."))
    SIGp = np.where(PACF > BAND, "+", np.where(PACF < -BAND, "-", "."))
    BOX = np.full(nCoef, np.nan)
    pval = BOX.copy()
    for i in range(1, nCoef + 1):
        BOX[i - 1], pval[i - 1] = box_test(x, i, nPar)
    out = pd.DataFrame({"SACF": r_round(ACF, 3), "sa": SIGa, "LB": r_round(BOX, 3),
                        "p.val": r_round(pval, 3), "SPACF": r_round(PACF, 3), "sp": SIGp},
                       index=pd.RangeIndex(1, nCoef + 1))
    return out, ACF, PACF, n


def ident(y, nCoef=None, nPar=0, runFromTests=False):
    """Autocorrelation functions of a time series.

    Plots (in a new figure) the sample autocorrelation (ACF) and partial
    autocorrelation (PACF) functions of ``y`` and returns them in a table
    with the Ljung-Box tests.

    Parameters
    ----------
    y : pandas.Series, array_like or model
        a vector or time series, or a model (``ETS``, ``TETS`` or ``UComp``
        object: its residuals).
    nCoef : int, optional
        number of autocorrelation coefficients to estimate (default
        ``min(37, floor(length(y) / 4))``; at least the frequency of ``y``).
    nPar : int, default 0
        number of parameters in a model if ``y`` is a residual (degrees of
        freedom of the Ljung-Box tests; with more parameters than lags the
        p value is NaN, with the warning of R).
    runFromTests : bool, default False
        internal check: True does not plot.

    Returns
    -------
    pandas.DataFrame
        A table with the ACF (SACF), its significance (sa: + or - outside
        the bands +-2/sqrt(n), . inside), the Ljung-Box statistic (LB) and
        its p value (p.val), the PACF (SPACF) and its significance (sp),
        rounded to 3 decimals, one row per lag.

    See Also
    --------
    tests, sumStats, gaussTest, cusum, varTest, slide, plotSlide,
    Accuracy, tsDisplay, plotAcfPacf, plotBar

    Examples
    --------
    >>> from UComp import ident, load_data
    >>> t = ident(load_data("airpas"))
    """
    d = _diag_series(y)
    if nCoef is None:
        nCoef = min(37, math.floor(d.length / 4))
    out, ACF, PACF, n = _ident_table(d, nCoef, nPar)
    if not runFromTests:
        plotAcfPacf(ACF, PACF, d.frequency, n)
    return out


def _draw_bar(ax, ACF, s, n, label):
    """The plot of plotBar in R: vertical lines at lags 1, 2, ... (gid
    "bars"), the bands +-2/sqrt(n) (gid "band", if n is not NaN) and the
    values at the lags multiple of s in red (gid "seasonal", zero at the
    other lags, as in R)."""
    ACF = np.asarray(ACF, dtype=float).ravel()
    ncoef = ACF.size
    lag = np.arange(1, ncoef + 1)
    ax.vlines(lag, 0, ACF, colors="k", gid="bars")
    ax.axhline(0, color="k")
    if n is not None and not np.isnan(n):
        band = 2 / math.sqrt(n)
        ax.axhline(band, linestyle="--", color="r", gid="band")
        ax.axhline(-band, linestyle="--", color="r", gid="band")
    if s > 1:
        ACFs = np.zeros(ncoef)
        k = np.arange(s, ncoef + 1, s, dtype=int)
        ACFs[k - 1] = ACF[k - 1]
        ax.vlines(lag, 0, ACFs, colors="r", gid="seasonal")
    ax.set_xlabel("lag")
    ax.set_ylabel(label)


def plotBar(ACF, s=1, n=np.nan, label="ACF"):
    """Plot variable in bars.

    Plots ``ACF`` as vertical bars at lags 1, 2, ... in the current axes.

    Parameters
    ----------
    ACF : array_like
        variable to plot.
    s : int, default 1
        seasonal period: the bars at its multiples are drawn again in red.
    n : float, default numpy.nan
        number of observations: confidence bands +-2/sqrt(n) (none if NaN).
    label : str, default "ACF"
        label for plot.

    Returns
    -------
    matplotlib.axes.Axes
        Handle of plot (the axes).

    See Also
    --------
    plotAcfPacf, ident, tsDisplay

    Examples
    --------
    >>> from UComp import ident, plotBar, load_data
    >>> y = load_data("airpas")
    >>> t = ident(y, runFromTests=True)
    >>> ax = plotBar(t.SACF, s=12, n=y.size)
    """
    import matplotlib.pyplot as plt
    ax = plt.gca()
    _draw_bar(ax, ACF, s, n, label)
    return ax


def plotAcfPacf(ACF, PACF, s=1, n=np.nan, runFromTest=False):
    """Plot of ACF and PACF.

    Plots ``ACF`` and ``PACF`` in bars, one above the other, in a new
    figure.

    Parameters
    ----------
    ACF : array_like
        variable to plot.
    PACF : array_like
        second variable to plot.
    s : int, default 1
        seasonal period.
    n : float, default numpy.nan
        number of observations, for the bands.
    runFromTest : bool, default False
        internal check variable: True does not plot.

    Returns
    -------
    matplotlib.figure.Figure
        The figure (None with ``runFromTest=True``).

    See Also
    --------
    plotBar, ident, tsDisplay

    Examples
    --------
    >>> from UComp import ident, plotAcfPacf, load_data
    >>> y = load_data("airpas")
    >>> t = ident(y, runFromTests=True)
    >>> fig = plotAcfPacf(t.SACF, t.SPACF, s=12, n=y.size)
    """
    import matplotlib.pyplot as plt
    if runFromTest:
        return None
    fig, axes = plt.subplots(2, 1)
    _draw_bar(axes[0], ACF, s, n, "ACF")
    _draw_bar(axes[1], PACF, s, n, "PACF")
    return fig


def _draw_gauss(ax1, ax2, x):
    """The two plots of gaussTest in R: the histogram (floor(sqrt(n)) bins
    as geom_histogram, the first one centred at the minimum), the kernel
    density (density() of R over the range of x) and the Gaussian density
    (101 points), and the normal QQ plot with the line through the
    quartiles (stat_qq and stat_qq_line)."""
    from scipy.stats import norm
    x = x[~np.isnan(x)]
    n = x.size
    bins = math.floor(math.sqrt(n))
    lo = x.min()
    hi = x.max()
    width = (hi - lo) / (bins - 1) if bins > 1 else hi - lo
    edges = lo - width / 2 + width * np.arange(bins + 1)
    ax1.hist(x, bins=edges, density=True, color=(0, 0.6, 0.97), edgecolor="k",
             gid="histogram")
    dx, dy = density_r(x, lo, hi, 512)
    ax1.fill_between(dx, dy, color=(0.97, 0.34, 0), alpha=0.6, linewidth=0)
    ax1.plot(dx, dy, "k", linewidth=1, gid="density")
    nx = np.linspace(lo, hi, 101)
    mu = x.mean()
    sd = x.std(ddof=1)
    ax1.plot(nx, np.exp(-0.5 * ((nx - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)), "k",
             gid="normal")
    ax1.set_xlabel("x")
    ax1.set_ylabel("density")
    a = 3 / 8 if n <= 10 else 1 / 2
    theo = norm.ppf((np.arange(1, n + 1) - a) / (n + 1 - 2 * a))
    smp = np.sort(x)
    ax2.plot(theo, smp, ".k", markersize=6, gid="qq")
    qx = norm.ppf([0.25, 0.75])
    qy = quantile7(smp, [0.25, 0.75])
    slope = (qy[1] - qy[0]) / (qx[1] - qx[0])
    intercept = qy[0] - slope * qx[0]
    lx = np.array([theo.min(), theo.max()])
    ax2.plot(lx, slope * lx + intercept, color=(0.55, 0, 0), linewidth=1, gid="qqline")
    ax2.set_xlabel("theoretical")
    ax2.set_ylabel("sample")


def gaussTest(y, runFromTests=False):
    """Gaussianity tests.

    Plots (in a new figure) the histogram of ``y`` with its kernel density
    and the Gaussian density, and its normal QQ plot. As in R, the
    Shapiro-Wilk test is always computed, so ``y`` needs between 3 and 5000
    values, not all identical.

    Parameters
    ----------
    y : pandas.Series, array_like or model
        a vector or time series, or a model (``ETS``, ``TETS`` or ``UComp``
        object: its residuals). Missing values are left out.
    runFromTests : bool, default False
        internal check: True does not plot and returns the Shapiro-Wilk
        test.

    Returns
    -------
    matplotlib.figure.Figure or dict
        The figure; with ``runFromTests=True``, a dict with the Shapiro-Wilk
        statistic ``W`` and its ``p_value`` (``shapiro.test`` in R).

    See Also
    --------
    tests, sumStats, ident, cusum, varTest, slide, plotSlide,
    Accuracy, tsDisplay

    Examples
    --------
    >>> from UComp import gaussTest, load_data
    >>> fig = gaussTest(load_data("airpas"))
    """
    import matplotlib.pyplot as plt
    d = _diag_series(y)
    x = d.x[~np.isnan(d.x)]
    W, p = shapiro_wilk(x)
    if runFromTests:
        return {"W": W, "p_value": p}
    fig, axes = plt.subplots(2, 1)
    _draw_gauss(axes[0], axes[1], x)
    return fig


def _cusum_data(d):
    """The lines of cusum in R: the CUSUM (cumulative sum of the
    standardized observations) and the CUSUMsq (cumulative sum of the
    squared deviations over their total), missing where the series is
    missing, and their bands."""
    x, _ = _trim(d)
    n = x.size
    mz = np.nanmean(x)
    stdz = np.nanstd(x, ddof=1)
    ok = ~np.isnan(x)
    zmi = x[ok] - mz
    c = {"cusum": np.full(n, np.nan), "cusumsq": np.full(n, np.nan)}
    c["cusum"][ok] = np.cumsum(zmi / stdz)
    c["cusumsq"][ok] = np.cumsum(zmi ** 2 / np.sum(zmi ** 2))
    t = np.arange(1, n + 1)
    c["cusumBand"] = 0.948 * math.sqrt(n) + 2 * 0.948 * t / math.sqrt(n)
    c["cusumsqBand"] = np.column_stack([-.32894 + t / n, .32894 + t / n])
    c["t"] = t
    return c


def _draw_cusum(ax1, ax2, c):
    t = c["t"]
    ax1.plot(t, c["cusum"], "k", gid="cusum")
    ax1.plot(t, c["cusumBand"], "--r", gid="band")
    ax1.plot(t, -c["cusumBand"], "--r", gid="band")
    ax1.plot(t, np.zeros(t.size), "r")
    ax1.set_ylabel("CUSUM")
    ax1.set_xlabel("Time")
    ax2.plot(t, c["cusumsq"], "k", gid="cusumsq")
    ax2.plot(t, c["cusumsqBand"], "--r", gid="band")
    ax2.plot(t, t / t.size, "r")
    ax2.set_ylabel("CUSUMsq")
    ax2.set_xlabel("Time")


def cusum(y, runFromTest=False):
    """Cusum and cusumsq tests.

    Plots (in a new figure) the CUSUM and CUSUMsq of ``y`` with their bands.

    Parameters
    ----------
    y : pandas.Series, array_like or model
        a vector or time series, or a model (``ETS``, ``TETS`` or ``UComp``
        object: its residuals). Missing values at the start and at the end
        are left out.
    runFromTest : bool, default False
        internal check variable: True does not plot.

    Returns
    -------
    matplotlib.figure.Figure or dict
        The figure; with ``runFromTest=True``, a dict with the lines:
        ``cusum``, ``cusumBand``, ``cusumsq``, ``cusumsqBand`` and the times
        ``t``.

    See Also
    --------
    tests, sumStats, gaussTest, ident, varTest, slide, plotSlide,
    Accuracy, tsDisplay

    Examples
    --------
    >>> from UComp import cusum, load_data
    >>> fig = cusum(load_data("airpas"))
    """
    import matplotlib.pyplot as plt
    c = _cusum_data(_diag_series(y))
    if runFromTest:
        return c
    fig, axes = plt.subplots(2, 1)
    _draw_cusum(axes[0], axes[1], c)
    return fig


def _var_test_table(d, parts):
    x, _ = _trim(d)
    n = x.size
    n1 = math.floor(n * parts)
    F, p = var_test(x[:n1], x[n - n1:])
    return pd.DataFrame({"Portion_of_data": ["%.15g" % r_round(parts, 5)],
                         "F_statistic": [r_round(F, 4)], "p.value": [r_round(p, 4)]},
                        index=[""])


def varTest(y, parts=1 / 3):
    """Ratio of variances test.

    F test of equal variances of the first and the last ``parts`` of the
    sample (``var.test`` in R).

    Parameters
    ----------
    y : pandas.Series, array_like or model
        a vector or time series, or a model (``ETS``, ``TETS`` or ``UComp``
        object: its residuals). Missing values at the start and at the end
        are left out.
    parts : float, default 1/3
        portion of sample to estimate variances.

    Returns
    -------
    pandas.DataFrame
        Table with test results (Portion_of_data, F_statistic, p.value).

    See Also
    --------
    tests, sumStats, gaussTest, ident, cusum, slide, plotSlide,
    Accuracy, tsDisplay

    Examples
    --------
    >>> from UComp import varTest, load_data
    >>> varTest(load_data("airpas"))
    """
    return _var_test_table(_diag_series(y), parts)


def tsDisplay(y, nCoef=25, nPar=0, s=np.nan):
    """Displays time series plot with autocorrelation functions.

    Plots ``y`` and, below, its ACF and PACF, in a new figure.

    Parameters
    ----------
    y : pandas.Series, array_like or model
        a vector or time series, or a model (``ETS``, ``TETS`` or ``UComp``
        object: its residuals).
    nCoef : int, default 25
        number of autocorrelation coefficients to estimate (at least the
        frequency of ``y``).
    nPar : int, default 0
        number of parameters in a model if ``y`` is a residual.
    s : float, default numpy.nan
        seasonal period, number of observations per year (not used, as in
        R: the frequency of ``y`` is used).

    Returns
    -------
    matplotlib.figure.Figure

    See Also
    --------
    tests, sumStats, gaussTest, ident, cusum, varTest, slide, plotSlide,
    Accuracy

    Examples
    --------
    >>> from UComp import tsDisplay, load_data
    >>> fig = tsDisplay(load_data("airpas"))
    """
    import matplotlib.pyplot as plt
    d = _diag_series(y)
    # as R: the rounded values of the table of ident, and the bands with the
    # length of the series (missing values at both ends included)
    LB, _, _, _ = _ident_table(d, nCoef, nPar)
    fig = plt.figure()
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(d.time, d.x, "k", gid="series")
    _draw_bar(fig.add_subplot(gs[1, 0]), LB["SACF"], d.frequency, d.x.size, "ACF")
    _draw_bar(fig.add_subplot(gs[1, 1]), LB["SPACF"], d.frequency, d.x.size, "PACF")
    return fig


def tests(y, parts=1 / 3, nCoef=None, nPar=0, s=None, avoid=16):
    """Tests on a time series.

    Multiple tests on a time series, including summary statistics,
    autocorrelation, Gaussianity and heteroskedasticity. Also plots, in a
    new figure, the series, its ACF and PACF, its histogram and QQ plot, and
    its CUSUM and CUSUMsq.

    Parameters
    ----------
    y : pandas.Series, array_like or model
        a vector or time series, or a model (``ETS``, ``TETS`` or ``UComp``
        object: its residuals, without the first ``avoid`` ones).
    parts : float, default 1/3
        proportion of sample to include in ratio of variances test.
    nCoef : int, optional
        number of autocorrelation coefficients to estimate (default
        ``min(25, length / 4)``).
    nPar : int, default 0
        number of parameters in a model if ``y`` is a residual.
    s : int, optional
        seasonal period, number of observations per year (default: the
        frequency of ``y``; with a model, that of its residuals).
    avoid : int, default 16
        number of observations to avoid at beginning of sample to eliminate
        initial effects (only with a model).

    Returns
    -------
    list of str
        Table with all test results: the lines printed by R, each one ending
        in a newline; ``print("".join(out))`` shows them (``cat(out)`` in R).

    See Also
    --------
    sumStats, gaussTest, ident, cusum, varTest, slide, plotSlide,
    Accuracy, tsDisplay

    Examples
    --------
    >>> from UComp import tests, load_data
    >>> out = tests(load_data("airpas"))
    >>> print("".join(out))
    """
    import matplotlib.pyplot as plt
    d = _diag_series(y)
    if d.is_model:
        d.x = d.x[avoid:]
        d.time = d.time[avoid:]
        d.length = d.x.size
        d.missing = int(np.isnan(d.x).sum())
        s = d.frequency
    elif s is None:
        s = d.frequency
    if nCoef is None:
        nCoef = min(25, d.x.size / 4)
    # Summary statistics
    st = _sum_stats_table(d, 5)
    sumS = r_print([st.iloc[:, 0].to_numpy()], ["Serie 1"], list(st.index))
    # Autocorrelation tests
    nCoef = max(math.floor(nCoef), 1)
    LB, _, _, _ = _ident_table(d, nCoef, nPar)
    LBs = r_print([LB[c].to_numpy() for c in LB.columns], list(LB.columns),
                  [str(i) for i in LB.index])
    # Gaussianity tests
    x = d.x[~np.isnan(d.x)]
    W, p = shapiro_wilk(x)
    pGs = ["", "\tShapiro-Wilk normality test", "", "data:  x",
           "W = " + r_format([W], 5)[0].strip() + ", p-value " + format_pval(p), ""]
    # Ratio of variance tests
    c = _cusum_data(d)
    vt = _var_test_table(d, parts)
    pVars = r_print([vt[k].to_numpy() for k in vt.columns], list(vt.columns), [""])
    out = (["Summary statistics:\n", "==================\n"] + sumS + ["\n",
           "Autocorrelation tests:\n", "=====================\n"] + LBs + ["\n",
           "Gaussianity tests:\n", "=================\n"] + pGs + ["\n",
           "Ratio of variance tests:\n", "=======================\n"] + pVars)
    out = [o if o.endswith("\n") else o + "\n" for o in out]
    # Plotting (as R: the rounded values of the table, and the bands with the
    # length of the series, missing values at both ends included)
    fig = plt.figure(figsize=(9, 11))
    gs = fig.add_gridspec(5, 2)
    ax = fig.add_subplot(gs[0:2, :])
    ax.plot(d.time, d.x, "k", gid="series")
    _draw_bar(fig.add_subplot(gs[2, 0]), LB["SACF"], s, d.x.size, "ACF")
    _draw_bar(fig.add_subplot(gs[2, 1]), LB["SPACF"], s, d.x.size, "PACF")
    _draw_gauss(fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[3, 1]), x)
    _draw_cusum(fig.add_subplot(gs[4, 0]), fig.add_subplot(gs[4, 1]), c)
    return out
