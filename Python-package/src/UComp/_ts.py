"""Time series of UComp: what a ``ts`` object of R is in Python.

* A ``pandas.Series`` with a ``PeriodIndex`` is a ``ts``: its frequency is
  ``frequency()`` in R (12 monthly, 4 quarterly, 1 annual; 12 / k for a step
  of k months dividing 12). A regular ``DatetimeIndex`` is turned into a
  ``PeriodIndex``. A one-column ``DataFrame`` is taken as its column.
* Anything else (a numeric ``ndarray``, a list, a ``Series`` with another
  index) is a numeric vector, which R's ``as.ts()`` makes a ``ts`` of
  frequency 1 with times 1, 2, ...: the results get those times as an
  integer index.
"""

import numpy as np
import pandas as pd

from ._errors import UCompError


class TsData:
    """Values, index and frequency of a time series (see :func:`ts_data`)."""

    def __init__(self, y, values, index, frequency):
        self.y = y                  # the series as stored in the model
        self.values = values        # float ndarray (n,)
        self.n = values.size
        self.index = index          # PeriodIndex, or None (times 1, 2, ...)
        self.frequency = frequency  # observations per year, or None if unknown


def _months(freq):
    """Months in one step of a period frequency, or None."""
    off = pd.tseries.frequencies.to_offset(freq)
    if isinstance(off, (pd.offsets.MonthEnd, pd.offsets.MonthBegin)):
        return off.n
    if isinstance(off, (pd.offsets.QuarterEnd, pd.offsets.QuarterBegin)):
        return 3 * off.n
    if isinstance(off, (pd.offsets.YearEnd, pd.offsets.YearBegin)):
        return 12 * off.n
    return None


def _to_period(index, fun):
    """A regular DatetimeIndex as a PeriodIndex."""
    freq = index.freq
    if freq is None and index.size >= 3:
        freq = pd.infer_freq(index)
    if freq is None:
        raise UCompError("The dates of y must be regular!!")
    months = _months(freq)
    if months is not None:
        period = {1: "M", 3: "Q", 12: "Y"}.get(months, "%dM" % months)
        return index.to_period(period)
    try:
        return index.to_period(freq)
    except (ValueError, TypeError):
        raise UCompError("The dates of y must be regular!!") from None


def _frequency(index):
    """frequency() of R for a PeriodIndex: 12 / months per step, or None."""
    months = _months(index.freq)
    if months is not None and months > 0 and 12 % months == 0:
        return 12 // months
    return None


def ts_data(y, fun="UComp"):
    """Values, dates and frequency of the time series ``y`` (``as.ts(y)``).

    Returns a :class:`TsData`; ``fun`` is the function that calls it (kept
    for the messages, as in R the errors carry no call).
    """
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise UCompError("y must be a pandas Series or a DataFrame with one column!!")
        y = y.iloc[:, 0]
    if isinstance(y, pd.Series) and isinstance(y.index, (pd.PeriodIndex, pd.DatetimeIndex)):
        index = y.index
        if isinstance(index, pd.DatetimeIndex):
            index = _to_period(index, fun)
        try:
            values = y.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError):
            raise UCompError("y must be numeric!!") from None
        y = pd.Series(values, index=index, name=y.name)
        return TsData(y, values, index, _frequency(index))
    if isinstance(y, pd.Series):
        y = y.to_numpy(dtype=float, na_value=np.nan)
    try:
        values = np.asarray(y, dtype=float)
    except (TypeError, ValueError):
        raise UCompError("y must be a numeric vector or a pandas Series!!") from None
    if values.ndim > 1 and sum(d > 1 for d in values.shape) <= 1:
        values = values.ravel()
    if values.ndim != 1:
        raise UCompError("y must be a numeric vector or a pandas Series!!")
    return TsData(values, values, None, 1)


def ts_index(d, first, n):
    """Index of n rows from observation ``first + 1`` of the series (first = 0:
    its start; first = d.n: the period after its end), as ``ts(x, start = ...)``."""
    if d.index is None:
        return pd.RangeIndex(first + 1, first + 1 + n)
    return pd.period_range(start=d.index[0] + first, periods=n, freq=d.index.freq)


def ts_out(x, d, first, name=None, columns=None):
    """Result of the core with the times of the series (see :func:`ts_index`):
    a ``Series`` called ``name`` (the first column of ``x``) or, if
    ``columns`` is given, a ``DataFrame`` with those columns (a list of
    names, or True for 0, 1, ...)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    index = ts_index(d, first, x.shape[0])
    if columns is None:
        return pd.Series(x[:, 0], index=index, name=name)
    return pd.DataFrame(x, index=index, columns=None if columns is True else list(columns))
