"""Helpers of the tests: reference results written in R by save_ref()
(ref_json.R) and comparison with R's all.equal() semantics.

Set REF_DIR to the folder of the reference files, which is shared with the
R package (and with other ports). The tests run from a clone of the
repository, not from the installed package.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from UComp._data import CSV_EXACT

REF_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "reference")


def ref(name):
    """The reference result ``<REF_DIR>/<name>.json``, decoded (see
    :func:`decode_ref`); the test is skipped when the file is missing."""
    f = os.path.join(REF_DIR, name + ".json")
    if not os.path.exists(f):
        pytest.skip("Reference file not found: " + name)
    with open(f, encoding="utf-8") as fh:
        return decode_ref(json.load(fh))


def ref_raw(name):
    """The undecoded JSON (names of vectors, dimnames, classes)."""
    with open(os.path.join(REF_DIR, name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def ref_input(file):
    """Shared input data generated once in R (``<REF_DIR>/inputs/<file>``,
    a CSV with a header) as a float matrix."""
    return pd.read_csv(os.path.join(REF_DIR, "inputs", file),
                       na_values=["NA", "NaN"], **CSV_EXACT).to_numpy(dtype=float)


def decode_ref(e):
    """Decode an object written by save_ref():

    * numbers: float ``ndarray`` with R's dimensions (a vector of length n
      has shape ``(n,)``), missing values ``nan``, infinite values ``+-inf``;
      ``bool`` when the R value was logical without NAs
    * strings: ``ndarray`` of ``object`` (missing values ``None``)
    * Date/POSIXct: ``DatetimeIndex`` (POSIXct in UTC; missing values NaT)
    * data.frame: ``DataFrame``; named list: ``dict``; other list: ``list``
    * NULL: ``None``
    """
    t = e["type"]
    if t == "null":
        return None
    if t == "numeric":
        x = np.array(e["data"], dtype=float)
        for field, value in (("na", np.nan), ("posinf", np.inf), ("neginf", -np.inf)):
            if e.get(field):
                x[np.asarray(e[field], dtype=int) - 1] = value
        x = x.reshape(e["dim"], order="F")
        if e["class"] == "logical" and not e.get("na"):
            x = x.astype(bool)
        return x
    if t in ("character", "date", "datetime"):
        x = np.array(e["data"], dtype=object)
        if e.get("na"):
            x[np.asarray(e["na"], dtype=int) - 1] = None
        if t == "character":
            return x.reshape(e["dim"], order="F")
        if t == "date":
            return pd.DatetimeIndex(pd.to_datetime(x, format="%Y-%m-%d"))
        return pd.DatetimeIndex(pd.to_datetime(x, format="%Y-%m-%dT%H:%M:%S.%fZ",
                                               utc=True))
    if t == "table":
        return pd.DataFrame({n: _column(decode_ref(c))
                             for n, c in zip(e["names"], e["columns"])})
    if t == "list":
        items = [decode_ref(i) for i in e["items"]]
        names = e.get("names") or []
        if items and len(names) == len(items) and all(names):
            return dict(zip(names, items))
        return items
    raise ValueError("Unknown type: " + str(t))


def _column(x):
    return np.asarray(x) if isinstance(x, np.ndarray) else x


def _tonum(x):
    """Numbers of x in column-major order, as R's unlist()/as.vector()."""
    if isinstance(x, pd.DataFrame):
        cols = [x[c].to_numpy(dtype=float) for c in x.columns
                if pd.api.types.is_numeric_dtype(x[c]) or pd.api.types.is_bool_dtype(x[c])]
        return np.concatenate([np.zeros(0)] + cols)
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=float)
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)) and any(
            isinstance(i, (dict, list, tuple, np.ndarray, pd.DataFrame, pd.Series))
            for i in x):
        return np.concatenate([np.zeros(0)] + [_tonum(i) for i in x])
    return np.asarray(x, dtype=float).ravel(order="F")


def expect_ref(actual, expected, tolerance=1e-6):
    """Compare numbers ignoring names and dimensions, with all.equal()
    semantics: the same count, missing and infinite values in the same
    positions, and a mean relative difference of the rest <= tolerance
    (absolute when the mean absolute expected value is <= tolerance).
    Only numeric columns of a DataFrame are compared. Returns the
    difference. Relax the tolerance only with a reason written in the test.
    """
    a = _tonum(actual)
    b = _tonum(expected)
    assert a.size == b.size, "Different number of values: %d and %d" % (a.size, b.size)
    assert np.array_equal(np.isnan(a), np.isnan(b)), "Missing values in different positions."
    inf = np.isinf(a)
    assert np.array_equal(inf, np.isinf(b)) and np.array_equal(a[inf], b[inf]), \
        "Infinite values differ."
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return 0.0
    d = float(np.mean(np.abs(a[ok] - b[ok])))
    scale = float(np.mean(np.abs(b[ok])))
    if np.isfinite(scale) and scale > tolerance:
        d /= scale
    assert d <= tolerance, "Mean relative difference %.3g > %.3g" % (d, tolerance)
    return d
