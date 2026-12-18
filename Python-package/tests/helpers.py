"""Comparison of ETS (and TETS) objects with their R references (ets_ref() in
reference/make_reference.R), as tests/helpers/expect_ets.m, expect_text.m and
stop_text.m of the MATLAB version."""

import re

import numpy as np
import pandas as pd
from conftest import expect_ref

NUMBER = r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?"


def stop_text(s):
    """The message of the optimizer without the criterion it stopped by: it
    can stop at the same point by another criterion with another compiler or
    BLAS. "No convergence!!" and "Maximum number of iterations reached" are
    kept, and still compared."""
    return re.sub("(Gradient|Function|Parameter) convergence", "convergence", str(s))


def lines(text):
    """Printed text as a list of lines, without the last empty one."""
    s = str(text).split("\n")
    if s and s[-1] == "":
        s.pop()
    return s


def expect_text(actual, expected, reltol=0, abstol=0, msg=""):
    """The same lines once every number is replaced by a mark, and each pair
    of numbers with |a - b| <= abstol + reltol * |b|. With tolerances the
    amount of white space does not count (-0.0000 for 0.0000, or a number
    with one more digit, moves the columns), and in the lines of the
    parameters (a label and four numbers: value, S.E., |T|, |Grad|) only the
    value is compared: the gradient at the end is optimizer noise, and the
    S.E. and |T| of a parameter at its limit depend on how far its score
    went."""
    actual = [stop_text(s) for s in actual]
    expected = [stop_text(s) for s in expected]
    assert len(actual) == len(expected), msg + " (number of lines)"
    exact = reltol == 0 and abstol == 0
    for i, (x, y) in enumerate(zip(actual, expected)):
        a = re.sub(NUMBER, "#", x)
        b = re.sub(NUMBER, "#", y)
        if not exact:
            a = re.sub(r"\s+", " ", a.strip())
            b = re.sub(r"\s+", " ", b.strip())
        assert a == b, "%s (line %d): %r / R: %r" % (msg, i + 1, x, y)
        na = [m.group(0) for m in re.finditer(NUMBER, x)]
        nb = [m.group(0) for m in re.finditer(NUMBER, y)]
        if len(na) != len(nb):
            continue
        if exact:
            assert na == nb, "%s (line %d): %r / R: %r" % (msg, i + 1, x, y)
            continue
        va = np.array(na, dtype=float)
        vb = np.array(nb, dtype=float)
        if re.match(r"^\s*\S+:(\s+#){4}\s*$", re.sub(NUMBER, "#", y)):
            va, vb = va[:1], vb[:1]     # line of a parameter: its value only
        bad = np.abs(va - vb) > abstol + reltol * np.abs(vb)
        assert not bad.any(), "%s (line %d): %r / R: %r" % (msg, i + 1, x.strip(), y.strip())


def table_tol(**kw):
    """Numbers of the printed table: 1e-3 relative plus 1e-4 absolute
    (printed with 4 decimals; statistics of residuals that differ in the 6th
    digit)."""
    return dict(textRel=1e-3, textAbs=1e-4, **kw)


def _first(x):
    return None if x is None else np.ravel(x)[0]


def _compare(actual, expected, tol, msg):
    if expected is None:
        assert actual is None or np.size(actual) == 0, msg + " should be empty"
    else:
        assert actual is not None, msg + " is empty"
        try:
            expect_ref(actual, expected, tol)
        except AssertionError as e:
            raise AssertionError("%s: %s" % (msg, e)) from None


def r_start(index):
    """start() of R (year, period) of the first element of a result index, or
    (time, 1) for the times of a numeric vector."""
    t = index[0]
    if isinstance(t, pd.Period):
        # (annual: "Y-DEC" since pandas 2.2, "A-DEC" before)
        months = {"M": 1, "Q": 3, "Y": 12, "A": 12}[t.freqstr[0]]
        return [t.year, (t.month - 1) // months + 1]
    return [int(t), 1]


def expect_start(x, info, msg):
    if info is None or x is None:
        return
    assert r_start(x.index) == list(info["start"]), msg + " (first date)"


def expect_ets(m, r, tol=None):
    """Compare the ETS object m with the reference r (ets_ref()). Tolerances
    (missing keys keep their default; larger ones only with the reason
    written in the test):

    - crit: criteria and lambda (1e-6)
    - par: p and truep (1e-6); scores at a limit in p only by their sign
    - fore: yFor and yForV (1e-6)
    - comp: comp and v (1e-6)
    - textRel, textAbs: numbers of the printed table (0: identical)
    """
    t = dict(crit=1e-6, par=1e-6, fore=1e-6, comp=1e-6, textRel=0, textAbs=0)
    t.update(tol or {})
    assert m.model == _first(r["model"]), "model"
    expect_ref(m.lambda_, r["lambda"], t["crit"])
    assert m.s == _first(r["s"]), "s"
    assert m.h == _first(r["h"]), "h"
    _compare(m.criteria, r["criteria"], t["crit"], "criteria")
    _compare(m.truep, r["truep"], t["par"], "truep")
    # The first len(truep) values of p are the scores of the smoothing
    # parameters. A score beyond +-10 is a parameter at its limit (within 5e-5
    # of the range): its value is wherever the optimizer stopped on a flat
    # objective, so only its side is compared; the rest, with the tolerance.
    if r["p"] is None:
        assert m.p is None, "p should be empty"
    else:
        p, rp = np.ravel(m.p), np.ravel(r["p"])
        assert p.size == rp.size, "p (number of values)"
        sat = np.zeros(rp.size, dtype=bool)
        k = np.size(r["truep"])
        sat[:k] = np.abs(rp[:k]) > 10
        assert np.array_equal(np.sign(p[sat]), np.sign(rp[sat])), "p (scores at a limit)"
        assert np.all(np.abs(p[sat]) > 5), "p (scores at a limit)"
        _compare(p[~sat], rp[~sat], t["par"], "p")
    _compare(m.yFor, r["yFor"], t["fore"], "yFor")
    _compare(m.yForV, r["yForV"], t["fore"], "yForV")
    _compare(m.comp, r["comp"], t["comp"], "comp")
    _compare(m.v, r["v"], t["comp"], "v")
    if r["compNames"] is None:
        assert m.comp is None, "comp should be empty"
    else:
        assert list(m.comp.columns) == list(r["compNames"]), "compNames"
    if isinstance(m.y, pd.Series):
        for f in ("yFor", "yForV", "comp", "v"):
            x = getattr(m, f)
            assert x is None or isinstance(x.index, pd.PeriodIndex), f + " has dates"
    expect_start(m.yFor, r["yForTime"], "yFor")
    expect_start(m.comp, r["compTime"], "comp")
    if r["ySimulDim"] is None:
        assert m.ySimul is None, "ySimul should be empty"
    else:
        assert list(m.ySimul.shape) == list(r["ySimulDim"]), "ySimul"
    table = list(r["table"])
    if len(table) < 3:
        assert m.table == [], "table (not validated)"
    else:
        expect_text(m.table, table, t["textRel"], t["textAbs"], "table")
    if len(r["text"]) > 0:
        expect_text(lines(repr(m)), list(r["text"]), t["textRel"], t["textAbs"],
                    "printed table")


# ---- UC ---------------------------------------------------------------------------

_UC_STRINGS = ("model", "criterion", "trendOptions", "seasonalOptions", "irregularOptions")
_UC_GROUPS = dict(
    crit=("y", "u", "h", "lambda", "arma", "outlier", "tTest", "periods", "rhos", "verbose",
          "stepwise", "p0", "criteria", "TVP", "seas", "compPlus", "compMinus"),
    par=("p", "coef"), covp=("covp",), fore=("yFor", "yForV"),
    comp=("comp", "compV", "a", "P", "v", "yFit", "yFitV", "eta", "eps"))


def _attr(name):
    return "lambda_" if name == "lambda" else name


def expect_p(actual, expected, tol, msg):
    """p (or coef) of UC. p holds the logs of the standard deviations
    relative to the concentrated one: below -5, a variance below 5e-5 times
    the concentrated variance (-300: constrained to zero). The likelihood is
    flat there and the value is wherever the optimizer stopped (-6.86 in
    MATLAB and -8.23 in R for the irregular of llt/equal of log(airpas)), so
    these are only compared by being below -5."""
    a = np.ravel(np.asarray(actual, dtype=float))
    e = np.ravel(np.asarray(expected, dtype=float))
    assert a.size == e.size, msg + " (number of values)"
    zero = e < -5
    assert np.all(a[zero] < -5), msg + " (variances at zero)"
    _compare(a[~zero], e[~zero], tol, msg)


def expect_uc(m, r, tol=None):
    """Compare the UComp object m with the reference r (uc_ref()): the list of
    attributes (the fields of the R object, in their order), strings
    exactly, numbers with expect_ref, the names of the named vectors (index
    of p, coef, covp) and of the matrices (columns of comp, compV, a, P), the
    first date of the results with dates, and the printed table. Tolerances
    (missing keys keep their default; larger ones only with the reason
    written in the test): crit (criteria, lambda and the inputs), par (p,
    coef), covp, fore (yFor, yForV), comp (comp, compV, a, P, v, yFit,
    yFitV, eta, eps), all 1e-6; textRel, textAbs (0: identical)."""
    from UComp import UComp
    t = dict(crit=1e-6, par=1e-6, covp=1e-6, fore=1e-6, comp=1e-6, textRel=0, textAbs=0)
    t.update(tol or {})
    assert isinstance(m, UComp)
    assert list(vars(m)) == [_attr(n) for n in r["names"]], "attributes"
    for f, expected in r["fields"].items():
        actual = getattr(m, _attr(f))
        if f == "estimOk":
            assert stop_text(actual) == stop_text(expected[0]), f
        elif f in _UC_STRINGS:
            assert str(actual) == expected[0], f
        elif f == "table":
            if len(expected) < 3:
                assert not isinstance(actual, list) and np.isnan(actual), "table (NA)"
            else:
                expect_text(actual, list(expected), t["textRel"], t["textAbs"], "table")
        elif f == "hidden":
            assert list(actual) == list(expected), "hidden"
            assert stop_text(actual["estimOk"]) == stop_text(expected["estimOk"][0]), \
                "hidden.estimOk"
        else:
            g = [k for k, v in _UC_GROUPS.items() if f in v]
            assert g, "field %s not in a group" % f
            if f == "p" and np.size(actual) == np.size(expected):
                expect_p(actual, expected, t["par"], f)
            else:
                _compare(actual, expected, t[g[0]], f)
            _expect_names(actual, r, f)
            _expect_times(actual, r["times"].get(f), f)
    if len(r["text"]) > 0:
        expect_text(lines(repr(m)), list(r["text"]), t["textRel"], t["textAbs"],
                    "printed table")


def _names(x):
    return None if x is None else [str(s) for s in np.ravel(x)]


def _expect_names(x, r, f):
    vnames = _names(r["vnames"].get(f))
    cnames = _names(r["colnames"].get(f))
    rnames = _names(r["rownames"].get(f))
    if vnames:
        assert isinstance(x, pd.Series) and list(x.index) == vnames, f + " (names)"
    if rnames:
        assert list(x.index) == rnames, f + " (row names)"
    if cnames:
        if all(s.startswith("Series ") for s in cnames) and f not in ("a", "P"):
            # a ts without column names: one column is a Series called f
            if len(cnames) == 1:
                assert isinstance(x, pd.Series) and x.name == f, f + " (a Series)"
            else:
                assert list(x.columns) == cnames, f + " (column names)"
        else:
            assert isinstance(x, pd.DataFrame) and list(x.columns) == cnames, \
                f + " (column names)"


def _expect_times(x, info, f):
    dated = isinstance(x, (pd.Series, pd.DataFrame)) and isinstance(x.index, pd.PeriodIndex)
    if info is None:
        assert not dated, f + " (not a ts in R)"
    else:
        assert dated, f + " should have dates"
        assert r_start(x.index) == list(info["start"]), f + " (first date)"
