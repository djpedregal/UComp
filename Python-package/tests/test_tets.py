"""TETS, TETSsetup, TETSforecast, TETSestim, TETSvalidate, TETScomponents and
the methods of the TETS class, against the references written by
reference/make_reference.R (topic "tets"), case by case, as
MATLAB/tests/test_tets.m.

The censored series are clipped at their limits, as in R: Ymin is the 15%
quantile (type 7, as quantile() in R and numpy's default) and Ymax the 90%
quantile.

Tolerances (see helpers.expect_ets): as in test_ets, the criteria are compared
at 1e-6 in every case. The TETS core uses a numerical gradient (forward
differences, relative step 1e-8), which turns rounding differences of another
compiler and BLAS into differences of about 1e-5 in the point where the
optimizer stops (tets_tol). Some cases were left out of the references because
R and MATLAB stop at different local optima or at different points with the
same likelihood (MATLAB/DESIGN.md, "TETS (fase 3)").
"""

import copy
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from conftest import expect_ref, ref
from helpers import expect_ets, expect_text, lines, table_tol

from UComp import (ETS, ETSsetup, TETS, TETScomponents, TETSestim, TETSforecast, TETSsetup,
                   TETSvalidate, UCompError, UCompWarning, load_data)

matplotlib.use("Agg")


def logy(name):
    return np.log(load_data(name))


def censor_low(y):
    """Censored from below at the 15% quantile."""
    q = float(np.quantile(y.dropna(), 0.15))
    return y.clip(lower=q), q


def tets_tol(**kw):
    """Estimation of a TETS model (censored data): its numerical gradient turns
    the rounding differences of another compiler and BLAS into a different
    stopping point. The criteria stay at 1e-6; differences measured in the
    MATLAB version: up to 4e-5 in truep and yFor/yForV, up to 8e-4 in p (the
    scores near a limit and the initial states) and comp."""
    tol = table_tol(par=1e-3, fore=1e-4, comp=1e-3)
    tol.update(kw)
    return tol


def expect_tets(m, r, tol=None):
    """expect_ets, plus the class and the censoring limits."""
    assert type(m).__name__ == r["class"][0], "class"
    expect_ref(m.Ymin, r["Ymin"], 1e-12)     # quantiles: last bit
    expect_ref(m.Ymax, r["Ymax"], 1e-12)
    expect_ets(m, r, tol)


# ---- examples of the help pages: data not censored -----------------------------

def test_default():
    # TETS(log(airpas)): nothing censored, so it is estimated as an ETS model
    # and the result is an ETS object, as in R
    r = ref("tets_default")
    m = TETS(logy("airpas"))
    assert type(m) is ETS
    expect_tets(m, r, table_tol())
    # TETSvalidate and TETScomponents estimate it as ETS too
    expect_tets(TETSvalidate(m), r, table_tol())
    pd.testing.assert_frame_equal(TETScomponents(m).comp, m.comp)


def test_forecast():
    # TETSforecast(log(gdp)): nothing censored, an ETS object (ETSestim).
    # MAdA with beta and gamma at their limits, as test_forecast of test_ets
    # (p differed up to 2.7e-4 with MATLAB R2022b and R2023b)
    m = TETSforecast(logy("gdp"))
    assert type(m) is ETS
    expect_tets(m, ref("tets_forecast"), table_tol(par=5e-4, fore=1e-4))


# ---- censored data --------------------------------------------------------------

def test_lower():
    # Censored from below: MNM (the model R identifies, compared with that
    # reference) and ANM. Not the identification: R leaves MAdM, which nests
    # MNM, at a poorer local optimum (-4380.42 for -4379.80), and with 3
    # points more MAdM wins; it did in the oldest-dependencies job of GitHub
    # Actions (the same Linux wheel, another machine)
    r = ref("tets_lower")
    y, q = censor_low(load_data("airpas"))
    m = TETS(y, model="MNM", Ymin=q)
    assert isinstance(m, TETS)
    expect_tets(m, r["auto"], tets_tol())
    expect_tets(TETS(y, model="ANM", Ymin=q), r["anm"], tets_tol())


def test_both():
    # Censored from below and from above: identification (MAdM) of log(ipi) and
    # MNM of airpas. The variances of the forecasts of MAdM differed 1.7e-4
    # with MATLAB R2023b (macOS)
    r = ref("tets_both")
    y = logy("ipi")
    lo = float(np.quantile(y, 0.15))
    hi = float(np.quantile(y, 0.9))
    expect_tets(TETS(y.clip(lo, hi), Ymin=lo, Ymax=hi), r["auto"], tets_tol(fore=5e-4))
    y, q = censor_low(load_data("airpas"))
    hi = float(np.quantile(load_data("airpas"), 0.9))
    expect_tets(TETS(y.clip(upper=hi), model="MNM", Ymin=q, Ymax=hi), r["mnm"], tets_tol())


def test_steps():
    # TETSsetup, then TETSestim, TETSvalidate and TETScomponents one by one,
    # and TETSforecast
    r = ref("tets_steps")
    y, q = censor_low(logy("gdp"))
    # p differed 1.36e-3 on average in the macOS x86_64 wheel (Accelerate,
    # GitHub Actions), with the criteria at 1e-6 and truep at 1e-3
    tol = tets_tol(par=3e-3)
    m0 = TETSsetup(y, Ymin=q)
    assert type(m0) is TETS
    expect_tets(m0, r["setup"])
    assert m0.p is None and m0.table == []
    m1 = TETSestim(m0)
    expect_tets(m1, r["estim"], tol)
    expect_tets(TETSvalidate(m1), r["validate"], tol)
    expect_tets(TETScomponents(m0), r["components"], tol)
    expect_tets(TETSforecast(y, Ymin=q), r["forecast"], tol)
    # nothing censored: TETSsetup returns an ETS object with Ymin and Ymax
    m = TETSsetup(logy("airpas"), model="?AA")
    assert type(m) is ETS
    expect_tets(m, r["setup_ets"])
    # an ETS object from ETSsetup has no limits (NULL in R)
    assert not hasattr(ETSsetup(y), "Ymin")
    # the attributes: those of ETS and the limits, in the order of R
    assert list(vars(m0))[-3:] == ["v", "Ymin", "Ymax"]


def test_numeric():
    # Numeric vector with s and a time-varying lower limit (higher in the
    # second half of the sample): times 1, 2, ... as in R
    r = ref("tets_numeric")
    y = np.log(load_data("gdp").to_numpy())
    q = float(np.quantile(y, 0.15))
    nh = y.size // 2
    ymin = np.r_[np.repeat(q, nh), np.repeat(q + 0.2, y.size - nh)]
    y = np.maximum(y, ymin)
    m = TETS(y, s=4, h=8, Ymin=ymin)
    expect_tets(m, r, tets_tol())
    assert list(m.yFor.index) == list(range(y.size + 1, y.size + 9))
    # a column of limits gives the same (R vectors have no orientation)
    m2 = TETS(y, s=4, h=8, Ymin=ymin.reshape(-1, 1))
    np.testing.assert_array_equal(m2.criteria, m.criteria)


def test_options():
    r = ref("tets_options")
    y, q = censor_low(logy("gdp"))
    # AAdA of log(gdp), as test_missing: the initial seasonal states move
    # together with the same likelihood (p differed 1.05e-3 with MATLAB
    # R2022b), and Q(1) of the residuals was 0.0402 for 0.0400 in R (R2023b)
    expect_tets(TETS(y, model="AAdA", Ymin=q, forIntervals=True), r["forintervals"],
                tets_tol(par=3e-3, textAbs=5e-4))
    # the model of test_steps (p 1.36e-3 in the macOS x86_64 wheel)
    expect_tets(TETS(y, Ymin=q, criterion="bic"), r["bic"], tets_tol(par=3e-3))
    # limits and p0 with sigma2 (five values)
    expect_tets(TETS(y, model="AAN", Ymin=q, alphaL=[0.1, 0.9], p0=[0.5, 0.05, 0.9, 0.1, 0.01]),
                r["limits"], tets_tol())


def test_inputs():
    # A step from observation 100, with future values
    r = ref("tets_inputs")
    y, q = censor_low(logy("gdp"))
    u1 = (np.arange(1, y.size + 9) >= 100).astype(float).reshape(-1, 1)
    m = TETS(y, u=u1, model="ANA", Ymin=q)
    expect_tets(m, r, tets_tol())
    assert m.h == 8


def test_missing():
    # beta and gamma near 0 (scores -20.5 for -17.5 in R, -35.5 for -28.8 in
    # MATLAB): the initial seasonal states move together and the level
    # compensates with the same criteria (7 digits) and forecasts (4e-8);
    # p differed 1.4e-3 on average with MATLAB R2026b
    r = ref("tets_missing")
    y, q = censor_low(logy("gdp"))
    y = y.copy()
    y.iloc[49:55] = np.nan
    expect_tets(TETS(y, model="AAdA", Ymin=q), r, tets_tol(par=3e-3))


# ---- bootstrap ------------------------------------------------------------------

def test_bootstrap():
    # Another generator (see test_bootstrap of test_ets): the simulations are
    # compared statistically, everything else with R. As in R, yFor is one
    # simulated path and yForV is 0 (TETSc does not copy back the mean and the
    # variance of the simulations: MATLAB/DESIGN.md, "Posibles errores de R")
    r = ref("tets_bootstrap")
    y, q = censor_low(logy("gdp"))
    np.random.seed(1)
    m = TETS(y, model="AAN", Ymin=q, bootstrap=True, nSimul=2000)
    expect_tets(m, r, tets_tol(fore=np.inf))
    assert np.all(np.ravel(r["yForV"]) == 0)
    assert np.all(m.yForV.to_numpy() == 0)
    sims = m.ySimul.to_numpy()
    assert np.all(np.isfinite(m.yFor.to_numpy()))
    # two means of 2000 draws: standard error of their difference
    se = np.sqrt(2 * sims.var(axis=1, ddof=1) / 2000)
    assert np.all(np.abs(sims.mean(axis=1) - np.ravel(r["simulMean"])) < 5 * se)
    np.random.seed(1)
    m2 = TETS(y, model="AAN", Ymin=q, bootstrap=True, nSimul=2000)
    pd.testing.assert_frame_equal(m2.ySimul, m.ySimul)


# ---- methods --------------------------------------------------------------------

def test_methods(capsys):
    r = ref("tets_lower")["anm"]
    y, q = censor_low(load_data("airpas"))
    m = TETS(y, model="ANM", Ymin=q)    # (as test_lower)
    # print and summary print the table, as print and summary in R
    print(m)
    out = capsys.readouterr().out
    expect_text(lines(out), list(r["text"]), 1e-3, 1e-4)
    assert "Model: TOBIT TETS(A,N,M)" in out
    m.summary()
    assert capsys.readouterr().out == out
    # fitted and residuals are the components Fit and Error
    pd.testing.assert_series_equal(m.fitted(), m.comp["Fit"])
    pd.testing.assert_series_equal(m.residuals(), m.comp["Error"])
    pd.testing.assert_series_equal(m.v, m.comp["Error"])
    # without components, they are estimated first (TETScomponents)
    m0 = TETSsetup(y, model="ANM", Ymin=q)
    pd.testing.assert_series_equal(m0.fitted(), m.comp["Fit"])
    pd.testing.assert_series_equal(m0.residuals(), m.comp["Error"])
    # print of an object not validated validates it (TETSvalidate)
    expect_text(lines(repr(m0)), list(r["text"]), 1e-3, 1e-4)
    # plot
    fig = m0.plot()
    assert [ax.get_ylabel() for ax in fig.axes] == list(r["compNames"])
    matplotlib.pyplot.close(fig)


def test_verbose(capsys):
    y, q = censor_low(logy("gdp"))
    TETS(y, model="AAN", Ymin=q, verbose=True)
    assert "Model: TOBIT TETS(A,A,N)" in capsys.readouterr().out
    TETS(y, model="AAN", Ymin=q)
    assert capsys.readouterr().out == ""


def test_classes():
    # A TETS object is an ETS object too in Python (not in R, where
    # inherits(m, "ETS") is FALSE): the functions choose the core by
    # isinstance(m, TETS). Copies keep the class and the values.
    y, q = censor_low(logy("gdp"))
    m0 = TETSsetup(y, model="AAN", Ymin=q)
    assert isinstance(m0, TETS) and isinstance(m0, ETS)
    c = copy.deepcopy(m0)
    assert type(c) is TETS and c.Ymin == q and c.model == "AAN"
    saved = copy.deepcopy(m0)
    for f in (TETSestim, TETSvalidate, TETScomponents):
        f(m0)
    for k, v in vars(saved).items():
        w = getattr(m0, k)
        if isinstance(v, (pd.Series, pd.DataFrame)):
            assert v.equals(w), k
        else:
            assert np.array_equal(np.asarray(v, dtype=object), np.asarray(w, dtype=object)), k


# ---- errors ---------------------------------------------------------------------

def test_errors():
    r = ref("tets_errors")
    y, q = censor_low(load_data("airpas"))
    n = y.size
    assert n == r["n"][0]
    hi = float(np.quantile(load_data("airpas"), 0.9))
    yh = y.clip(upper=hi)

    def expect_error(f, msg):
        with pytest.raises(UCompError) as e:
            f()
        assert str(e.value) == msg[0]

    expect_error(lambda: TETSsetup(y, alphaL=[0.5, 0.2], Ymin=q), r["alphaL"])
    expect_error(lambda: TETS(y, Ymin=np.r_[np.nan, np.repeat(q, n - 1)]), r["nanYmin"])
    expect_error(lambda: TETS(yh, Ymin=q, Ymax=np.r_[np.nan, np.repeat(hi, n - 1)]),
                 r["nanYmax"])
    # a vector of another length: R recycles it in the test of censoring (with
    # a warning, 645 is odd) and the core stops
    with pytest.warns(UCompWarning, match="not a multiple"):
        TETSsetup(y, Ymin=[q, q])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UCompWarning)
        expect_error(lambda: TETS(y, Ymin=[q, q]), r["sizeYmin"])
    expect_error(lambda: TETS(y, Ymin=q, Ymax=q), r["limits"])
    expect_error(lambda: TETS(y, model="AAA", Ymin=q, p0=[0.5, 0.05, 0.1]), r["p0"])
    # too few data: no Holt-Winters alternative in TETS (decision 24 of R)
    usgdp = load_data("USgdp")
    y5 = usgdp.groupby(usgdp.index.asfreq("Y")).sum()[:5]
    expect_error(lambda: TETS(y5, model="AAN", Ymin=y5.min()), r["short"])
