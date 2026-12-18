"""ETS, ETSsetup, ETSforecast, ETSestim, ETSvalidate, ETScomponents and the
methods of the ETS class, against the references written by
reference/make_reference.R (topic "ets"), case by case, as
MATLAB/tests/test_ets.m.

Tolerances (see helpers.expect_ets): the core is the same as in R, compiled
with another compiler and BLAS, so the optimizer stops at slightly different
points when the objective is flat near the optimum. The criteria are compared
at 1e-6 in every case; where something else needs more, the reason is written
in the test (the MATLAB version's, measured with its MEX file).
"""

import copy

import matplotlib
import numpy as np
import pandas as pd
import pytest
from conftest import ref
from helpers import expect_ets, expect_text, lines, table_tol

import UComp
from UComp import (ETS, ETScomponents, ETSestim, ETSforecast, ETSsetup, ETSvalidate,
                   UCompError, load_data)

matplotlib.use("Agg")


def logy(name):
    return np.log(load_data(name))


def annual(y):
    """aggregate(y, nfrequency = 1) in R: sums of complete years."""
    out = y.groupby(y.index.asfreq("Y")).sum()
    assert isinstance(out.index, pd.PeriodIndex)
    return out


# ---- examples of the help pages ------------------------------------------------

def test_default():
    # Identification ("???") of log(airpas)
    expect_ets(ETS(logy("airpas")), ref("ets_default"), table_tol())


def test_mam():
    # MAM of airpas: beta at its lower limit; the optimizer stops at another
    # point of the flat ridge (DESIGN.md, "Fase 1: hecho")
    expect_ets(ETS(load_data("airpas"), model="MAM"), ref("ets_mam"),
               table_tol(par=1e-3, fore=1e-4, comp=1e-4))


def test_forecast():
    # ETSforecast identifies MAdA; beta and gamma at their limits (flat
    # objective in them). The initial seasonal states move with them: in the
    # MATLAB version, up to 3e-4 from R with the same likelihood
    expect_ets(ETSforecast(logy("gdp")), ref("ets_forecast"),
               table_tol(par=1e-3, fore=1e-4))


def test_forecast_model():
    expect_ets(ETSforecast(logy("gdp"), model="A?A"), ref("ets_forecast_model"))


def test_steps():
    # ETSsetup, then ETSestim, ETSvalidate and ETScomponents one by one
    r = ref("ets_steps")
    tol = table_tol(par=1e-3, fore=1e-4,    # as test_forecast (same model)
                    comp=2e-4)              # 1.1e-4 in macOS (MATLAB R2026b)
    m0 = ETSsetup(logy("gdp"))
    expect_ets(m0, r["setup"])
    assert m0.p is None and m0.table == []
    m1 = ETSestim(m0)
    expect_ets(m1, r["estim"], tol)
    expect_ets(ETSvalidate(m1), r["validate"], tol)
    expect_ets(ETScomponents(m0), r["components"], tol)


# ---- data and options -----------------------------------------------------------

def test_numeric():
    # Numeric vector with s: R's as.ts() gives times 1, 2, ... (frequency 1)
    r = ref("ets_numeric")
    y = load_data("airpas").to_numpy()[:120]
    m = ETS(y, s=12, model="MAM", h=12)
    # scores at a limit and a flat ridge, as test_mam
    expect_ets(m, r, table_tol(par=1e-3, fore=1e-4, comp=1e-4))
    assert isinstance(m.y, np.ndarray)
    assert list(m.yFor.index) == list(range(121, 133))
    assert list(m.comp.index[[0, -1]]) == [1, 132]   # the components cover h too
    assert m.v.name == "Error"


def test_datetime_index():
    # A regular DatetimeIndex is turned into a PeriodIndex: the same results
    y = load_data("airpas")[:120]
    m1 = ETS(y, model="ANA")
    yd = y.copy()
    yd.index = yd.index.to_timestamp()
    m2 = ETS(yd, model="ANA")
    assert isinstance(m2.y.index, pd.PeriodIndex)
    assert m2.yFor.index.equals(m1.yFor.index)
    assert m2.comp.index.equals(m1.comp.index)
    np.testing.assert_array_equal(m2.yFor.to_numpy(), m1.yFor.to_numpy())


def test_annual():
    # Annual series (frequency 1): ETSforecast, h = max(2 * s, 6)
    r = ref("ets_annual")
    m = ETSforecast(annual(load_data("USgdp")))
    expect_ets(m, r, table_tol(par=1e-4, fore=1e-5))
    assert list(m.yFor.index.year) == list(range(2020, 2026))


def test_forintervals():
    expect_ets(ETS(logy("sales"), model="AAdA", forIntervals=True), ref("ets_forintervals"),
               table_tol())


def test_boxcox():
    # lambda_=None (lambda = NULL in R): estimated
    expect_ets(ETS(load_data("airpas"), model="ANA", lambda_=None), ref("ets_boxcox"),
               table_tol())


def test_bic():
    # Identifies MNA; gamma at its limit (flat objective in it)
    expect_ets(ETS(logy("gdp"), criterion="bic"), ref("ets_bic"),
               table_tol(par=2e-5,        # 1.007e-5 in macOS (MATLAB R2026b)
                         fore=1e-5, comp=1e-5))


def test_identall():
    # Same model as test_forecast
    expect_ets(ETS(logy("gdp"), identAll=True), ref("ets_identall"),
               table_tol(par=1e-3, fore=1e-4, comp=2e-4))


def test_armaident():
    expect_ets(ETS(logy("gdp"), model="AAN", armaIdent=True), ref("ets_armaident"),
               table_tol())


def test_limits():
    # alphaL, phiL and p0 given
    expect_ets(ETS(logy("gdp"), model="AAdA", alphaL=[0.1, 0.9], phiL=[0.85, 0.95],
                   p0=[0.5, 0.05, 0.9, 0.1]), ref("ets_limits"), table_tol())


def test_inputs():
    # Inputs with future values: a step (a one-column matrix), a trend (a
    # vector) and both (a matrix with one input per column)
    r = ref("ets_inputs")
    y = logy("sales")
    n = y.size
    u1 = (np.arange(1, n + 25) >= 150).astype(float).reshape(-1, 1)
    u2 = np.arange(1, n + 13) / 100
    m = ETS(y, u=u1, model="ANA")
    expect_ets(m, r["matrix"], table_tol())
    assert m.yFor.index[0] == pd.Period("2020-01", "M")
    expect_ets(ETS(y, u=u2, model="ANA"), r["vector"], table_tol())
    expect_ets(ETS(y, u=np.column_stack([u1[:n + 12, 0], u2]), model="AAA"), r["both"],
               table_tol())


def test_missing():
    # Missing values in the middle (DESIGN.md of the R package, decision 17)
    r = ref("ets_missing")
    y = load_data("airpas")[:120].copy()
    y.iloc[49:55] = np.nan
    tol = table_tol(par=1e-3, fore=1e-4, comp=1e-4)   # MAM: beta at its limit, as test_mam
    expect_ets(ETS(y, model="MAM"), r["mam"], tol)
    expect_ets(ETS(y), r["auto"], tol)


def test_short():
    # Too few data for ETS: Holt-Winters (decision 24 of the R package)
    r = ref("ets_short")
    y5 = annual(load_data("USgdp"))[:5]
    expect_ets(ETS(y5), r["auto"], table_tol())
    expect_ets(ETS(y5, model="AAN"), r["aan"], table_tol())
    # AAA with 15 months: alpha at 1 and a flat sum of squares; in the MATLAB
    # version (GitHub Actions) beta differed 4e-6 and truep, p, v and yForV up
    # to 7e-6 on average
    expect_ets(ETS(logy("airpas")[:15], model="AAA"), r["short_seasonal"],
               table_tol(par=1e-5, fore=1e-5, comp=1e-5))


# ---- bootstrap ------------------------------------------------------------------

def test_bootstrap():
    # The simulations use Armadillo's generator, seeded from numpy's: they do
    # not match R's draws. With bootstrap, yFor and yForV are the mean and the
    # variance of the simulations: they are compared statistically; everything
    # else, with R.
    r = ref("ets_bootstrap")
    y = logy("gdp")
    np.random.seed(1)
    m = ETS(y, model="AAN", bootstrap=True, nSimul=2000)
    expect_ets(m, r, table_tol(fore=np.inf))
    assert isinstance(m.ySimul, pd.DataFrame)
    assert m.ySimul.index.equals(m.yFor.index)
    sims = m.ySimul.to_numpy()
    np.testing.assert_allclose(m.yFor.to_numpy(), sims.mean(axis=1), rtol=1e-10)
    ryFor = np.ravel(r["yFor"])
    ryForV = np.ravel(r["yForV"])
    # two means of 2000 draws: standard error of their difference
    se = np.sqrt(2 * ryForV / 2000)
    assert np.all(np.abs(m.yFor.to_numpy() - ryFor) < 5 * se)
    # two variances of 2000 draws: relative standard error about 0.03 each
    assert np.all(np.abs(m.yForV.to_numpy() / ryForV - 1) < 0.25)
    # numpy.random.seed makes the simulations reproducible
    np.random.seed(1)
    m2 = ETS(y, model="AAN", bootstrap=True, nSimul=2000)
    pd.testing.assert_frame_equal(m2.ySimul, m.ySimul)
    np.random.seed(2)
    m3 = ETS(y, model="AAN", bootstrap=True, nSimul=2000)
    assert not np.array_equal(m3.ySimul.to_numpy(), sims)


# ---- methods --------------------------------------------------------------------

def test_methods(capsys):
    r = ref("ets_default")
    y = logy("airpas")
    m = ETS(y)
    # print and summary print the table, as print and summary in R
    print(m)
    out = capsys.readouterr().out
    expect_text(lines(out), list(r["text"]), 1e-3, 1e-4)
    m.summary()
    assert capsys.readouterr().out == out
    assert repr(m) + "\n" == out
    # fitted and residuals are the components Fit and Error
    pd.testing.assert_series_equal(m.fitted(), m.comp["Fit"])
    pd.testing.assert_series_equal(m.residuals(), m.comp["Error"])
    pd.testing.assert_series_equal(m.v, m.comp["Error"])
    # without components, they are estimated first
    m0 = ETSsetup(y)
    pd.testing.assert_series_equal(m0.fitted(), m.comp["Fit"])
    pd.testing.assert_series_equal(m0.residuals(), m.comp["Error"])
    # print of an object not validated validates it (as print in R)
    expect_text(lines(repr(m0)), list(r["text"]), 1e-3, 1e-4)
    assert m0.table == []
    # plot: one panel per component
    fig = m0.plot()
    assert [ax.get_ylabel() for ax in fig.axes] == list(r["compNames"])
    assert fig._suptitle.get_text() == "Time Series Decomposition"
    matplotlib.pyplot.close(fig)


def test_verbose(capsys):
    y = logy("gdp")
    ETS(y, model="AAN", verbose=True)
    assert "Model: ETS(A,A,N)" in capsys.readouterr().out
    ETS(y, model="AAN")
    assert capsys.readouterr().out == ""


def test_unchanged():
    # The verbs return a copy: the input object is not changed (as in R)
    y = logy("gdp")
    y0 = y.copy()
    m0 = ETSsetup(y)
    saved = copy.deepcopy(m0)
    for f in (ETSestim, ETSvalidate, ETScomponents):
        f(m0)
    m0.fitted()
    repr(m0)
    for k, v in vars(saved).items():
        w = getattr(m0, k)
        if isinstance(v, (pd.Series, pd.DataFrame)):
            assert v.equals(w), k
        else:
            assert np.array_equal(np.asarray(v, dtype=object), np.asarray(w, dtype=object)), k
    pd.testing.assert_series_equal(y, y0)


def test_fields():
    # The attributes are the fields of the R list, in its order (lambda_ for
    # lambda)
    m = ETSsetup(logy("gdp"))
    assert list(vars(m)) == [
        "y", "u", "model", "s", "h", "p0", "criterion", "lambda_", "armaIdent", "identAll",
        "forIntervals", "bootstrap", "nSimul", "verbose", "alphaL", "betaL", "gammaL", "phiL",
        "criteria", "yFor", "yForV", "comp", "ySimul", "table", "p", "truep", "v"]
    assert isinstance(m, ETS) and isinstance(ETS(logy("gdp"), model="ANN"), ETS)


# ---- errors ---------------------------------------------------------------------

def test_errors():
    r = ref("ets_errors")
    y = load_data("airpas")

    def expect_error(f, msg):
        with pytest.raises(UCompError) as e:
            f()
        assert str(e.value) == msg[0]

    expect_error(lambda: ETS(y, model="MXM"), r["model"])
    expect_error(lambda: ETSsetup(y, alphaL=[0.5, 0.2]), r["alphaL"])
    expect_error(lambda: ETSsetup(y, betaL=[0.5, 0.2]), r["betaL"])
    expect_error(lambda: ETSsetup(y, gammaL=[0.5, 0.2]), r["gammaL"])
    expect_error(lambda: ETSsetup(y, phiL=[0.9, 0.8]), r["phiL"])
    expect_error(lambda: ETSsetup(y, s=52), r["period"])
    expect_error(lambda: ETS(y - 1000, model="MNN"), r["negative"])
    y5 = annual(load_data("USgdp"))[:5]
    expect_error(lambda: ETS(y5, model="AAN", u=np.arange(1, 11)), r["tooshort"])
    # only in Python: y without a frequency, or not a series
    yd = pd.Series(np.arange(1.0, 101), index=pd.period_range("2020-01-01", periods=100, freq="D"))
    with pytest.raises(UCompError, match="supply s"):
        ETSsetup(yd)
    assert ETSsetup(yd, s=7).s == 7
    with pytest.raises(UCompError):
        ETSsetup(pd.concat([y, y], axis=1))
    with pytest.raises(UCompError):
        ETSsetup("a")
    assert issubclass(UCompError, ValueError)
    assert UComp.UCompError is UCompError
