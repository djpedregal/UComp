"""UC, UCsetup, UCforecast, UCestim, UCvalidate, UCcomponents, UCfilter,
UCsmooth, UCdisturb, UCcommand, UChp, getp0, coef and the methods of the
UComp class, against the references written by reference/make_reference.R
(topic "uc"), case by case, as MATLAB/tests/test_uc.m.

Tolerances (uc_tol, see helpers.expect_uc): UC estimates with a numerical
gradient, and another compiler and BLAS make the optimizer stop at slightly
different points of a flat likelihood (|Grad| about 1e-6 in the tables).
Measured in the MATLAB version: the criteria differ up to 3e-6, p and coef
up to 5e-4 (without the variances at zero, see expect_p), covp up to 6e-4,
the forecasts and their variances up to 3e-4, and the variances of the
states and components (P, compV) up to 3e-4. The numbers of the printed
tables, as in test_ets, but the Q statistics of the innovations amplify the
differences (Q(1) 1.5509 in MATLAB and 1.5539 in R). Some cases were left out
of the references because R and MATLAB stop at different local optima or
with different messages (MATLAB/DESIGN.md, "UC (fase 4)").
"""

import copy
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from conftest import expect_ref, ref
from helpers import expect_p, expect_text, expect_uc, lines, r_start

import UComp
from UComp import (UC, UChp, UCcommand, UCcomponents, UCdisturb, UCestim, UCfilter, UCforecast,
                   UComp as UCompClass, UCompError, UCompWarning, UCsetup, UCsmooth, UCvalidate,
                   coef, getp0, load_data)

matplotlib.use("Agg")


def uc_tol(**kw):
    """See the header of this file for the reasons and the measured
    differences."""
    tol = dict(crit=1e-5, par=1e-3, covp=1e-3, fore=1e-3, comp=1e-3, textRel=2e-3,
               textAbs=1e-3)
    tol.update(kw)
    return tol


def la():
    return np.log(load_data("airpas"))


def li():
    """log(ipi): rw/equal/arma(0,0) in test_forecast, test_steps, test_methods,
    test_tsdiag, test_print_plot and test_unchanged."""
    return np.log(load_data("ipi"))


def logy(name):
    return np.log(load_data(name))


def yna():
    """log(airpas) to December 2010 with missing values at 1:5 and 100:105."""
    y = la().loc[:"2010-12"].copy()
    y.iloc[np.r_[0:5, 99:105]] = np.nan
    return y


def expect_first(x, info, msg):
    assert r_start(x.index) == list(info["start"]), msg + " (first date)"


# ---- examples of the help pages -------------------------------------------------

def test_default():
    # UC(log(airpas)): identification
    expect_uc(UC(la()), ref("uc_default"), uc_tol())


def test_model():
    # The help example is llt/different/arma(0,0): R and MATLAB stop at
    # different local optima there (log-likelihoods 40.14 and 40.43), so the
    # reference is rw/different/arma(0,0) (reference/make_reference.R)
    expect_uc(UC(la(), model="rw/different/arma(0,0)"), ref("uc_model"), uc_tol())


def test_forecast():
    # rw/equal/arma(0,0) of log(ipi) here and in test_steps, test_methods,
    # test_tsdiag and test_print_plot: every variance far from the zero-variance
    # rule of the core (reference/make_reference.R). Not log(airpas): with
    # llt/equal/arma(0,0) the slope variance goes to zero on a flat likelihood
    # (39.49 for 40.14 in R with MATLAB R2023b), and with rw/equal/arma(0,0)
    # the irregular is not identified and the macOS arm64 wheel removed it
    expect_uc(UCforecast(li(), model="rw/equal/arma(0,0)"), ref("uc_forecast")["forecast"],
              uc_tol())


# ---- UCsetup, then each verb -----------------------------------------------------

def test_steps(capsys):
    r = ref("uc_steps")
    tol = uc_tol()
    m0 = UCsetup(li(), model="rw/equal/arma(0,0)")
    expect_uc(m0, r["setup"], tol)
    m1 = UCestim(m0)
    expect_uc(m1, r["estim"], tol)
    expect_uc(UCvalidate(m1, printScreen=False), r["validate"], tol)
    expect_uc(UCcomponents(m1), r["components"], tol)
    expect_uc(UCfilter(m1), r["filter"], tol)
    expect_uc(UCsmooth(m1), r["smooth"], tol)
    expect_uc(UCdisturb(m1), r["disturb"], tol)
    assert capsys.readouterr().out == ""
    # UCvalidate prints the table (cat(table) in R)
    UCvalidate(m1)
    expect_text(lines(capsys.readouterr().out), list(r["validate_text"]), tol["textRel"],
                tol["textAbs"], "UCvalidate")
    # UCcommand is the function behind the verbs
    expect_uc(UCcommand("forecast", m0), r["estim"], tol)


# ---- methods ---------------------------------------------------------------------

def test_methods():
    r = ref("uc_methods")
    tol = uc_tol()
    y = li()
    mu = UC(y, model="rw/equal/arma(0,0)")
    m1 = UCestim(UCsetup(y, model="rw/equal/arma(0,0)"))
    ll = mu.logLik()
    expect_ref(ll, r["logLik"], tol["crit"])
    assert isinstance(ll, float) and ll.df == r["df"][0] and ll.nobs == r["nobs"][0]
    assert repr(ll).startswith("'log Lik.' ") and repr(ll).endswith("(df=%d)" % ll.df)
    expect_ref(mu.AIC(), r["AIC"], tol["crit"])
    expect_ref(mu.BIC(), r["BIC"], tol["crit"])
    # coef is p, with its names
    pd.testing.assert_series_equal(coef(mu), mu.p)
    expect_p(coef(mu), r["coef"], tol["par"], "coef")
    expect_p(coef(m1), r["coef_estim"], tol["par"], "coef of UCestim")
    expect_ref(mu.residuals(), r["residuals"], tol["comp"])
    expect_ref(m1.residuals(), r["residuals_estim"], tol["comp"])
    expect_ref(mu.fitted(), r["fitted"], tol["comp"])
    # R stops: fitted.UComp refers to an object x that does not exist
    with pytest.raises(UCompError) as e:
        m1.fitted()
    assert str(e.value) == r["fitted_estim"][0]
    p = mu.predict()
    expect_ref(p, r["predict"], tol["fore"])
    assert list(p.columns) == ["frcst", "lower", "upper"]
    expect_first(p, r["predictTime"], "predict")
    expect_ref(mu.predict(level=0.8), r["predict_level"], tol["fore"])
    expect_ref(mu.predict(n_ahead=6), r["predict_h"], tol["fore"])
    p = mu.predict(newdata=y.loc[:"2010-12"])
    expect_ref(p, r["predict_new"], tol["fore"])
    expect_first(p, r["predict_newTime"], "predict, newdata")


def test_tsdiag():
    # The numbers of the three plots: acf(v, na.action = na.pass) and the p
    # values of Box.test(v, i, "Ljung-Box"), i = 1, ..., gof_lag
    r = ref("uc_tsdiag")
    y = li()
    m1 = UCestim(UCsetup(y, model="rw/equal/arma(0,0)"))
    v = UCfilter(m1).v
    fig = m1.tsdiag()
    ax = fig.axes
    assert [a.get_title() for a in ax] == ["Standardized Residuals", "ACF of Residuals",
                                           "p values for Ljung-Box statistic"]

    def tops(a):
        return np.array([s[1][1] for s in a.collections[0].get_segments()])

    expect_ref(tops(ax[0]), v.to_numpy(), 1e-12)
    # the acf of the innovations, with their tolerance in test_steps (1.6e-4
    # with rw/equal in the MATLAB version)
    expect_ref(tops(ax[1]), r["acf"], uc_tol()["comp"])
    # the p values amplify the differences of the acf: 5.7e-4 on average here
    # (p 1e-4 and the acf 4e-5 from R)
    expect_ref(ax[2].lines[0].get_ydata(), r["pval"], 2e-3)
    matplotlib.pyplot.close(fig)
    fig = m1.tsdiag(gof_lag=5)
    expect_ref(fig.axes[2].lines[0].get_ydata(), r["pval5"], 2e-3)
    matplotlib.pyplot.close(fig)
    assert r["estim"][0] == "ok"
    # R stops when u is NULL (objects of UC without inputs)
    assert r["uc"][0] == "error"
    with pytest.raises(UCompError, match="argument is of length zero"):
        UC(y, model="rw/equal/arma(0,0)").tsdiag()


def test_print_plot(capsys):
    # print and summary validate the model and print its table (estimating
    # again, as print.UComp in R); plot shows the components
    m = UC(li(), model="rw/equal/arma(0,0)")
    print(m)
    out = capsys.readouterr().out
    assert out == " ".join(m.table).rstrip("\n") + "\n"
    m.summary()
    assert capsys.readouterr().out == out
    fig = UCsetup(li(), model="rw/equal/arma(0,0)").plot()
    assert [a.get_ylabel() for a in fig.axes] == list(m.comp.columns)
    assert fig._suptitle.get_text() == "Time Series Decomposition"
    matplotlib.pyplot.close(fig)


# ---- other series and options ----------------------------------------------------

def test_numeric():
    # Numeric vector with periods (seas is 1, frequency() of a vector in R):
    # results without dates, as in R
    m = UC(la().to_numpy()[:120], model="llt/equal/arma(0,0)", h=12, periods=12 / np.arange(1, 7))
    expect_uc(m, ref("uc_numeric"), uc_tol())
    assert isinstance(m.yFor, np.ndarray) and m.yFor.shape == (12,)
    assert isinstance(m.comp, pd.DataFrame)


def test_disturb_numeric():
    # UCdisturb of a numeric vector: as R, eta has as many columns as states
    # (13), the 240 disturbances recycled, with R's warning (MATLAB/DESIGN.md,
    # "Posibles errores de R")
    r = ref("uc_disturb_numeric")
    m = UCsetup(la().to_numpy()[:120], model="llt/equal/arma(0,0)", periods=12 / np.arange(1, 7))
    with pytest.warns(UCompWarning) as w:
        m = UCdisturb(m)
    assert [str(x.message) for x in w] == list(r["warning"])
    assert m.eta.shape == r["eta"].shape
    expect_ref(m.eta, r["eta"], uc_tol()["comp"])
    expect_ref(m.eps, r["eps"], uc_tol()["comp"])


def test_annual():
    # log(aggregate(USgdp, nfrequency = 1)): sums of the complete years, with
    # llt/none/none. Not the identification (R chooses dt/none/none/none and
    # MATLAB R2022b dt/none/none/arma(0,0), 167.42 for 166.60), nor
    # rw/none/arma(0,0) (with a single state R returns a and P without ts),
    # nor llt/none/arma(0,0) (irregular variance on its bound)
    y = load_data("USgdp")
    ya = np.log(y.groupby(y.index.asfreq("Y")).sum())
    expect_uc(UC(ya, model="llt/none/none"), ref("uc_annual"), uc_tol())


def test_inputs():
    # A step from observation 150, with future values (h from u)
    y = logy("sales")
    u = (np.arange(1, y.size + 13) >= 150).astype(float).reshape(-1, 1)
    expect_uc(UC(y, u=u, model="llt/equal/arma(0,0)"), ref("uc_inputs"), uc_tol())


def test_missing():
    # Missing values at the start (the results start at the first
    # observation) and in the middle. Q(1) of the printed table: 1.5497 with
    # MATLAB R2022b and 1.5539 in R
    expect_uc(UC(yna(), model="llt/equal/arma(0,0)"), ref("uc_missing"), uc_tol(textRel=5e-3))


def test_options():
    r = ref("uc_options")
    tol = uc_tol()
    y = load_data("airpas")
    # Q(1) of the table: 1.7145 for 1.7100 with Ubuntu's OpenBLAS (sdist job in
    # GitHub Actions), 2.6e-3 relative
    expect_uc(UC(y.loc[:"2010-12"], model="llt/equal/arma(0,0)", lambda_=None), r["boxcox"],
              uc_tol(textRel=5e-3))
    # Cycle with its period estimated: covp is the inverse of a numerical
    # hessian, and its terms of the cycle differed by a factor of 2 in MATLAB
    # with the same parameters to 1e-4. They are not compared (inf), only where
    # the missing values are
    expect_uc(UC(logy("USgdp"), model="llt/-20/none/arma(0,0)"), r["cycle"],
              uc_tol(covp=np.inf))
    expect_uc(UC(yna(), model="llt/equal/arma(0,0)", outlier=4), r["outlier"], tol)
    # Not log(gdp) with llt/equal/? (another optimum in MATLAB). covp (inverse
    # of a numerical hessian) differed from R by 1.4e-3 to 8.2e-3 on average
    expect_uc(UC(logy("ipi"), model="rw/equal/?", arma=True), r["arma"], uc_tol(covp=2e-2))
    expect_uc(UC(logy("USgdp"), criterion="bic"), r["bic"], tol)
    g = logy("gdp")
    expect_uc(UC(g, stepwise=True, tTest=True), r["stepwise"], tol)
    expect_uc(UC(g, trendOptions="rw/llt"), r["trendOptions"], tol)


def test_verbose(capsys):
    # UC with verbose prints the progress (the core) and the table (cat(table))
    y = la()
    m = UC(y, model="llt/equal/arma(0,0)", verbose=True)
    out = capsys.readouterr().out
    assert out.strip().endswith(" ".join(m.table).strip())
    assert m.verbose
    UC(y, model="llt/equal/arma(0,0)")
    assert capsys.readouterr().out == ""


def test_hp():
    # UChp: lambda is not used, as in R (MATLAB/DESIGN.md, "Posibles errores de R")
    r = ref("uc_hp")
    y = load_data("USgdp")
    h = UChp(y)
    expect_ref(h, r["hp"], 1e-6)
    expect_first(h, r["time"], "UChp")
    assert bool(r["same"][0])
    pd.testing.assert_series_equal(UChp(y, 100), h)


def test_unchanged():
    # The verbs return a copy: the input object is not changed (as in R)
    m0 = UCsetup(li(), model="rw/equal/arma(0,0)")
    saved = copy.deepcopy(m0)
    for f in (UCestim, UCcomponents, UCfilter, UCsmooth, UCdisturb):
        f(m0)
    UCvalidate(m0, printScreen=False)
    UCcommand("all", m0)
    coef(m0)
    m0.residuals()
    assert list(vars(m0)) == list(vars(saved))
    for k, v in vars(saved).items():
        w = getattr(m0, k)
        if isinstance(v, (pd.Series, pd.DataFrame)):
            assert v.equals(w), k
        else:
            assert np.array_equal(np.asarray(v, dtype=object), np.asarray(w, dtype=object),
                                  equal_nan=False) or (np.size(v) == 1 and np.isnan(v)
                                                       and np.isnan(w)), k
    # absent fields are None, as NULL in R
    assert m0.hidden is None and m0.compV is None
    with pytest.raises(AttributeError):
        m0.nonexistent


# ---- errors ----------------------------------------------------------------------

def test_errors(capsys):
    r = ref("uc_errors")
    y = la()

    def expect_error(f, msg):
        with pytest.raises(UCompError) as e:
            f()
        assert str(e.value) == msg[0]

    expect_error(lambda: UCsetup(y.to_numpy()), r["periods"])
    ys = y.copy()
    ys.iloc[::10] = np.nan
    expect_error(lambda: UCsetup(ys), r["consecutive"])
    # Invalid model: the core prints its message and the model is "error"
    capsys.readouterr()
    me = UC(y, model="xxx/equal/arma(0,0)")
    assert me.model == r["model"][0]
    assert lines(capsys.readouterr().out) == list(r["model_text"])
    expect_error(lambda: repr(me), r["print"])
    expect_error(lambda: UCestim(me), r["estim"])
    # getp0 always stops in R (MATLAB/DESIGN.md, "Posibles errores de R")
    expect_error(lambda: getp0(y, model="llt/equal/arma(0,0)"), r["getp0"])
    expect_error(lambda: getp0(y, model="llt/?/arma(0,0)"), r["getp0_ask"])
    # only in Python: a series with dates of unknown frequency and no periods
    yd = pd.Series(np.arange(1.0, 101), index=pd.period_range("2020-01-01", periods=100, freq="D"))
    with pytest.raises(UCompError, match="supply periods"):
        UCsetup(yd)
    assert isinstance(UCsetup(yd, periods=7), UCompClass)
    assert UComp.coef is coef
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        UCsetup(y)
