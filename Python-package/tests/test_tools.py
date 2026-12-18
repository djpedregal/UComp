"""box_cox, inv_box_cox, auxInvBoxCox, invBoxCox, Accuracy, slide, slideAux,
plotSlide and the diagnostic tools (sumStats, ident, gaussTest, cusum,
varTest, plotBar, plotAcfPacf, tsDisplay, tests), against the references
written by reference/make_reference.R (topic "tools"), as
MATLAB/tests/test_tools.m.

None of these needs an optimizer, so the numbers are compared at 1e-10 or
1e-12 (exact up to rounding), the printed text exactly, and the plots by the
numbers of the objects drawn (R: the layers of the ggplot objects, read with
ggplot_build).
"""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from conftest import expect_ref, ref
from helpers import expect_text

from UComp import (ETS, Accuracy, UCompError, UCompWarning, auxInvBoxCox, box_cox, cusum,
                   gaussTest, ident, inv_box_cox, invBoxCox, load_data, plotAcfPacf, plotBar,
                   plotSlide, slide, slideAux, sumStats, tsDisplay, varTest)
from UComp import tests as run_tests  # (pytest would collect a function called tests)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def by_gid(fig, gid):
    """The objects of the figure with that gid, in drawing order."""
    return [a for ax in fig.axes for a in ax.get_children() if a.get_gid() == gid]


def tops(collection):
    """x and y of the tops of the vertical lines of a vlines collection."""
    seg = collection.get_segments()
    return np.array([s[0][0] for s in seg]), np.array([s[1][1] for s in seg])


def expect_error(f, msg):
    with pytest.raises(UCompError) as e:
        f()
    assert str(e.value) == str(np.ravel(msg)[0])


def expect_table(actual, expected, msg):
    """A data.frame of R, with numbers and strings."""
    assert list(actual.columns) == list(expected.columns), msg + " (names)"
    for c in expected.columns:
        if pd.api.types.is_numeric_dtype(expected[c]):
            expect_ref(actual[c], expected[c], 1e-12)
        else:
            assert list(actual[c].astype(str)) == list(expected[c].astype(str)), msg + " " + c


def yna():
    """log(airpas) with missing values at 1:3, 50, 51 and 140:144 (R)."""
    y = np.log(load_data("airpas"))
    y.iloc[np.r_[0:3, 49, 50, 139:144]] = np.nan
    return y


# ---- Box-Cox ---------------------------------------------------------------------

def test_boxcox():
    r = ref("tools_boxcox")
    y = load_data("airpas")
    ya = y.to_numpy()
    for c in r["boxcox"]:
        lam = float(c["lambda"][0])
        expect_ref(box_cox(ya, lam), c["bc"], 1e-12)
        expect_ref(inv_box_cox(box_cox(ya, lam), lam), c["inv"], 1e-12)
    # Series keep their dates
    z = box_cox(y, 0.5)
    assert isinstance(z, pd.Series) and z.index.equals(y.index)
    expect_ref(z, r["boxcox"][1]["bc"], 1e-12)
    expect_ref(inv_box_cox(z, 0.5), ya, 1e-12)
    # lambda 1 returns a copy
    z = box_cox(ya, 1)
    z[0] = -1
    assert ya[0] != -1
    for c in r["aux"]:
        lam = float(c["lambda"][0])
        expect_ref(auxInvBoxCox(np.log(ya), lam), c["y"], 1e-12)
    v = np.log(ya[:24])
    out = invBoxCox(v, np.repeat(0.01, 24), 0.5)
    assert isinstance(out, pd.DataFrame) and list(out.columns) == ["y", "conf-", "conf+"]
    expect_ref(out, r["vector"], 1e-12)
    expect_ref(invBoxCox(v, np.arange(1, 25) / 100, 0, const=1.5), r["vector_const"], 1e-12)
    # a ts in R (a Series here) gives a list (a dict)
    yt = pd.Series(v, index=y.index[:24])
    out = invBoxCox(yt, np.repeat(0.01, 24), 0.5)
    assert isinstance(out, dict) and list(out) == list(r["ts"])
    for k in out:
        assert out[k].index.equals(yt.index)
        expect_ref(out[k], r["ts"][k], 1e-12)


# ---- Accuracy --------------------------------------------------------------------

def accuracy_forecasts(y):
    """Seasonal naive, naive and mean forecasts of the last 24 months of
    airpas, with their standard deviations."""
    yt = y.loc[:"2020-12"].to_numpy()
    n = yt.size
    h = 24
    idx = pd.period_range("2021-01", periods=h, freq="M")
    pyt = pd.DataFrame({"snaive": yt[n - 12 + np.arange(h) % 12], "naive": np.repeat(yt[-1], h),
                        "mean": np.repeat(yt.mean(), h)}, index=idx)
    k = np.sqrt(np.arange(1, h + 1))
    sdt = pd.DataFrame({"snaive": k * 40, "naive": k * 50, "mean": np.repeat(100.0, h)},
                       index=idx)
    return pyt, sdt


def accuracy_arrays():
    Y3 = np.column_stack([load_data(n).to_numpy()[:120] for n in ("airpas", "USgdp", "ipi")])
    P3 = np.full((12, 3, 3), np.nan)
    S3 = P3.copy()
    for k in range(3):
        yk = Y3[:108, k]
        P3[:, :, k] = np.column_stack([yk[96:108], np.repeat(yk[-1], 12), np.repeat(yk.mean(), 12)])
        S3[:, :, k] = np.abs(P3[:, :, k]) * 0.05 * (k + 1)
    return P3, Y3, S3


def test_accuracy():
    r = ref("tools_accuracy")
    y = load_data("airpas")
    pyt, sdt = accuracy_forecasts(y)
    t = Accuracy(pyt, y)
    expect_ref(t, r["ts"], 1e-10)
    assert list(t.index) == ["snaive", "naive", "mean"]
    assert list(t.columns) == ["Bias", "MAE", "Bias+MAE", "RMSE", "MASE", "RMSSE"]
    t = Accuracy(pyt, y, sdt)
    expect_ref(t, r["ts_std"], 1e-10)
    assert list(t.index) == list(r["ts_names"][0])
    assert list(t.columns) == list(r["ts_names"][1])
    expect_ref(Accuracy(pyt, y, sdt, pval=80), r["ts_std80"], 1e-10)
    expect_ref(Accuracy(pyt, y, s=4), r["ts_s4"], 1e-10)
    expect_ref(Accuracy(pyt, y, sdt, collectFun=np.median), r["ts_median"], 1e-10)
    expect_ref(Accuracy(pyt.iloc[:6], y, sdt.iloc[:6]), r["short"], 1e-10)
    expect_ref(Accuracy(pyt, y.loc[:"2022-03"]), r["cutY"], 1e-10)
    # One method: a DataFrame with one column (a ts with one column in R); a
    # vector (a Series or a 1-D array) is an error, as in R
    expect_ref(Accuracy(pyt[["snaive"]], y), r["ts_one"], 1e-10)
    expect_error(lambda: Accuracy(pyt["snaive"], y), r["err_vector"])
    expect_error(lambda: Accuracy(pyt["snaive"].to_numpy(), y.to_numpy()), r["err_vector"])
    # without dates the last h values of y are the actual ones, as in R (the
    # forecasts are cut at the end of airpas, Sep 2022, by hand)
    k = int((pyt.index <= y.index[-1]).sum())
    expect_ref(Accuracy(pyt[["snaive"]].to_numpy()[:k], y.to_numpy(), s=12), r["ts_one"], 1e-10)
    # h x methods x series arrays
    P3, Y3, S3 = accuracy_arrays()
    expect_ref(Accuracy(P3, Y3, S3, s=12), r["array"], 1e-10)
    expect_ref(Accuracy(P3, Y3, S3, s=12, collectFun=np.median), r["array_median"], 1e-10)
    Y3na = Y3.copy()
    Y3na[114, 1] = np.nan
    expect_ref(Accuracy(P3, Y3na, S3, s=12), r["array_na"], 1e-10)
    t = Accuracy(P3, Y3[108:120], s=12)
    expect_ref(t, r["nOnlyH"], 1e-10)
    assert list(t.columns) == list(r["nOnlyH_names"])
    # Errors
    expect_error(lambda: Accuracy(pyt, y, sdt, pval=100), r["err_pval"])
    expect_error(lambda: Accuracy(pyt, y, sdt.iloc[:, :2]), r["err_std"])
    late = pyt.iloc[:12].copy()
    late.index = pd.period_range("2030-01", periods=12, freq="M")
    expect_error(lambda: Accuracy(late, y), r["err_dates"])
    expect_error(lambda: Accuracy(P3, Y3[109:120], s=12), r["err_short"])
    # the inputs are not changed
    pyt2, _ = accuracy_forecasts(y)
    assert pyt.equals(pyt2)


# ---- slide and plotSlide ---------------------------------------------------------

def ff(y, h):
    """forecFun of the references: mean and naive of a series (it fails with
    anything else, as stopifnot(is.numeric(y)) in R)."""
    if not isinstance(y, (pd.Series, np.ndarray)):
        raise TypeError("not a series")
    v = np.asarray(y, dtype=float)
    return pd.DataFrame({"mean": np.repeat(v.mean(), h), "naive": np.repeat(v[-1], h)})


def fl(x, h):
    """forecFun for lists: the series and a constant to add."""
    v = np.asarray(x[0], dtype=float)
    return np.column_stack([np.repeat(v.mean() + x[1], h), np.repeat(v[-1] + x[1], h)])


def fl_plus(x, h, k):
    return fl(x, h) + k


def ef(f, y):
    """errorFun of the references: forecasts minus the last values of y."""
    return f - np.asarray(y, dtype=float)[-len(f):]


def test_slide():
    r = ref("tools_slide")
    y = load_data("airpas")
    b = np.log(y) * 100
    py = slide(y, 600, ff, h=6)
    expect_ref(py, r["vector"], 1e-12)
    assert py.shape == (6, 40, 2, 1)
    assert py.methods == list(r["methods"])
    expect_ref(slide(y, 600, ff, h=6, step=2), r["step"], 1e-12)
    expect_ref(slide(y, 600, ff, h=6, window=24), r["window"], 1e-12)
    expect_ref(slide(y.to_numpy(), 600, ff, h=6), r["numeric"], 1e-12)
    y2 = np.column_stack([y.to_numpy(), b.to_numpy()])
    s2 = slide(y2, 600, ff, h=6, step=2)
    expect_ref(s2, r["matrix"], 1e-12)
    expect_ref(slide(pd.DataFrame(y2, index=y.index), 600, ff, h=6, step=2), r["matrix"], 1e-12)
    s3 = slide([y, b], 600, ff, h=12, step=3)
    expect_ref(s3, r["list"], 1e-12)
    ll = [[y, 10], [b, -5]]
    expect_ref(slide(ll, 600, fl, h=12, step=3), r["listlist"], 1e-12)
    # extra arguments for forecFun, by position and by name
    expect_ref(slide(ll, 600, fl_plus, 2, h=12, step=3), r["listlist"] + 2, 1e-12)
    expect_ref(slide(ll, 600, fl_plus, h=12, step=3, k=2), r["listlist"] + 2, 1e-12)
    # slideAux, for one series
    expect_ref(slideAux([y], 600, ff, 6), r["vector"][..., 0], 1e-12)
    # the first origin uses the whole series, as in R (MATLAB/DESIGN.md)
    assert abs(py[0, 0, 0, 0] - y.mean()) < 1e-9
    # errors of R
    with pytest.raises(UCompError, match="wrong sign in 'by' argument"):
        slide(y, 640, ff, h=6)
    with pytest.raises(UCompError, match="number of items to replace"):
        slide([y, b.iloc[:-1]], 600, ff, h=6)


def test_slide_parallel():
    r = ref("tools_slide")
    y = load_data("airpas")
    y2 = np.column_stack([y.to_numpy(), np.log(y.to_numpy()) * 100])
    s2 = slide(y2, 600, ff, h=6, step=2, parallel=True)
    expect_ref(s2, r["matrix"], 1e-12)
    assert s2.methods == ["mean", "naive"]


def test_plotSlide():
    r = ref("tools_slide")
    y = load_data("airpas")
    b = np.log(y) * 100
    py = slide(y, 600, ff, h=6)
    expect_ref(plotSlide(py, y, 600, 1, ef), r["plot_vector"], 1e-12)
    ax = plt.gcf().axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["mean", "naive"]
    assert len(ax.get_lines()) == 2
    y2 = np.column_stack([y.to_numpy(), b.to_numpy()])
    s2 = slide(y2, 600, ff, h=6, step=2)
    expect_ref(plotSlide(s2, y2, 600, 2, ef), r["plot_matrix"], 1e-12)
    s3 = slide([y, b], 600, ff, h=12, step=3)
    expect_ref(plotSlide(s3, [y, b], 600, 3, ef, collectFun=np.median), r["plot_list"], 1e-12)
    expect_ref(plotSlide(s3, [[y, 10], [b, -5]], 600, 3, ef), r["plot_listlist"], 1e-12)
    # errorFun by name after the default step, as in R
    expect_ref(plotSlide(py, y, 600, errorFun=ef), r["plot_vector"], 1e-12)
    with pytest.raises(UCompError, match='argument "errorFun" is missing, with no default'):
        plotSlide(py, y, 600)


# ---- diagnostic tools ------------------------------------------------------------

def test_sumStats():
    r = ref("tools_diag")
    y = load_data("airpas")
    t = sumStats(y)
    expect_ref(t, r["sumStats"], 1e-12)
    assert list(t.columns) == ["Serie 1"]
    names = [s[:21].strip() for s in r["sumStats_text"][1:]]
    assert [s.strip() for s in t.index] == names
    expect_ref(sumStats(yna()), r["sumStats_na"], 1e-12)
    expect_ref(sumStats(y.to_numpy(), 2), r["sumStats_dec"], 1e-12)


def test_ident():
    r = ref("tools_diag")
    y = load_data("airpas")
    t = ident(y, runFromTests=True)
    expect_table(t, r["ident"], "ident")
    assert list(t.index) == list(range(1, 38))
    expect_table(ident(yna(), runFromTests=True), r["ident_na"], "ident with NaN")
    # nPar = 2: no degrees of freedom left for lag 1 (NaN, R warns) and 2
    with pytest.warns(UCompWarning, match="NaNs produced"):
        t = ident(y.to_numpy(), nCoef=10, nPar=2, runFromTests=True)
    expect_table(t, r["ident_par"], "ident with nPar")
    # one coefficient (R ran its PACF loop over 1:0 before the fix of 2026-12-18)
    t = ident(np.log(load_data("airpas").to_numpy())[:40], nCoef=1, runFromTests=True)
    expect_table(t, r["ident_one"], "ident with one coefficient")
    # the plot: the ACF and PACF (not rounded) and the seasonal lags (the
    # reference is the ACF rounded to 3 decimals: R does not give it
    # otherwise)
    ident(y)
    fig = plt.gcf()
    assert len(fig.axes) == 2
    bars = by_gid(fig, "bars")
    expect_ref(np.round(tops(bars[0])[1], 3), r["acf_plot"]["y"], 1e-12)
    expect_ref(np.round(tops(bars[1])[1], 3), r["pacf_plot"]["y"], 1e-12)
    x, top = tops(by_gid(fig, "seasonal")[0])
    expect_ref(np.round(top, 3), r["acf_seas"]["y"], 1e-12)
    expect_ref(x, r["acf_seas"]["x"], 1e-12)


def test_gaussTest():
    r = ref("tools_diag")
    x = ref("tools_samples")
    for name, expected in r["shapiro"].items():
        s = gaussTest(x[name], runFromTests=True)
        expect_ref([s["W"], s["p_value"]], expected, 1e-12)
    s = gaussTest(yna(), runFromTests=True)
    expect_ref([s["W"], s["p_value"]], r["shapiro_na"], 1e-12)
    expect_error(lambda: gaussTest([1, 2]), r["shapiro_small"])
    expect_error(lambda: gaussTest(np.repeat(3.0, 10)), r["shapiro_equal"])
    # the plots
    fig = gaussTest(load_data("airpas"))
    h = by_gid(fig, "histogram")
    expect_ref([p.get_x() for p in h], r["hist"]["xmin"], 1e-12)
    expect_ref([p.get_x() + p.get_width() for p in h], r["hist"]["xmax"], 1e-12)
    expect_ref([p.get_height() for p in h], r["hist"]["density"], 1e-12)
    for gid, key in (("density", "dens"), ("normal", "normal"), ("qq", "qq"),
                     ("qqline", "qqline")):
        line = by_gid(fig, gid)[0]
        expect_ref(line.get_xdata(), r[key]["x"], 1e-12)
        expect_ref(line.get_ydata(), r[key]["y"], 1e-12)
    fig = gaussTest(yna())
    expect_ref([p.get_height() for p in by_gid(fig, "histogram")], r["hist_na"]["density"],
               1e-12)


def test_cusum():
    r = ref("tools_diag")
    y = load_data("airpas")
    c = cusum(y, runFromTest=True)
    expect_ref(c["cusum"], r["cusum"], 1e-12)
    expect_ref(c["cusumBand"], r["cusum_band"], 1e-12)
    expect_ref(c["cusumsq"], r["cusumsq"], 1e-12)
    expect_ref(c["cusumsqBand"][:, 0], r["cusumsq_band"], 1e-12)
    # with missing values: R plots (ggplot_build) only the values that are
    # not missing
    c = cusum(yna(), runFromTest=True)
    for k, key in (("cusum", "cusum_na"), ("cusumsq", "cusumsq_na")):
        a = c[k][~np.isnan(c[k])]
        e = r[key][~np.isnan(r[key])]
        expect_ref(a, e, 1e-12)
    fig = cusum(y)
    expect_ref(by_gid(fig, "cusum")[0].get_ydata(), r["cusum"], 1e-12)
    expect_ref(by_gid(fig, "cusumsq")[0].get_ydata(), r["cusumsq"], 1e-12)


def test_varTest():
    r = ref("tools_diag")
    y = load_data("airpas")
    expect_table(varTest(y), r["varTest"], "varTest")
    expect_table(varTest(y, 0.25), r["varTest_parts"], "varTest, parts")
    expect_table(varTest(yna()), r["varTest_na"], "varTest with NaN")


def test_tests():
    r = ref("tools_diag")
    y = load_data("airpas")
    assert run_tests(y) == list(r["tests"])
    fig = plt.gcf()
    assert len(fig.axes) == 7
    assert run_tests(y.to_numpy(), nCoef=10, nPar=1) == list(r["tests_ncoef"])
    assert run_tests(yna()) == list(r["tests_na"])
    # 7 annual data: one autocorrelation coefficient
    y7 = pd.Series([5.1, 4.8, 5.6, 5.9, 6.3, 6.1, 6.8],
                   index=pd.period_range("2000", periods=7, freq="Y"))
    assert run_tests(y7) == list(r["tests_short"])
    # the varTest and sumStats texts of R are in the output of tests
    out = "".join(r["tests"])
    for line in r["varTest_text"]:
        assert line in out


def test_tests_model():
    # Residuals of an ETS model (AAN of log(gdp), as in test_ets): the numbers
    # of the estimation differ from R in the 6th or 7th digit (see test_ets),
    # so the text is compared with expect_text
    r = ref("tools_diag")
    m = ETS(np.log(load_data("gdp")), model="AAN")

    def strip(lines):
        return [s.rstrip("\n") for s in lines]

    expect_text(strip(run_tests(m)), strip(r["tests_model"]), 1e-3, 1e-3, "tests of a model")
    expect_text(strip(run_tests(m, avoid=4)), strip(r["tests_model_s"]), 1e-3, 1e-3,
                "tests of a model, avoid 4")


def test_tsDisplay():
    r = ref("tools_diag")
    y = load_data("airpas")
    fig = tsDisplay(y)
    assert len(fig.axes) == 3
    # the rounded ACF of the table of ident, as in R (25 coefficients: the
    # first 25 of the 37 of the reference)
    values = np.sort(np.concatenate([tops(b)[1] for b in by_gid(fig, "bars")]))
    expected = np.sort(np.concatenate([r["ident"]["SACF"][:25], r["ident"]["SPACF"][:25]]))
    expect_ref(values, expected, 1e-12)
    plt.figure()
    ax = plotBar(r["ident"]["SACF"], s=12, n=645)
    assert len([a for a in ax.get_children() if a.get_gid() == "band"]) == 2
    fig = plotAcfPacf(r["ident"]["SACF"], r["ident"]["SPACF"], s=12, n=645)
    assert len(fig.axes) == 2
    assert plotAcfPacf(1, 1, runFromTest=True) is None
