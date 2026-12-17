"""The C++ core through UComp._core against R: the same calls to ETSc, TETSc
and UCompC that the R functions make, with the same arguments, captured in R
(reference/core_calls.json, topic "core" of make_reference.R).

Tolerances, as in the MATLAB version (another compiler and another BLAS move
the optimizer's stopping point on a flat likelihood): information criteria to
1e-6 (ETS, TETS) and 1e-5 (UC); real parameters, forecasts and components to
1e-3. In p, the scores of parameters at a limit (|score| > 10 in ETS and TETS)
only by their sign, and the UC values below -5 (variances below 5e-5 times the
concentrated one) only by being below -5: the likelihood is flat there.
"""

import re

import numpy as np
import pytest
from conftest import expect_ref, ref

import UComp._core as core

CASES = {"ets_mam": "ETSc", "ets_ident": "ETSc", "ets_components": "ETSc",
         "ets_error": "ETSc", "tets_mnm": "TETSc", "uc_rw": "UCompC"}


@pytest.fixture(scope="module")
def calls():
    r = ref("core_calls")
    return {k: (r[k], getattr(core, f)(*r[k]["args"])) for k, f in CASES.items()}


def same_fields(out, r):
    # the same fields, in the same order, as the R list
    assert list(out) == list(r)


def same_shape(out, r, fields):
    # what RcppArmadillo's wrap() returns: vec n x 1, rowvec 1 x n
    for f in fields:
        assert np.shape(out[f]) == np.shape(r[f]), f


def stop_text(s):
    # the optimizer's stopping criterion is not compared (as in the MATLAB version)
    return re.sub("(Gradient|Function|Parameter) convergence", "convergence", str(s))


def same_text(out, r, fields):
    for f in fields:
        assert [stop_text(s) for s in np.ravel(out[f])] == \
            [stop_text(s) for s in np.ravel(r[f])], f


def scores(p, rp, big=10):
    p, rp = np.ravel(p), np.ravel(rp)
    edge = np.abs(rp) > big
    assert np.array_equal(np.sign(p[edge]), np.sign(rp[edge]))
    expect_ref(p[~edge], rp[~edge], 1e-3)


@pytest.mark.parametrize("case", ["ets_mam", "ets_ident", "tets_mnm"])
def test_ets_tets(calls, case):
    r, out = calls[case]
    r = r["out"]
    same_fields(out, r)
    same_shape(out, r, ["p", "comp", "truep", "criteria", "yFor", "yForV"])
    same_text(out, r, ["model", "compNames"])
    assert len(out["table"]) == len(r["table"])
    expect_ref(out["criteria"], r["criteria"], 1e-6)
    expect_ref(out["lambda"], r["lambda"])
    expect_ref(out["truep"], r["truep"], 1e-3)
    scores(out["p"], r["p"])
    for f in ("yFor", "yForV", "comp"):
        expect_ref(out[f], r[f], 1e-3)


def test_ets_components(calls):
    r, out = calls["ets_components"]
    r = r["out"]
    same_fields(out, r)
    same_shape(out, r, ["comp"])
    same_text(out, r, ["compNames"])
    expect_ref(out["comp"], r["comp"], 1e-3)


def test_ets_error(calls):
    r, out = calls["ets_error"]
    r = r["out"]
    same_fields(out, r)
    assert out["errorExit"] is True and bool(r["errorExit"][0])
    same_text(out, r, ["errorText"])


def test_uc(calls):
    r, out = calls["uc_rw"]
    r = r["out"]
    same_fields(out, r)
    same_shape(out, r, ["yFor", "yForV", "periods", "rhos", "p", "p0", "criteria", "v",
                        "covp", "coef", "a", "P", "yFitV", "yFit", "eps", "eta", "comp",
                        "compV"])
    same_text(out, r, ["model", "estimOk", "parNames", "stateNames", "compNames"])
    assert len(out["table"]) == len(r["table"])
    expect_ref(out["criteria"], r["criteria"], 1e-5)
    small = np.ravel(r["p"]) < -5
    assert np.all(np.ravel(out["p"])[small] < -5)
    expect_ref(np.ravel(out["p"])[~small], np.ravel(r["p"])[~small], 1e-3)
    for f in ("yFor", "yForV", "coef", "a", "P", "v", "yFit", "yFitV", "comp", "compV"):
        expect_ref(out[f], r[f], 1e-3)
    # the inverse of a numerical hessian: 2.9e-4 here, MATLAB's tolerance
    expect_ref(out["covp"], r["covp"], 2e-2)
    for f in ("h", "lambda", "periods", "rhos", "ns", "m"):
        expect_ref(out[f], r[f])


def test_output_redirected(capsys):
    # Rprintf and std::cout reach sys.stdout (verbose estimation)
    r = ref("core_calls")["ets_mam"]["args"]
    args = list(r)
    args[12] = True          # verbose
    core.ETSc(*args)
    out = capsys.readouterr().out
    assert "Iter FunEval  Objective" in out and "Q-Newton:" in out


def test_seed():
    # the optional last argument fixes Armadillo's generator (bootstrap)
    args = list(ref("core_calls")["ets_mam"]["args"])
    args[0] = "estimate"
    args[10] = True          # bootstrap
    args[11] = 200           # nSimul
    a = core.ETSc(*args, 7)["ySimul"]
    b = core.ETSc(*args, 7)["ySimul"]
    c = core.ETSc(*args, 8)["ySimul"]
    assert a.shape == (24, 200)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
