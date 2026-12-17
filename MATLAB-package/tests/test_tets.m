function tests = test_tets
%TEST_TETS TETS, TETSsetup, TETSforecast, TETSestim, TETSvalidate,
%   TETScomponents and the methods of the TETS class, against the references
%   written by reference/make_reference.R (topic "tets"), case by case.
%
%   The censored series are clipped at their limits, as in R: Ymin is the
%   15% quantile (type 7, as quantile() in R) and Ymax the 90% quantile.
%
%   Tolerances (see expect_ets): as in test_ets, the criteria are compared
%   at 1e-6 in every case. The TETS core uses a numerical gradient (forward
%   differences, relative step 1e-8), which turns rounding differences of
%   another compiler and BLAS into differences of about 1e-5 in the point
%   where the optimizer stops (tets_tol). Some cases were left out of the
%   references because R and MATLAB stop at different local optima or at
%   different points with the same likelihood (MATLAB/DESIGN.md).
tests = functiontests(localfunctions);
end

function setupOnce(~)
here = fileparts(mfilename("fullpath"));
addpath(fileparts(here), fullfile(here, "helpers"));
end

% ---- examples of the help pages: data not censored -------------------------------

function test_default(tc)
% TETS(log(airpas)): nothing censored, so R estimates an ETS model and
% returns an ETS object. A MATLAB constructor cannot return another class:
% here it is a TETS object, with the same results (estimated as ETS)
r = read_ref(ref_file("tets_default"));
tc.verifyEqual(r.class, "ETS");
m = TETS(logy(load_data("airpas")));
tc.verifyClass(m, "TETS");
expect_tets(tc, m, r, table_tol(), false);
% TETSvalidate and TETScomponents estimate it as ETS too, as R does with the
% ETS object
expect_tets(tc, TETSvalidate(m), r, table_tol(), false);
tc.verifyEqual(TETScomponents(m).comp, m.comp);
end

function test_forecast(tc)
% TETSforecast(log(gdp)): nothing censored, an ETS object (ETSestim).
% MAdA with beta and gamma at their limits, as test_forecast of test_ets
% (p differs up to 2.7e-4 with MATLAB R2022b and R2023b in GitHub Actions)
tol = table_tol();
tol.par = 5e-4;
tol.fore = 1e-4;
m = TETSforecast(logy(load_data("gdp")));
tc.verifyClass(m, "ETS");
expect_tets(tc, m, read_ref(ref_file("tets_forecast")), tol);
end

% ---- censored data ---------------------------------------------------------------

function test_lower(tc)
% Censored from below: identification (MNM) and ANM. Not ANA: additive
% seasonality in a multiplicative series, whose optimum moves with the BLAS
% (-4683.8 with MATLAB R2022b and -4675.3 with R2023b, -4647.7 in R)
r = read_ref(ref_file("tets_lower"));
[y, q] = censorLow(load_data("airpas"));
expect_tets(tc, TETS(y, Ymin=q), r.auto, tets_tol());
expect_tets(tc, TETS(y, model="ANM", Ymin=q), r.anm, tets_tol());
end

function test_both(tc)
% Censored from below and from above: identification (MAdM) of log(ipi) and
% MNM of airpas (not ANA, as in test_lower: -4302.2 with MATLAB R2023b,
% -4305.1 in R). The variances of the forecasts of MAdM differ 1.7e-4 with
% R2023b (macOS, GitHub Actions)
r = read_ref(ref_file("tets_both"));
y = logy(load_data("ipi"));
lo = quantile7(y.ipi, 0.15);
hi = quantile7(y.ipi, 0.9);
y.ipi = min(max(y.ipi, lo), hi);
tol = tets_tol();
tol.fore = 5e-4;
expect_tets(tc, TETS(y, Ymin=lo, Ymax=hi), r.auto, tol);
[y, q] = censorLow(load_data("airpas"));
hi = quantile7(load_data("airpas").airpas, 0.9);
y.airpas = min(y.airpas, hi);
expect_tets(tc, TETS(y, model="MNM", Ymin=q, Ymax=hi), r.mnm, tets_tol());
end

function test_steps(tc)
% TETSsetup, then TETSestim, TETSvalidate and TETScomponents one by one,
% and TETSforecast
r = read_ref(ref_file("tets_steps"));
[y, q] = censorLow(logy(load_data("gdp")));
tol = tets_tol();
m0 = TETSsetup(y, Ymin=q);
tc.verifyClass(m0, "TETS");
expect_tets(tc, m0, r.setup);
tc.verifyEmpty(m0.p);
tc.verifyEqual(m0.table, "");
m1 = TETSestim(m0);
expect_tets(tc, m1, r.estim, tol);
expect_tets(tc, TETSvalidate(m1), r.validate, tol);
expect_tets(tc, TETScomponents(m0), r.components, tol);
expect_tets(tc, TETSforecast(y, Ymin=q), r.forecast, tol);
% nothing censored: TETSsetup returns an ETS object with Ymin and Ymax
m = TETSsetup(logy(load_data("airpas")), model="?AA");
tc.verifyClass(m, "ETS");
expect_tets(tc, m, r.setup_ets);
% an ETS object from ETSsetup has no limits (NULL in R)
tc.verifyEmpty(ETSsetup(y).Ymin);
tc.verifyEmpty(ETSsetup(y).Ymax);
end

function test_numeric(tc)
% Numeric vector with s and a time-varying lower limit (higher in the
% second half of the sample): results without dates
r = read_ref(ref_file("tets_numeric"));
y = log(load_data("gdp").gdp);
q = quantile7(y, 0.15);
nh = floor(numel(y) / 2);
ymin = [repmat(q, nh, 1); repmat(q + 0.2, numel(y) - nh, 1)];
y = max(y, ymin);
m = TETS(y, s=4, h=8, Ymin=ymin);
expect_tets(tc, m, r, tets_tol());
tc.verifyClass(m.yFor, "double");
tc.verifySize(m.yFor, [8 1]);
tc.verifyClass(m.comp, "table");
% a row vector of limits gives the same (R vectors have no orientation)
m2 = TETS(y, s=4, h=8, Ymin=ymin');
tc.verifyEqual(m2.criteria, m.criteria);
end

function test_options(tc)
r = read_ref(ref_file("tets_options"));
[y, q] = censorLow(logy(load_data("gdp")));
% AAdA of log(gdp), as test_missing: the initial seasonal states move
% together with the same likelihood (p differs 1.05e-3 with MATLAB R2022b),
% and Q(1) of the residuals is 0.0402 for 0.0400 in R with R2023b
tol = tets_tol();
tol.par = 3e-3;
tol.textAbs = 5e-4;
expect_tets(tc, TETS(y, model="AAdA", Ymin=q, forIntervals=true), r.forintervals, tol);
expect_tets(tc, TETS(y, Ymin=q, criterion="bic"), r.bic, tets_tol());
% limits and p0 with sigma2 (five values)
expect_tets(tc, TETS(y, model="AAN", Ymin=q, alphaL=[0.1 0.9], p0=[0.5 0.05 0.9 0.1 0.01]), ...
    r.limits, tets_tol());
end

function test_inputs(tc)
% A step from observation 100, with future values
r = read_ref(ref_file("tets_inputs"));
[y, q] = censorLow(logy(load_data("gdp")));
u1 = double((1:height(y) + 8)' >= 100);
m = TETS(y, u=u1, model="ANA", Ymin=q);
expect_tets(tc, m, r, tets_tol());
tc.verifyEqual(m.h, 8);
end

function test_missing(tc)
% beta and gamma near 0 (scores -20.5 for -17.5 in R, -35.5 for -28.8): the
% initial seasonal states move together and the level compensates (3.9896
% for 3.9924) with the same criteria (7 digits) and forecasts (4e-8). With
% MATLAB R2026b (another MKL than R2026a) p differs 1.4e-3 on average
r = read_ref(ref_file("tets_missing"));
[y, q] = censorLow(logy(load_data("gdp")));
y.gdp(50:55) = NaN;
tol = tets_tol();
tol.par = 3e-3;
expect_tets(tc, TETS(y, model="AAdA", Ymin=q), r, tol);
end

% ---- bootstrap -------------------------------------------------------------------

function test_bootstrap(tc)
% Another generator (see test_bootstrap of test_ets): the simulations are
% compared statistically, everything else with R. As in R, yFor is one
% simulated path and yForV is 0 (TETSc does not copy back the mean and the
% variance of the simulations: MATLAB/DESIGN.md, "Posibles errores de R")
r = read_ref(ref_file("tets_bootstrap"));
[y, q] = censorLow(logy(load_data("gdp")));
rng(1);
m = TETS(y, model="AAN", Ymin=q, bootstrap=true, nSimul=2000);
tol = tets_tol();
tol.fore = Inf;
expect_tets(tc, m, r, tol);
tc.verifyEqual(r.yForV, zeros(8, 1));
tc.verifyEqual(m.yForV.yForV, zeros(8, 1));
sims = m.ySimul.ySimul;
tc.verifyTrue(all(isfinite(m.yFor.yFor)));
% two means of 2000 draws: standard error of their difference
se = sqrt(2 * var(sims, 0, 2) / 2000);
tc.verifyLessThan(abs(mean(sims, 2) - r.simulMean), 5 * se);
rng(1);
m2 = TETS(y, model="AAN", Ymin=q, bootstrap=true, nSimul=2000);
tc.verifyEqual(m2.ySimul, m.ySimul);
end

% ---- methods ---------------------------------------------------------------------

function test_methods(tc)
r = read_ref(ref_file("tets_lower"));
[y, q] = censorLow(load_data("airpas"));
m = TETS(y, model="ANM", Ymin=q);   % (as test_lower)
% disp and summary print the table, as print and summary in R
expect_text(tc, lines(evalc("disp(m)")), r.anm.text, 1e-3, 1e-4);
tc.verifyEqual(evalc("summary(m)"), evalc("disp(m)"));
tc.verifyNotEmpty(strfind(evalc("disp(m)"), "Model: TOBIT TETS(A,N,M)"));
% fitted and residuals are the components Fit and Error
tc.verifyEqual(fitted(m), m.comp(:, "Fit"));
tc.verifyEqual(residuals(m), m.comp(:, "Error"));
tc.verifyEqual(m.v, m.comp(:, "Error"));
% without components, they are estimated first (TETScomponents)
m0 = TETSsetup(y, model="ANM", Ymin=q);
tc.verifyEqual(fitted(m0), m.comp(:, "Fit"));
tc.verifyEqual(residuals(m0), m.comp(:, "Error"));
% disp of an object not validated validates it (TETSvalidate)
expect_text(tc, lines(evalc("disp(m0)")), r.anm.text, 1e-3, 1e-4);
% plot
f = figure(Visible="off");
c = onCleanup(@() close(f));
h = plot(m0);
tc.verifyClass(h, "matlab.graphics.chart.StackedLineChart");
tc.verifyEqual(string(h.DisplayLabels(:)), r.anm.compNames);
end

function test_verbose(tc)
[y, q] = censorLow(logy(load_data("gdp")));
out = evalc('m = TETS(y, model="AAN", Ymin=q, verbose=true);');
tc.verifyNotEmpty(strfind(out, "Model: TOBIT TETS(A,A,N)"));
tc.verifyEqual(evalc('m = TETS(y, model="AAN", Ymin=q);'), '');
end

% ---- errors ----------------------------------------------------------------------

function test_errors(tc)
r = read_ref(ref_file("tets_errors"));
[y, q] = censorLow(load_data("airpas"));
n = height(y);
tc.verifyEqual(n, r.n);
hi = quantile7(load_data("airpas").airpas, 0.9);
yh = y;
yh.airpas = min(yh.airpas, hi);
expect_error(tc, @() TETSsetup(y, alphaL=[0.5 0.2], Ymin=q), "UComp:ETSsetup", r.alphaL);
expect_error(tc, @() TETS(y, Ymin=[NaN; repmat(q, n - 1, 1)]), "UComp:TETSvalidate", r.nanYmin);
expect_error(tc, @() TETS(yh, Ymin=q, Ymax=[NaN; repmat(hi, n - 1, 1)]), ...
    "UComp:TETSvalidate", r.nanYmax);
% a vector of another length: R recycles it in the test of censoring (with
% a warning, 645 is odd) and the core stops
tc.verifyWarning(@() TETSsetup(y, Ymin=[q q]), "UComp:TETSsetup");
w = warning("off", "UComp:TETSsetup");
c = onCleanup(@() warning(w));
expect_error(tc, @() TETS(y, Ymin=[q q]), "UComp:TETSvalidate", r.sizeYmin);
expect_error(tc, @() TETS(y, Ymin=q, Ymax=q), "UComp:TETSvalidate", r.limits);
expect_error(tc, @() TETS(y, model="AAA", Ymin=q, p0=[0.5 0.05 0.1]), ...
    "UComp:TETSvalidate", r.p0);
% too few data: no Holt-Winters alternative in TETS (decision 24 of R)
y5 = retime(load_data("USgdp"), "yearly", "sum");
y5 = y5(1:5, :);
expect_error(tc, @() TETS(y5, model="AAN", Ymin=min(y5.USgdp)), "UComp:TETSvalidate", r.short);
end

% ---- helpers ---------------------------------------------------------------------

function expect_tets(tc, m, r, tol, checkClass)
% expect_ets, plus the class and the censoring limits
if nargin < 4
    tol = struct();
end
if nargin < 5 || checkClass
    tc.verifyEqual(string(class(m)), r.class, "class");
end
expect_ref(tc, m.Ymin, r.Ymin, 1e-12, "Ymin");     % quantiles: last bit
expect_ref(tc, m.Ymax, r.Ymax, 1e-12, "Ymax");
expect_ets(tc, m, r, tol);
end

function tol = table_tol()
% Numbers of the printed table: as in test_ets
tol = struct(textRel = 1e-3, textAbs = 1e-4);
end

function tol = tets_tol()
% Estimation of a TETS model (censored data): its numerical gradient turns
% the rounding differences of another compiler and BLAS into a different
% stopping point (see the header). The criteria stay at 1e-6; measured
% differences in these cases: up to 4e-5 in truep and yFor/yForV, up to 8e-4
% in p (the scores near a limit and the initial states) and comp
tol = table_tol();
tol.par = 1e-3;
tol.fore = 1e-4;
tol.comp = 1e-3;
end

function y = logy(y)
y{:, 1} = log(y{:, 1});
end

function [y, q] = censorLow(y)
% Censored from below at the 15% quantile
q = quantile7(y{:, 1}, 0.15);
y{:, 1} = max(y{:, 1}, q);
end

function q = quantile7(x, p)
% quantile(x, p) in R (type 7), without the Statistics Toolbox
x = sort(x(~isnan(x)));
h = (numel(x) - 1) * p + 1;
lo = floor(h);
hi = min(lo + 1, numel(x));
q = (1 - (h - lo)) * x(lo) + (h - lo) * x(hi);   % as quantile.default
end

function s = lines(text)
s = splitlines(string(text));
if s(end) == ""
    s(end) = [];
end
end

function expect_error(tc, f, id, msg)
try
    f();
    tc.verifyFail("No error: " + msg);
catch e
    tc.verifyEqual(string(e.identifier), id);
    tc.verifyEqual(string(e.message), msg);
end
end
