function tests = test_ets
%TEST_ETS ETS, ETSsetup, ETSforecast, ETSestim, ETSvalidate, ETScomponents
%   and the methods of the ETS class, against the references written by
%   reference/make_reference.R (topic "ets"), case by case.
%
%   Tolerances (see expect_ets): the core is the same as in R, but compiled
%   with another compiler and BLAS, so the optimizer stops at slightly
%   different points when the objective is flat near the optimum. The
%   criteria are compared at 1e-6 in every case; where something else needs
%   more, the reason is written in the test.
tests = functiontests(localfunctions);
end

function setupOnce(~)
here = fileparts(mfilename("fullpath"));
addpath(fileparts(here), fullfile(here, "helpers"));
end

% ---- examples of the help pages --------------------------------------------------

function test_default(tc)
% Identification ("???") of log(airpas)
expect_ets(tc, ETS(logy(load_data("airpas"))), read_ref(ref_file("ets_default")), table_tol());
end

function test_mam(tc)
% MAM of airpas: beta at its lower limit; the optimizer stops at another
% point of the flat ridge (MATLAB/DESIGN.md, "Diferencias numéricas con R")
r = read_ref(ref_file("ets_mam"));
tol = table_tol();
tol.par = 1e-3;
tol.fore = 1e-4;
tol.comp = 1e-4;
expect_ets(tc, ETS(load_data("airpas"), model="MAM"), r, tol);
end

function test_forecast(tc)
% ETSforecast identifies MAdA; beta and gamma at their limits (flat
% objective in them). The initial seasonal states move with them: with
% MATLAB R2026a (another MKL than R2026b) they differ up to 3e-4 from R
% (0.0351 for 0.0349) with the same likelihood (7e-9), 2.6e-4 on average
tol = table_tol();
tol.par = 1e-3;
tol.fore = 1e-4;
expect_ets(tc, ETSforecast(logy(load_data("gdp"))), read_ref(ref_file("ets_forecast")), tol);
end

function test_forecast_model(tc)
expect_ets(tc, ETSforecast(logy(load_data("gdp")), model="A?A"), ...
    read_ref(ref_file("ets_forecast_model")));
end

function test_steps(tc)
% ETSsetup, then ETSestim, ETSvalidate and ETScomponents one by one
r = read_ref(ref_file("ets_steps"));
tol = table_tol();
tol.par = 1e-3;     % as test_forecast (same model)
tol.fore = 1e-4;
tol.comp = 2e-4;    % 1.1e-4 in macOS (R2026b)
m0 = ETSsetup(logy(load_data("gdp")));
expect_ets(tc, m0, r.setup);
tc.verifyEmpty(m0.p);
tc.verifyEqual(m0.table, "");
m1 = ETSestim(m0);
expect_ets(tc, m1, r.estim, tol);
expect_ets(tc, ETSvalidate(m1), r.validate, tol);
expect_ets(tc, ETScomponents(m0), r.components, tol);
end

% ---- data and options ------------------------------------------------------------

function test_numeric(tc)
% Numeric vector with s: results without dates (numbers; comp, a table)
r = read_ref(ref_file("ets_numeric"));
y = load_data("airpas").airpas(1:120);
m = ETS(y, s=12, model="MAM", h=12);
tol = table_tol();
tol.par = 1e-3;     % scores at a limit and a flat ridge, as test_mam
tol.fore = 1e-4;
tol.comp = 1e-4;
expect_ets(tc, m, r, tol);
tc.verifyClass(m.yFor, "double");
tc.verifySize(m.yFor, [12 1]);
tc.verifyClass(m.comp, "table");
tc.verifyClass(m.v, "double");
end

function test_annual(tc)
% Annual timetable (frequency 1): ETSforecast, h = max(2 * s, 6)
r = read_ref(ref_file("ets_annual"));
tol = table_tol();
tol.par = 1e-4;
tol.fore = 1e-5;
m = ETSforecast(annual(load_data("USgdp")));
expect_ets(tc, m, r, tol);
tc.verifyEqual(m.yFor.Properties.RowTimes, datetime(2020:2025, 1, 1)');
end

function test_forintervals(tc)
expect_ets(tc, ETS(logy(load_data("sales")), model="AAdA", forIntervals=true), ...
    read_ref(ref_file("ets_forintervals")), table_tol());
end

function test_boxcox(tc)
% lambda = [] (NULL in R): estimated
r = read_ref(ref_file("ets_boxcox"));
m = ETS(load_data("airpas"), model="ANA", lambda=[]);
expect_ets(tc, m, r, table_tol());
end

function test_bic(tc)
% Identifies MNA; gamma at its limit (flat objective in it)
tol = table_tol();
tol.par = 2e-5;     % 1.007e-5 in macOS (R2026b)
tol.fore = 1e-5;
tol.comp = 1e-5;
expect_ets(tc, ETS(logy(load_data("gdp")), criterion="bic"), read_ref(ref_file("ets_bic")), tol);
end

function test_identall(tc)
% Same model as test_forecast
tol = table_tol();
tol.par = 1e-3;
tol.fore = 1e-4;
tol.comp = 2e-4;    % 1.1e-4 in macOS (R2026b)
expect_ets(tc, ETS(logy(load_data("gdp")), identAll=true), read_ref(ref_file("ets_identall")), tol);
end

function test_armaident(tc)
expect_ets(tc, ETS(logy(load_data("gdp")), model="AAN", armaIdent=true), ...
    read_ref(ref_file("ets_armaident")), table_tol());
end

function test_limits(tc)
% alphaL, phiL and p0 given
r = read_ref(ref_file("ets_limits"));
expect_ets(tc, ETS(logy(load_data("gdp")), model="AAdA", alphaL=[0.1 0.9], phiL=[0.85 0.95], ...
    p0=[0.5 0.05 0.9 0.1]), r, table_tol());
end

function test_inputs(tc)
% Inputs with future values: a step (column vector), a trend (row vector)
% and both (matrix with one input per column)
r = read_ref(ref_file("ets_inputs"));
y = logy(load_data("sales"));
n = height(y);
u1 = double((1:n + 24)' >= 150);
u2 = (1:n + 12) / 100;
m = ETS(y, u=u1, model="ANA");
expect_ets(tc, m, r.matrix, table_tol());
tc.verifyEqual(m.yFor.Properties.RowTimes(1), datetime(2020, 1, 1));
expect_ets(tc, ETS(y, u=u2, model="ANA"), r.vector, table_tol());
expect_ets(tc, ETS(y, u=[u1(1:n + 12), u2'], model="AAA"), r.both, table_tol());
end

function test_missing(tc)
% Missing values in the middle (DESIGN.md of the R package, decision 17)
r = read_ref(ref_file("ets_missing"));
y = load_data("airpas");
y = y(1:120, :);
y.airpas(50:55) = NaN;
tol = table_tol();
tol.par = 1e-3;     % MAM: beta at its limit, as test_mam
tol.fore = 1e-4;
tol.comp = 1e-4;
expect_ets(tc, ETS(y, model="MAM"), r.mam, tol);
expect_ets(tc, ETS(y), r.auto, tol);
end

function test_short(tc)
% Too few data for ETS: Holt-Winters (decision 24 of the R package)
r = read_ref(ref_file("ets_short"));
y5 = annual(load_data("USgdp"));
y5 = y5(1:5, :);
expect_ets(tc, ETS(y5), r.auto, table_tol());
expect_ets(tc, ETS(y5, model="AAN"), r.aan, table_tol());
% AAA with 15 months: alpha at 1 (0.99999997 for 0.99999993 in R) and a flat
% sum of squares; with MATLAB R2022b and R2023b (GitHub Actions, Windows and
% macOS) beta differs 4e-6 and truep, p, v and yForV up to 7e-6 on average
y15 = logy(load_data("airpas"));
tol = table_tol();
[tol.par, tol.fore, tol.comp] = deal(1e-5);
expect_ets(tc, ETS(y15(1:15, :), model="AAA"), r.short_seasonal, tol);
end

% ---- bootstrap -------------------------------------------------------------------

function test_bootstrap(tc)
% The simulations use Armadillo's generator, seeded from MATLAB's: they do
% not match R's draws. With bootstrap, yFor and yForV are the mean and the
% variance of the simulations: they are compared statistically; everything
% else, with R.
r = read_ref(ref_file("ets_bootstrap"));
y = logy(load_data("gdp"));
rng(1);
m = ETS(y, model="AAN", bootstrap=true, nSimul=2000);
tol = table_tol();
tol.fore = Inf;
expect_ets(tc, m, r, tol);
tc.verifyTrue(istimetable(m.ySimul));
sims = m.ySimul.ySimul;
tc.verifyEqual(m.yFor.yFor, mean(sims, 2), RelTol=1e-10);
% two means of 2000 draws: standard error of their difference
se = sqrt(2 * r.yForV / 2000);
tc.verifyLessThan(abs(m.yFor.yFor - r.yFor), 5 * se);
% two variances of 2000 draws: relative standard error about 0.03 each
tc.verifyLessThan(abs(m.yForV.yForV ./ r.yForV - 1), 0.25);
% rng makes the simulations reproducible
rng(1);
m2 = ETS(y, model="AAN", bootstrap=true, nSimul=2000);
tc.verifyEqual(m2.ySimul, m.ySimul);
rng(2);
m3 = ETS(y, model="AAN", bootstrap=true, nSimul=2000);
tc.verifyNotEqual(m3.ySimul.ySimul, sims);
end

% ---- methods ---------------------------------------------------------------------

function test_methods(tc)
r = read_ref(ref_file("ets_default"));
y = logy(load_data("airpas"));
m = ETS(y);
% disp and summary print the table, as print and summary in R
expect_text(tc, lines(evalc("disp(m)")), r.text, 1e-3, 1e-4);
tc.verifyEqual(evalc("summary(m)"), evalc("disp(m)"));
% fitted and residuals are the components Fit and Error
tc.verifyEqual(fitted(m), m.comp(:, "Fit"));
tc.verifyEqual(residuals(m), m.comp(:, "Error"));
tc.verifyEqual(m.v, m.comp(:, "Error"));
% without components, they are estimated first
m0 = ETSsetup(y);
tc.verifyEqual(fitted(m0), m.comp(:, "Fit"));
tc.verifyEqual(residuals(m0), m.comp(:, "Error"));
% disp of an object not validated validates it (as print in R)
expect_text(tc, lines(evalc("disp(m0)")), r.text, 1e-3, 1e-4);
% plot
f = figure(Visible="off");
c = onCleanup(@() close(f));
h = plot(m0);
tc.verifyClass(h, "matlab.graphics.chart.StackedLineChart");
tc.verifyEqual(string(h.DisplayLabels(:)), r.compNames);
end

function test_verbose(tc)
y = logy(load_data("gdp"));
out = evalc('m = ETS(y, model="AAN", verbose=true);');
tc.verifyNotEmpty(strfind(out, "Model: ETS(A,A,N)"));
tc.verifyEqual(evalc('m = ETS(y, model="AAN");'), '');
end

% ---- errors ----------------------------------------------------------------------

function test_errors(tc)
r = read_ref(ref_file("ets_errors"));
y = load_data("airpas");
expect_error(tc, @() ETS(y, model="MXM"), "UComp:ETSvalidate", r.model);
expect_error(tc, @() ETSsetup(y, alphaL=[0.5 0.2]), "UComp:ETSsetup", r.alphaL);
expect_error(tc, @() ETSsetup(y, betaL=[0.5 0.2]), "UComp:ETSsetup", r.betaL);
expect_error(tc, @() ETSsetup(y, gammaL=[0.5 0.2]), "UComp:ETSsetup", r.gammaL);
expect_error(tc, @() ETSsetup(y, phiL=[0.9 0.8]), "UComp:ETSsetup", r.phiL);
expect_error(tc, @() ETSsetup(y, s=52), "UComp:ETSsetup", r.period);
yn = y;
yn.airpas = yn.airpas - 1000;
expect_error(tc, @() ETS(yn, model="MNN"), "UComp:ETSvalidate", r.negative);
y5 = annual(load_data("USgdp"));
expect_error(tc, @() ETS(y5(1:5, :), model="AAN", u=1:10), "UComp:ETSvalidate", r.tooshort);
% only in MATLAB: y without a frequency
yd = timetable(datetime(2020, 1, 1) + days(0:99)', (1:100)');
tc.verifyError(@() ETSsetup(yd), "UComp:ETSsetup");
tc.verifyError(@() ETSsetup(y(:, [1 1])), "UComp:ETSsetup");
tc.verifyError(@() ETSsetup("a"), "UComp:ETSsetup");
end

% ---- helpers ---------------------------------------------------------------------

function tol = table_tol()
% Numbers of the printed table: 1e-3 relative plus 1e-4 absolute (printed
% with 4 decimals; statistics of residuals that differ in the 6th digit)
tol = struct(textRel = 1e-3, textAbs = 1e-4);
end

function y = logy(y)
y{:, 1} = log(y{:, 1});
end

function y = annual(y)
% aggregate(y, nfrequency = 1) in R: sums of complete years
y = retime(y, "yearly", "sum");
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
