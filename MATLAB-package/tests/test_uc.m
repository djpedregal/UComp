function tests = test_uc
%TEST_UC UC, UCsetup, UCforecast, UCestim, UCvalidate, UCcomponents,
%   UCfilter, UCsmooth, UCdisturb, UChp, getp0 and the methods of the UComp
%   class, against the references written by reference/make_reference.R
%   (topic "uc"), case by case.
%
%   Tolerances (uc_tol, see expect_uc): UC estimates with a numerical
%   gradient, and another compiler and BLAS make the optimizer stop at
%   slightly different points of a flat likelihood (|Grad| about 1e-6 in
%   the tables). Measured: the criteria differ up to 3e-6, p and coef up to
%   5e-4 (without the variances at zero, see expect_uc), covp up to 6e-4,
%   the forecasts and their variances up to 3e-4, and the variances of the
%   states and components (P, compV) up to 3e-4. The numbers of the
%   printed tables, as in test_ets, but the Q statistics of the innovations
%   amplify the differences (Q(1) 1.5509 here and 1.5539 in R). Some cases
%   were left out of the references because R and MATLAB stop at different
%   local optima or with different messages (MATLAB/DESIGN.md).
tests = functiontests(localfunctions);
end

function setupOnce(~)
here = fileparts(mfilename("fullpath"));
addpath(fileparts(here), fullfile(here, "helpers"));
end

% ---- examples of the help pages -------------------------------------------------

function test_default(tc)
% UC(log(airpas)): identification
expect_uc(tc, UC(la()), read_ref(ref_file("uc_default")), uc_tol());
end

function test_model(tc)
% The help example is llt/different/arma(0,0): R and MATLAB stop at different
% local optima there (log-likelihoods 40.14 and 40.43), so the reference is
% rw/different/arma(0,0) (reference/make_reference.R)
expect_uc(tc, UC(la(), model="rw/different/arma(0,0)"), ...
    read_ref(ref_file("uc_model")), uc_tol());
end

function test_forecast(tc)
% rw/equal/arma(0,0) of log(ipi) here and in test_steps, test_methods and
% test_tsdiag: every variance far from the zero-variance rule of the core
% (reference/make_reference.R). Not log(airpas): with llt/equal/arma(0,0) the
% slope variance goes to zero on a flat likelihood and MATLAB R2023b stops
% elsewhere (39.49 for 40.14 in R), and with rw/equal/arma(0,0) the irregular
% is not identified (the macOS arm64 wheel of Python removed it)
r = read_ref(ref_file("uc_forecast"));
expect_uc(tc, UCforecast(li(), model="rw/equal/arma(0,0)"), r.forecast, uc_tol());
end

% ---- UCsetup, then each verb -----------------------------------------------------

function test_steps(tc)
r = read_ref(ref_file("uc_steps"));
tol = uc_tol();
m0 = UCsetup(li(), model="rw/equal/arma(0,0)");
expect_uc(tc, m0, r.setup, tol);
m1 = UCestim(m0);
expect_uc(tc, m1, r.estim, tol);
expect_uc(tc, UCvalidate(m1, printScreen=false), r.validate, tol);
expect_uc(tc, UCcomponents(m1), r.components, tol);
expect_uc(tc, UCfilter(m1), r.filter, tol);
expect_uc(tc, UCsmooth(m1), r.smooth, tol);
expect_uc(tc, UCdisturb(m1), r.disturb, tol);
% UCvalidate prints the table (cat(table) in R)
text = lines(evalc("UCvalidate(m1);"));
expect_text(tc, text, r.validate_text, tol.textRel, tol.textAbs, "UCvalidate");
end

% ---- methods ---------------------------------------------------------------------

function test_methods(tc)
r = read_ref(ref_file("uc_methods"));
tol = uc_tol();
y = li();
mu = UC(y, model="rw/equal/arma(0,0)");
m1 = UCestim(UCsetup(y, model="rw/equal/arma(0,0)"));
[ll, df, nobs] = logLik(mu);
expect_ref(tc, ll, r.logLik, tol.crit, "logLik");
tc.verifyEqual(df, r.df, "df");
tc.verifyEqual(nobs, r.nobs, "nobs");
expect_ref(tc, AIC(mu), r.AIC, tol.crit, "AIC");
expect_ref(tc, BIC(mu), r.BIC, tol.crit, "BIC");
% coef is p, with its names (compared with R in test_steps)
tc.verifyEqual(coef(mu), mu.p, "coef");
expect_p(tc, coef(mu), r.coef, tol.par, "coef");
expect_p(tc, coef(m1), r.coef_estim, tol.par, "coef of UCestim");
expect_ref(tc, residuals(mu), r.residuals, tol.comp, "residuals");
expect_ref(tc, residuals(m1), r.residuals_estim, tol.comp, "residuals of UCestim");
expect_ref(tc, fitted(mu), r.fitted, tol.comp, "fitted");
% R stops: fitted.UComp refers to an object x that does not exist
expect_error(tc, @() fitted(m1), "UComp:fitted", r.fitted_estim);
p = predict(mu);
expect_ref(tc, p, r.predict, tol.fore, "predict");
tc.verifyEqual(string(p.Properties.VariableNames), ["frcst", "lower", "upper"]);
expect_first(tc, p, r.predictTime, "predict");
expect_ref(tc, predict(mu, level=0.8), r.predict_level, tol.fore, "predict, level 0.8");
expect_ref(tc, predict(mu, n_ahead=6), r.predict_h, tol.fore, "predict, n_ahead 6");
p = predict(mu, newdata=y(y.Time <= datetime(2010, 12, 1), :));
expect_ref(tc, p, r.predict_new, tol.fore, "predict, newdata");
expect_first(tc, p, r.predict_newTime, "predict, newdata");
end

function test_tsdiag(tc)
% The numbers of the three plots: acf(v, na.action = na.pass) and the p values
% of Box.test(v, i, "Ljung-Box"), i = 1, ..., gof_lag
r = read_ref(ref_file("uc_tsdiag"));
y = li();
m1 = UCestim(UCsetup(y, model="rw/equal/arma(0,0)"));
v = UCfilter(m1).v;
f = figure(Visible = "off");
cleanup = onCleanup(@() close(f));
tl = tsdiag(m1);
ax = flip(findobj(tl, Type = "axes"));
tc.verifyEqual(string(arrayfun(@(a) string(a.Title.String), ax)), ...
    ["Standardized Residuals"; "ACF of Residuals"; "p values for Ljung-Box statistic"]);
expect_ref(tc, findobj(ax(1), Type = "stem").YData, v.v, 1e-12, "residuals");
% (the acf of the innovations, with their tolerance in test_steps: 1.6e-4 here)
expect_ref(tc, findobj(ax(2), Type = "stem").YData, r.acf, uc_tol().comp, "acf");
% (the p values amplify the differences of the acf: 5.7e-4 on average in Python)
expect_ref(tc, findobj(ax(3), Type = "line").YData, r.pval, 2e-3, "Ljung-Box p values");
tl = tsdiag(m1, gof_lag=5);
ax = flip(findobj(tl, Type = "axes"));
expect_ref(tc, findobj(ax(3), Type = "line").YData, r.pval5, 2e-3, "Ljung-Box p values");
tc.verifyEqual(r.estim, "ok");
% R stops when u is NULL (objects of UC without inputs)
tc.verifyEqual(r.uc, "error");
expect_error(tc, @() tsdiag(UC(y, model="rw/equal/arma(0,0)")), "UComp:tsdiag", ...
    "argument is of length zero");
end

% ---- other series and options ----------------------------------------------------

function test_numeric(tc)
% Numeric vector with periods (seas is 1, frequency() of a vector in R)
y = la();
expect_uc(tc, UC(y.airpas(1:120), model="llt/equal/arma(0,0)", h=12, periods=12 ./ (1:6)), ...
    read_ref(ref_file("uc_numeric")), uc_tol());
end

function test_disturb_numeric(tc)
% UCdisturb of a numeric vector: as R, eta has as many columns as states
% (13), the 240 disturbances recycled, with R's warning (MATLAB/DESIGN.md,
% "Posibles errores de R")
r = read_ref(ref_file("uc_disturb_numeric"));
y = la();
m = UCsetup(y.airpas(1:120), model="llt/equal/arma(0,0)", periods=12 ./ (1:6));
tc.verifyWarning(@() UCdisturb(m), "UComp:UCcommand");
state = warning("off", "UComp:UCcommand");
restore = onCleanup(@() warning(state));
lastwarn("");
m = UCdisturb(m);
[msg, id] = lastwarn();
tc.verifyEqual(string(id), "UComp:UCcommand");
tc.verifyEqual(string(msg), r.warning);
tc.verifySize(m.eta, size(r.eta));
tol = uc_tol();
expect_ref(tc, m.eta, r.eta, tol.comp, "eta");
expect_ref(tc, m.eps, r.eps, tol.comp, "eps");
end

function test_annual(tc)
% log(aggregate(USgdp, nfrequency = 1)): sums of the complete years, with
% llt/none/none. Not the identification: R chooses dt/none/none/none and
% MATLAB R2022b dt/none/none/arma(0,0) (167.42 for 166.60). Not
% rw/none/arma(0,0) either (with a single state R returns a and P without
% ts) nor llt/none/arma(0,0) (irregular variance on its bound: 5.8e-9 in R,
% constrained to 0 in MATLAB, which adds a line to the table)
y = load_data("USgdp");
n = floor(height(y) / 4);
x = sum(reshape(y.USgdp(1:4 * n), 4, n), 1)';
ya = timetable(log(x), RowTimes = datetime(year(y.Time(1)) + (0:n - 1)', 1, 1), ...
    VariableNames = "USgdp");
expect_uc(tc, UC(ya, model="llt/none/none"), read_ref(ref_file("uc_annual")), uc_tol());
end

function test_inputs(tc)
% A step from observation 150, with future values (h from u)
y = logy(load_data("sales"));
u = double((1:height(y) + 12)' >= 150);
expect_uc(tc, UC(y, u=u, model="llt/equal/arma(0,0)"), read_ref(ref_file("uc_inputs")), ...
    uc_tol());
end

function test_missing(tc)
% Missing values at the start (the results start at the first observation)
% and in the middle. Q(1) of the printed table: 1.5497 with MATLAB R2022b,
% 1.5509 here and 1.5539 in R
tol = uc_tol();
tol.textRel = 5e-3;
expect_uc(tc, UC(yna(), model="llt/equal/arma(0,0)"), read_ref(ref_file("uc_missing")), tol);
end

function test_options(tc)
r = read_ref(ref_file("uc_options"));
tol = uc_tol();
y = load_data("airpas");
expect_uc(tc, UC(y(y.Time <= datetime(2010, 12, 1), :), model="llt/equal/arma(0,0)", ...
    lambda=[]), r.boxcox, tol);
% Cycle with its period estimated: covp is the inverse of a numerical hessian,
% and its terms of the third and fourth parameters (the cycle) differ by a factor of 2
% (0.0222 and 0.0509, 5.26 and 12.05) with the same parameters to 1e-4. They
% are not compared (Inf), only where the missing values are
tolc = tol;
tolc.covp = Inf;
expect_uc(tc, UC(logy(load_data("USgdp")), model="llt/-20/none/arma(0,0)"), r.cycle, tolc);
expect_uc(tc, UC(yna(), model="llt/equal/arma(0,0)", outlier=4), r.outlier, tol);
g = logy(load_data("gdp"));
% Not log(gdp) with llt/equal/?: another optimum in R2026b with the MEX of
% R2022b (224.00 for 224.36). covp (inverse of a numerical hessian) differs
% from R by 1.4e-3 to 8.2e-3 on average in R2022b and R2023b
tola = tol;
tola.covp = 2e-2;
expect_uc(tc, UC(logy(load_data("ipi")), model="rw/equal/?", arma=true), r.arma, tola);
expect_uc(tc, UC(logy(load_data("USgdp")), criterion="bic"), r.bic, tol);
expect_uc(tc, UC(g, stepwise=true, tTest=true), r.stepwise, tol);
expect_uc(tc, UC(g, trendOptions="rw/llt"), r.trendOptions, tol);
end

function test_verbose(tc)
% UC with verbose prints the progress (the core) and the table (cat(table))
y = la();
text = evalc("m = UC(y, model=""llt/equal/arma(0,0)"", verbose=true);");
tc.verifyTrue(endsWith(strtrim(text), strtrim(strjoin(m.table, " "))));
tc.verifyTrue(m.verbose);
tc.verifyEmpty(evalc("m2 = UC(y, model=""llt/equal/arma(0,0)"");"));
end

function test_hp(tc)
% UChp: lambda is not used, as in R (MATLAB/DESIGN.md, "Posibles errores de R")
r = read_ref(ref_file("uc_hp"));
y = load_data("USgdp");
h = UChp(y);
expect_ref(tc, h, r.hp, tol_comp(), "UChp");
expect_first(tc, h, r.time, "UChp");
tc.verifyTrue(r.same);
tc.verifyEqual(UChp(y, 100), h);
end

% ---- errors ----------------------------------------------------------------------

function test_errors(tc)
r = read_ref(ref_file("uc_errors"));
y = la();
expect_error(tc, @() UCsetup(y.airpas), "UComp:UCsetup", r.periods);
ys = y;
ys.airpas(1:10:end) = NaN;
expect_error(tc, @() UCsetup(ys), "UComp:UCsetup", r.consecutive);
% Invalid model: the core prints its message and the model is "error"
text = evalc("me = UC(y, model=""xxx/equal/arma(0,0)"");");
tc.verifyEqual(me.model, r.model);
tc.verifyEqual(lines(text), r.model_text);
expect_error(tc, @() disp(me), "UComp:print", r.print);
expect_error(tc, @() UCestim(me), "UComp:UCcommand", r.estim);
% getp0 always stops in R (MATLAB/DESIGN.md, "Posibles errores de R")
expect_error(tc, @() getp0(y, model="llt/equal/arma(0,0)"), "UComp:getp0", r.getp0);
expect_error(tc, @() getp0(y, model="llt/?/arma(0,0)"), "UComp:getp0", r.getp0_ask);
end

% ---- helpers ---------------------------------------------------------------------

function tol = uc_tol()
% See the header of this file for the reasons and the measured differences
tol = struct(crit = 1e-5, par = 1e-3, covp = 1e-3, fore = 1e-3, comp = 1e-3, ...
    textRel = 2e-3, textAbs = 1e-3);
end

function t = tol_comp()
t = 1e-6;
end

function y = la()
y = logy(load_data("airpas"));
end

function y = li()
% log(ipi): rw/equal/arma(0,0) in test_forecast, test_steps, test_methods and
% test_tsdiag
y = logy(load_data("ipi"));
end

function y = logy(y)
y{:, 1} = log(y{:, 1});
end

function y = yna()
% log(airpas) to December 2010 with missing values at 1:5 and 100:105
y = la();
y = y(y.Time <= datetime(2010, 12, 1), :);
y{[1:5, 100:105], 1} = NaN;
end

function t = lines(text)
t = splitlines(string(text));
if t(end) == ""
    t(end) = [];
end
end

function expect_first(tc, x, info, msg)
start = info.start;
tc.verifyEqual(x.Properties.RowTimes(1), ...
    datetime(start(1), (start(2) - 1) * 12 / info.frequency + 1, 1), msg + " (first date)");
end

function expect_error(tc, f, id, msg)
try
    f();
    tc.verifyFail("no error: " + msg);
catch err
    tc.verifyEqual(string(err.identifier), id);
    tc.verifyEqual(string(err.message), msg);
end
end

function expect_p(tc, actual, expected, tol, msg)
% p (coef) without the variances at zero, as in expect_uc
pa = actual{:, 1};
zero = expected < -5;
tc.verifyTrue(all(pa(zero) < -5), msg + " (variances at zero)");
expect_ref(tc, pa(~zero), expected(~zero), tol, msg);
end
