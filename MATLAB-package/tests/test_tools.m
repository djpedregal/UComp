function tests = test_tools
%TEST_TOOLS box_cox, inv_box_cox, auxInvBoxCox, invBoxCox, Accuracy, slide,
%   plotSlide and the diagnostic tools (sumStats, ident, gaussTest, cusum,
%   varTest, plotBar, plotAcfPacf, tsDisplay, tests), against the
%   references written by reference/make_reference.R (topic "tools").
%
%   None of these needs an optimizer, so the numbers are compared at 1e-10
%   (exact up to rounding), the printed text exactly, and the plots by the
%   numbers of the objects drawn (R: the layers of the ggplot objects).
tests = functiontests(localfunctions);
end

function setupOnce(tc)
here = fileparts(mfilename("fullpath"));
addpath(fileparts(here), fullfile(here, "helpers"));
tc.TestData.figure = figure(Visible = "off");
end

function teardownOnce(tc)
close(tc.TestData.figure);
end

function setup(tc)
clf(tc.TestData.figure);
set(0, CurrentFigure = tc.TestData.figure);
end

% ---- Box-Cox ---------------------------------------------------------------------

function test_boxcox(tc)
r = read_ref(ref_file("tools_boxcox"));
y = load_data("airpas");
ya = y.airpas;
for k = 1:numel(r.boxcox)
    c = r.boxcox{k};
    expect_ref(tc, box_cox(ya, c.lambda), c.bc, 1e-12, "box_cox " + c.lambda);
    expect_ref(tc, inv_box_cox(box_cox(ya, c.lambda), c.lambda), c.inv, 1e-12, ...
        "inv_box_cox " + c.lambda);
end
% timetables keep their dates
z = box_cox(y, 0.5);
tc.verifyEqual(z.Time, y.Time);
expect_ref(tc, z, r.boxcox{2}.bc, 1e-12, "box_cox of a timetable");
expect_ref(tc, inv_box_cox(z, 0.5), ya, 1e-12, "inv_box_cox of a timetable");
for k = 1:numel(r.aux)
    expect_ref(tc, auxInvBoxCox(log(ya), r.aux{k}.lambda), r.aux{k}.y, 1e-12, ...
        "auxInvBoxCox " + r.aux{k}.lambda);
end
v = log(ya(1:24));
out = invBoxCox(v, repmat(0.01, 24, 1), 0.5);
tc.verifyEqual(string(out.Properties.VariableNames), ["y", "conf-", "conf+"]);
expect_ref(tc, out, r.vector, 1e-12, "invBoxCox of a vector");
expect_ref(tc, invBoxCox(v, (0.01:0.01:0.24)', 0, 1.5), r.vector_const, 1e-12, ...
    "invBoxCox with const");
% a ts in R gives a list (y, conf-, conf+); a timetable, a struct
yt = timetable(v, RowTimes = y.Time(1:24));
out = invBoxCox(yt, repmat(0.01, 24, 1), 0.5);
tc.verifyEqual(string(fieldnames(out))', ["y", "confMinus", "confPlus"]);
expected = struct2cell(r.ts);
expect_ref(tc, out.y, expected{1}, 1e-12, "invBoxCox of a timetable: y");
expect_ref(tc, out.confMinus, expected{2}, 1e-12, "invBoxCox of a timetable: conf-");
expect_ref(tc, out.confPlus, expected{3}, 1e-12, "invBoxCox of a timetable: conf+");
end

% ---- Accuracy --------------------------------------------------------------------

function test_accuracy(tc)
r = read_ref(ref_file("tools_accuracy"));
y = load_data("airpas");
[pyt, sdt] = accuracyForecasts(y);
t = Accuracy(pyt, y);
expect_ref(tc, t, r.ts, 1e-10, "ts");
tc.verifyEqual(string(t.Properties.RowNames), ["snaive"; "naive"; "mean"]);
tc.verifyEqual(string(t.Properties.VariableNames), ...
    ["Bias", "MAE", "Bias+MAE", "RMSE", "MASE", "RMSSE"]);
t = Accuracy(pyt, y, sdt);
expect_ref(tc, t, r.ts_std, 1e-10, "with stdpy");
tc.verifyEqual(string(t.Properties.RowNames), r.ts_names{1});
tc.verifyEqual(string(t.Properties.VariableNames(:)), r.ts_names{2});
expect_ref(tc, Accuracy(pyt, y, sdt, pval=80), r.ts_std80, 1e-10, "pval 80");
expect_ref(tc, Accuracy(pyt, y, s=4), r.ts_s4, 1e-10, "s 4");
expect_ref(tc, Accuracy(pyt, y, sdt, collectFun=@median), r.ts_median, 1e-10, "median");
expect_ref(tc, Accuracy(pyt(1:6, :), y, sdt(1:6, :)), r.short, 1e-10, "short forecasts");
expect_ref(tc, Accuracy(pyt, y(y.Time <= datetime(2022, 3, 1), :)), r.cutY, 1e-10, "cut y");
% One method: a timetable with one variable, or a numeric column (a ts with
% one column in R; a plain vector is an error in R, MATLAB has no vectors
% apart from matrices)
expect_ref(tc, Accuracy(pyt(:, 1), y), r.ts_one, 1e-10, "one method");
tc.verifyEqual(r.err_vector, "Input 'py' should be: h x number of methods x number of series!!!");
% (without dates the last h values of y are the actual ones, as in R: the
% forecasts are cut at the end of airpas, Sep 2022, by hand)
expect_ref(tc, Accuracy(pyt.snaive(pyt.Time <= y.Time(end)), y.airpas, s=12), r.ts_one, ...
    1e-10, "numeric column");
% h x methods x series arrays
[P3, Y3, S3] = accuracyArrays();
expect_ref(tc, Accuracy(P3, Y3, S3, s=12), r.array, 1e-10, "array");
expect_ref(tc, Accuracy(P3, Y3, S3, s=12, collectFun=@median), r.array_median, 1e-10, ...
    "array, median");
Y3na = Y3;
Y3na(115, 2) = NaN;
expect_ref(tc, Accuracy(P3, Y3na, S3, s=12), r.array_na, 1e-10, "array with NaN");
t = Accuracy(P3, Y3(109:120, :), s=12);
expect_ref(tc, t, r.nOnlyH, 1e-10, "only h data");
tc.verifyEqual(string(t.Properties.VariableNames(:)), r.nOnlyH_names);
% Errors
expect_error(tc, @() Accuracy(pyt, y, sdt, pval=100), "UComp:Accuracy", r.err_pval);
expect_error(tc, @() Accuracy(pyt, y, sdt(:, 1:2)), "UComp:Accuracy", r.err_std);
late = pyt(1:12, :);
late.Time = datetime(2030, 1:12, 1)';
expect_error(tc, @() Accuracy(late, y), "UComp:Accuracy", r.err_dates);
expect_error(tc, @() Accuracy(P3, Y3(110:120, :), s=12), "UComp:Accuracy", r.err_short);
end

% ---- slide and plotSlide ---------------------------------------------------------

function test_slide(tc)
r = read_ref(ref_file("tools_slide"));
y = load_data("airpas");
b = y;
b.airpas = log(y.airpas) * 100;
[py, methods] = slide(y, 600, @ff, h=6);
expect_ref(tc, py, r.vector, 1e-12, "vector");
tc.verifySize(py, [6, 40, 2]);
tc.verifyEqual(methods, r.methods');
expect_ref(tc, slide(y, 600, @ff, h=6, step=2), r.step, 1e-12, "step");
expect_ref(tc, slide(y, 600, @ff, h=6, window=24), r.window, 1e-12, "window");
expect_ref(tc, slide(y.airpas, 600, @ff, h=6), r.numeric, 1e-12, "numeric");
y2 = [y.airpas, b.airpas];
s2 = slide(y2, 600, @ff, h=6, step=2);
expect_ref(tc, s2, r.matrix, 1e-12, "matrix");
expect_ref(tc, slide(timetable(y2, RowTimes = y.Time), 600, @ff, h=6, step=2), r.matrix, ...
    1e-12, "timetable with two series");
expect_ref(tc, slide(y2, 600, @ff, h=6, step=2, parallel=true), r.matrix, 1e-12, "parallel");
s3 = slide({y, b}, 600, @ff, h=12, step=3);
expect_ref(tc, s3, r.list, 1e-12, "list");
ll = {{y, 10}, {b, -5}};
expect_ref(tc, slide(ll, 600, @fl, h=12, step=3), r.listlist, 1e-12, "list of lists");
% extra arguments for forecFun
expect_ref(tc, slide(ll, 600, @(x, h, k) fl(x, h) + k, 2, h=12, step=3), r.listlist + 2, ...
    1e-12, "extra arguments");
% plotSlide
expect_ref(tc, plotSlide(py, y, 600, 1, @ef, methods=methods), r.plot_vector, 1e-12, ...
    "plotSlide, vector");
lines = findobj(gcf, Type = "line");
tc.verifyNumElements(lines, 2);
expect_ref(tc, plotSlide(s2, y2, 600, 2, @ef), r.plot_matrix, 1e-12, "plotSlide, matrix");
expect_ref(tc, plotSlide(s3, {y, b}, 600, 3, @ef, collectFun=@median), r.plot_list, 1e-12, ...
    "plotSlide, list");
expect_ref(tc, plotSlide(s3, ll, 600, 3, @ef), r.plot_listlist, 1e-12, "plotSlide, list of lists");
% the first origin uses the whole series, as in R (MATLAB/DESIGN.md)
tc.verifyEqual(py(1, 1, 1), mean(y.airpas), AbsTol = 1e-9);
end

% ---- diagnostic tools ------------------------------------------------------------

function test_sumStats(tc)
r = read_ref(ref_file("tools_diag"));
y = load_data("airpas");
t = sumStats(y);
expect_ref(tc, t, r.sumStats, 1e-12, "sumStats");
tc.verifyEqual(string(t.Properties.VariableNames), "Serie 1");
names = extractBefore(r.sumStats_text(2:end), 22);
tc.verifyEqual(strtrim(string(t.Properties.RowNames)), strtrim(names));
expect_ref(tc, sumStats(yna()), r.sumStats_na, 1e-12, "sumStats with NaN");
expect_ref(tc, sumStats(y.airpas, 2), r.sumStats_dec, 1e-12, "sumStats, 2 decimals");
end

function test_ident(tc)
r = read_ref(ref_file("tools_diag"));
y = load_data("airpas");
t = ident(y, runFromTests=true);
expect_table(tc, t, r.ident, "ident");
expect_table(tc, ident(yna(), runFromTests=true), r.ident_na, "ident with NaN");
% nPar = 2: no degrees of freedom left for lag 1 (NaN, R warns) and 2
tc.verifyWarning(@() ident(y.airpas, nCoef=10, nPar=2, runFromTests=true), "UComp:ident");
w = warning("off", "UComp:ident");
cleanup = onCleanup(@() warning(w));
expect_table(tc, ident(y.airpas, nCoef=10, nPar=2, runFromTests=true), r.ident_par, ...
    "ident with nPar");
% the plot: the ACF and PACF (not rounded) and the seasonal lags
clf;
ident(y);
ax = flip(findobj(gcf, Type = "axes"));
tc.verifyNumElements(ax, 2);
% (the reference is the ACF rounded to 3 decimals: R does not give it
% otherwise)
tc.verifyEqual(round(findobj(ax(1), Tag = "bars").YData(:), 3), r.acf_plot.y, AbsTol = 1e-12);
tc.verifyEqual(round(findobj(ax(2), Tag = "bars").YData(:), 3), r.pacf_plot.y, AbsTol = 1e-12);
tc.verifyEqual(round(findobj(ax(1), Tag = "seasonal").YData(:), 3), r.acf_seas.y, AbsTol = 1e-12);
expect_ref(tc, findobj(ax(1), Tag = "seasonal").XData, r.acf_seas.x, 1e-12, "seasonal lags");
end

function test_gaussTest(tc)
r = read_ref(ref_file("tools_diag"));
y = load_data("airpas");
x = sampleData();
for name = string(fieldnames(r.shapiro))'
    s = gaussTest(x.(name), runFromTests=true);
    expect_ref(tc, [s.W; s.p_value], r.shapiro.(name), 1e-12, "Shapiro-Wilk " + name);
end
s = gaussTest(yna(), runFromTests=true);
expect_ref(tc, [s.W; s.p_value], r.shapiro_na, 1e-12, "Shapiro-Wilk with NaN");
expect_error(tc, @() gaussTest([1, 2]), "UComp:gaussTest", r.shapiro_small);
expect_error(tc, @() gaussTest(repmat(3, 10, 1)), "UComp:gaussTest", r.shapiro_equal);
% the plots
clf;
gaussTest(y);
h = findobj(gcf, Tag = "histogram");
expect_ref(tc, h.BinEdges(1:end - 1), r.hist.xmin, 1e-12, "histogram (xmin)");
expect_ref(tc, h.BinEdges(2:end), r.hist.xmax, 1e-12, "histogram (xmax)");
expect_ref(tc, h.Values, r.hist.density, 1e-12, "histogram (density)");
d = findobj(gcf, Tag = "density");
expect_ref(tc, d.XData, r.dens.x, 1e-12, "density (x)");
expect_ref(tc, d.YData, r.dens.y, 1e-12, "density (y)");
d = findobj(gcf, Tag = "normal");
expect_ref(tc, [d.XData, d.YData], [r.normal.x; r.normal.y], 1e-12, "Gaussian density");
d = findobj(gcf, Tag = "qq");
expect_ref(tc, [d.XData, d.YData], [r.qq.x; r.qq.y], 1e-12, "QQ plot");
d = findobj(gcf, Tag = "qqline");
expect_ref(tc, [d.XData, d.YData], [r.qqline.x; r.qqline.y], 1e-12, "QQ line");
clf;
gaussTest(yna());
h = findobj(gcf, Tag = "histogram");
expect_ref(tc, h.Values, r.hist_na.density, 1e-12, "histogram with NaN");
end

function test_cusum(tc)
r = read_ref(ref_file("tools_diag"));
y = load_data("airpas");
c = cusum(y, runFromTest=true);
expect_ref(tc, c.cusum, r.cusum, 1e-12, "CUSUM");
expect_ref(tc, c.cusumBand, r.cusum_band, 1e-12, "CUSUM band");
expect_ref(tc, c.cusumsq, r.cusumsq, 1e-12, "CUSUMsq");
expect_ref(tc, c.cusumsqBand(:, 1), r.cusumsq_band, 1e-12, "CUSUMsq band");
% with missing values: R plots (ggplot_build) only the values that are not
% missing
c = cusum(yna(), runFromTest=true);
expect_ref(tc, c.cusum(~isnan(c.cusum)), r.cusum_na(~isnan(r.cusum_na)), 1e-12, "CUSUM, NaN");
expect_ref(tc, c.cusumsq(~isnan(c.cusumsq)), r.cusumsq_na(~isnan(r.cusumsq_na)), 1e-12, ...
    "CUSUMsq, NaN");
clf;
cusum(y);
l = findobj(gcf, Tag = "cusum");
expect_ref(tc, l.YData, r.cusum, 1e-12, "CUSUM plot");
end

function test_varTest(tc)
r = read_ref(ref_file("tools_diag"));
y = load_data("airpas");
t = varTest(y);
expect_table(tc, t, r.varTest, "varTest");
expect_table(tc, varTest(y, 0.25), r.varTest_parts, "varTest, parts");
expect_table(tc, varTest(yna()), r.varTest_na, "varTest with NaN");
end

function test_tests(tc)
r = read_ref(ref_file("tools_diag"));
y = load_data("airpas");
out = tests(y);
tc.verifyEqual(out, r.tests);
tc.verifyEqual(tests(y.airpas, nCoef=10, nPar=1), r.tests_ncoef);
tc.verifyEqual(tests(yna()), r.tests_na);
tc.verifyNumElements(findobj(gcf, Type = "axes"), 7);
end

function test_tests_model(tc)
% Residuals of an ETS model (AAN of log(gdp), as in test_ets): the numbers
% of the estimation differ from R in the 6th or 7th digit (see test_ets),
% so the text is compared with expect_text
r = read_ref(ref_file("tools_diag"));
y = load_data("gdp");
y.gdp = log(y.gdp);
m = ETS(y, model="AAN");
expect_text(tc, strip(tests(m), "right", newline), strip(r.tests_model, "right", newline), ...
    1e-3, 1e-3, "tests of a model");
expect_text(tc, strip(tests(m, avoid=4), "right", newline), ...
    strip(r.tests_model_s, "right", newline), 1e-3, 1e-3, "tests of a model, avoid 4");
end

function test_tsDisplay(tc)
r = read_ref(ref_file("tools_diag"));
y = load_data("airpas");
tsDisplay(y);
ax = findobj(gcf, Type = "axes");
tc.verifyNumElements(ax, 3);
% the rounded ACF of the table of ident, as in R
b = findobj(gcf, Tag = "bars");
values = sort([b.YData]);
% (25 coefficients: the first 25 of the 37 of the reference)
expect_ref(tc, values, sort([r.ident.SACF(1:25); r.ident.SPACF(1:25)]), 1e-12, "tsDisplay");
clf;
plotBar(r.ident.SACF, s=12, n=645);
tc.verifyNumElements(findobj(gcf, Tag = "band"), 2);
clf;
tl = plotAcfPacf(r.ident.SACF, r.ident.SPACF, s=12, n=645);
tc.verifyClass(tl, "matlab.graphics.layout.TiledChartLayout");
tc.verifyEmpty(plotAcfPacf(1, 1, runFromTest=true));
end

% ---- helpers ---------------------------------------------------------------------

function f = ff(y, h)
% forecFun of the references: mean and naive (numbers or a timetable)
if istimetable(y)
    y = y{:, 1};
end
if ~isnumeric(y)
    error("ff:input", "not a series");
end
f = table(repmat(mean(y), h, 1), repmat(y(end), h, 1), VariableNames = ["mean", "naive"]);
end

function f = fl(x, h)
% forecFun for lists: the series and a constant to add
y = x{1}{:, 1};
f = [repmat(mean(y) + x{2}, h, 1), repmat(y(end) + x{2}, h, 1)];
end

function e = ef(f, y)
% errorFun of the references: forecasts minus the last values of y
if istimetable(y)
    y = y{:, 1};
end
e = f - y(end - numel(f) + 1:end);
end

function [pyt, sdt] = accuracyForecasts(y)
% Seasonal naive, naive and mean forecasts of the last 24 months of airpas
yt = y.airpas(y.Time <= datetime(2020, 12, 1));
n = numel(yt);
h = 24;
times = datetime(2021, 1:h, 1)';
p = [yt(n - 12 + mod(0:h - 1, 12) + 1), repmat(yt(n), h, 1), repmat(mean(yt), h, 1)];
pyt = array2timetable(p, RowTimes = times, VariableNames = ["snaive", "naive", "mean"]);
s = [sqrt(1:h)' * 40, sqrt(1:h)' * 50, repmat(100, h, 1)];
sdt = array2timetable(s, RowTimes = times, VariableNames = ["snaive", "naive", "mean"]);
end

function [P3, Y3, S3] = accuracyArrays()
a = load_data("airpas");
u = load_data("USgdp");
i = load_data("ipi");
Y3 = [a.airpas(1:120), u.USgdp(1:120), i.ipi(1:120)];
P3 = NaN(12, 3, 3);
S3 = P3;
for k = 1:3
    yk = Y3(1:108, k);
    P3(:, :, k) = [yk(108 - 12 + (1:12)'), repmat(yk(108), 12, 1), repmat(mean(yk), 12, 1)];
    S3(:, :, k) = abs(P3(:, :, k)) * 0.05 * k;
end
end

function y = yna()
% log(airpas) with missing values at 1:3, 50, 51 and 140:144
y = load_data("airpas");
y.airpas = log(y.airpas);
y.airpas([1:3, 50, 51, 140:144]) = NaN;
end

function x = sampleData()
% The samples of the Shapiro-Wilk references (random numbers of R)
x = read_ref(ref_file("tools_samples"));
end

function expect_table(tc, actual, expected, msg)
% A table of R (data.frame) with numbers and strings
tc.verifyEqual(string(actual.Properties.VariableNames), ...
    string(expected.Properties.VariableNames), msg + " (names)");
for v = string(expected.Properties.VariableNames)
    if isnumeric(expected.(v))
        expect_ref(tc, actual.(v), expected.(v), 1e-12, msg + " " + v);
    else
        tc.verifyEqual(string(actual.(v)), string(expected.(v)), msg + " " + v);
    end
end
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
