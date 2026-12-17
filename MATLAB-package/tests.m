function out = tests(y, options)
%TESTS Tests on a time series.
%   OUT = tests(Y) runs multiple tests on Y, including summary statistics,
%   autocorrelation, Gaussianity and heteroskedasticity, returns them as
%   text and plots Y, its ACF and PACF, its histogram and QQ plot, and its
%   CUSUM and CUSUMsq in the current figure.
%   OUT = tests(Y, parts=P, nCoef=N, nPar=K, s=S, avoid=A) sets other
%   options (name=value).
%
%   Arguments:
%     Y      a numeric vector, a timetable or a model (ETS, TETS or UComp
%            object: its residuals, without the first avoid ones)
%     parts  proportion of sample to include in ratio of variances test
%            (default 1/3)
%     nCoef  number of autocorrelation coefficients to estimate (default
%            min(25, length / 4))
%     nPar   number of parameters in a model if Y is a residual
%     s      seasonal period, number of observations per year (default:
%            the frequency of Y; with a model, that of its residuals)
%     avoid  number of observations to avoid at beginning of sample to
%            eliminate initial effects (only with a model; default 16)
%
%   Value:
%     Table with all test results: a string array with the lines printed
%     by R (each one ending in a newline), to show with
%     fprintf("%s", OUT) (cat in R).
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     out = tests(y);
%     fprintf("%s", out);
%
%   See also sumStats, gaussTest, ident, cusum, varTest, slide, plotSlide,
%   Accuracy, tsDisplay.
arguments
    y
    options.parts = 1 / 3
    options.nCoef = []
    options.nPar = 0
    options.s = []
    options.avoid = 16
end
d = diagSeries(y, "tests");
s = options.s;
if d.isModel
    d.x = d.x(options.avoid + 1:end);
    d.time = d.time(options.avoid + 1:end);
    d.length = numel(d.x);
    d.missing = sum(isnan(d.x));
    s = d.frequency;
elseif isempty(s)
    s = d.frequency;
end
nCoef = options.nCoef;
if isempty(nCoef)
    nCoef = min(25, numel(d.x) / 4);
end
% Summary statistics
st = sumStatsTable(d, 5);
% (the row names of R end in a space, which MATLAB removes from RowNames)
sumS = rPrint({st{:, 1}}, "Serie 1", string(st.Properties.RowNames) + " ");
% Autocorrelation tests
nCoef = max(floor(nCoef), 1);
LB = identTable(d, nCoef, options.nPar, "tests");
LBs = rPrint({LB.SACF, LB.sa, LB.LB, LB.("p.val"), LB.SPACF, LB.sp}, ...
    string(LB.Properties.VariableNames), string(1:height(LB)));
% Gaussianity tests
x = d.x(~isnan(d.x));
[W, p] = shapiroWilk(x, "tests");
pGs = [""; sprintf("\tShapiro-Wilk normality test"); ""; "data:  x"; ...
    "W = " + strtrim(rFormat(W, 5)) + ", p-value " + formatPval(p); ""];
% Ratio of variance tests
c = cusumData(d);
vt = varTestTable(d, options.parts);
pVars = rPrint({vt.Portion_of_data, vt.F_statistic, vt.("p.value")}, ...
    string(vt.Properties.VariableNames), "");
out = ["Summary statistics:" + newline; "==================" + newline; sumS; newline; ...
    "Autocorrelation tests:" + newline; "=====================" + newline; LBs; newline; ...
    "Gaussianity tests:" + newline; "=================" + newline; pGs; newline; ...
    "Ratio of variance tests:" + newline; "=======================" + newline; pVars];
noNewline = ~endsWith(out, newline);
out(noNewline) = out(noNewline) + newline;
% Plotting
t = tiledlayout(5, 2);
ax = nexttile(t, [2, 2]);
plot(ax, d.time, d.x, "k", Tag = "series");
% as R: the rounded values of the table, and the bands with the length of
% the series (missing values at both ends included)
drawBar(nexttile(t, 5), LB.SACF, s, numel(d.x), "ACF");
drawBar(nexttile(t, 6), LB.SPACF, s, numel(d.x), "PACF");
drawGauss(nexttile(t, 7), nexttile(t, 8), x);
drawCusum(nexttile(t, 9), nexttile(t, 10), c);
end

function s = formatPval(p)
% "= " + format.pval(p, digits = 4) of R, or "< 2.2e-16"
if p < eps
    s = "< 2.2e-16";
else
    s = "= " + strtrim(rFormat(p, 4));
end
end
