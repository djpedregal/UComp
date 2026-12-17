function tl = tsDisplay(y, options)
%TSDISPLAY Displays time series plot with autocorrelation functions.
%   tsDisplay(Y) plots Y and, below, its ACF and PACF, in the current
%   figure.
%   tsDisplay(Y, nCoef=N, nPar=K) sets other options (name=value).
%   TL = tsDisplay(...) returns the tiled layout.
%
%   Arguments:
%     Y      a numeric vector, a timetable or a model (ETS, TETS or UComp
%            object: its residuals)
%     nCoef  number of autocorrelation coefficients to estimate (default 25;
%            at least the seasonal period of Y)
%     nPar   number of parameters in a model if Y is a residual
%     s      seasonal period, number of observations per year (not used, as
%            in R: the frequency of Y is used)
%
%   Value:
%     No return value, called for side effects
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     tsDisplay(y);
%
%   See also tests, sumStats, gaussTest, ident, cusum, varTest, slide,
%   plotSlide, Accuracy.
arguments
    y
    options.nCoef = 25
    options.nPar = 0
    options.s = NaN
end
d = diagSeries(y, "tsDisplay");
% as R: the rounded values of the table of ident, and the bands with the
% length of the series (missing values at both ends included)
LB = identTable(d, options.nCoef, options.nPar, "tsDisplay");
t = tiledlayout(2, 2);
ax = nexttile(t, [1, 2]);
plot(ax, d.time, d.x, "k", Tag = "series");
drawBar(nexttile(t), LB.SACF, d.frequency, numel(d.x), "ACF");
drawBar(nexttile(t), LB.SPACF, d.frequency, numel(d.x), "PACF");
if nargout > 0
    tl = t;
end
end
