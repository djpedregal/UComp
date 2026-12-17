function out = gaussTest(y, options)
%GAUSSTEST Gaussianity tests.
%   gaussTest(Y) plots the histogram of Y with its kernel density and the
%   Gaussian density, and its normal QQ plot, in the current figure.
%   S = gaussTest(Y, runFromTests=true) does not plot and returns the
%   Shapiro-Wilk test.
%
%   Arguments:
%     Y             a numeric vector, a timetable or a model (ETS, TETS or
%                   UComp object: its residuals). Missing values are left
%                   out.
%     runFromTests  internal check
%
%   Value:
%     No return value, called for side effects (with runFromTests=true, a
%     struct with the Shapiro-Wilk statistic W and its p value, as
%     shapiro.test in R; without it, the tiled layout if asked for).
%
%   As in R, the Shapiro-Wilk test is always computed, so Y needs between 3
%   and 5000 values, not all identical.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     gaussTest(y);
%
%   See also tests, sumStats, ident, cusum, varTest, slide, plotSlide,
%   Accuracy, tsDisplay.
arguments
    y
    options.runFromTests = false
end
d = diagSeries(y, "gaussTest");
x = d.x(~isnan(d.x));
[W, p] = shapiroWilk(x, "gaussTest");
if options.runFromTests
    out = struct("W", W, "p_value", p);
    return
end
tl = tiledlayout(2, 1);
drawGauss(nexttile(tl), nexttile(tl), x);
if nargout > 0
    out = tl;
end
end
