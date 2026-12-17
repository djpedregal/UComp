function out = cusum(y, options)
%CUSUM Cusum and cusumsq tests.
%   cusum(Y) plots the CUSUM and CUSUMsq of Y with their bands in the
%   current figure.
%
%   Arguments:
%     Y            a numeric vector, a timetable or a model (ETS, TETS or
%                  UComp object: its residuals). Missing values at the start
%                  and at the end are left out.
%     runFromTest  internal check variable: true does not plot
%
%   Value:
%     No return value, called for side effects (with runFromTest=true, a
%     struct with the lines: cusum, cusumBand, cusumsq, cusumsqBand; without
%     it, the tiled layout if asked for).
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     cusum(y);
%
%   See also tests, sumStats, gaussTest, ident, varTest, slide, plotSlide,
%   Accuracy, tsDisplay.
arguments
    y
    options.runFromTest = false
end
c = cusumData(diagSeries(y, "cusum"));
if options.runFromTest
    out = c;
    return
end
tl = tiledlayout(2, 1);
drawCusum(nexttile(tl), nexttile(tl), c);
if nargout > 0
    out = tl;
end
end
