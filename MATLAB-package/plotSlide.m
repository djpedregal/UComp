function outj = plotSlide(py1, y, orig, step, errorFun, options)
%PLOTSLIDE Plot summarised results from slide.
%   E = plotSlide(PY1, Y, ORIG, STEP, ERRORFUN) computes the forecasting
%   errors of the output PY1 of slide with the function ERRORFUN, and plots
%   them aggregated (mean by default) across origins and series, by
%   horizon, one line per method.
%   E = plotSlide(..., collectFun=F, methods=NAMES) sets other options
%   (name=value).
%
%   Details:
%     ERRORFUN is called as ERRORFUN(F, ACTUAL), with F the h forecasts of
%     one method at one origin and ACTUAL the series from its start to the
%     end of the forecasts (orig + (i - 1) * step + h for origin i): the
%     series as given for one series, its values (a column) for several.
%     It returns h errors.
%
%   Arguments:
%     PY1         output from slide function
%     Y           a vector, matrix or cell array of time series (the same
%                 used in slide call)
%     ORIG        starting forecasting origin (the same used in slide call)
%     STEP        observations ahead to move the forecasting origin (the
%                 same used in slide call; 1 by default in R, but MATLAB
%                 does not allow optional arguments before ERRORFUN)
%     ERRORFUN    user function to calculate error measures
%     collectFun  aggregation function (default @mean; @median, etc.).
%                 Missing values are removed before calling it.
%     methods     names of the methods for the legend (the second output of
%                 slide; the dimnames of PY1 in R)
%
%   Value:
%     An array of forecasting errors of dimensions (horizon x nOrigs x
%     nModels x nSeries)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     forecFun = @(y, h) [repmat(mean(y.airpas), h, 1), repmat(y.airpas(end), h, 1)];
%     [py, methods] = slide(y, 600, forecFun, h=6);
%     errorFun = @(f, y) f - y.airpas(end - numel(f) + 1:end);
%     e = plotSlide(py, y, 600, 1, errorFun);
%
%   See also slide, Accuracy, tests, sumStats, gaussTest, ident, cusum,
%   varTest, tsDisplay.
arguments
    py1
    y
    orig
    step
    errorFun
    options.collectFun = @mean
    options.methods = []
end
[h, nOrigs, nMethods, nSeries] = size(py1);
py = py1;
outj = NaN(h, nOrigs, nMethods, nSeries);
% Converting list of lists to just a list of time series
yisList = iscell(y);
if yisList && iscell(y{1})
    y = cellfun(@(x) x{1}, y, UniformOutput = false);
end
for i = 1:nOrigs
    last = orig + (i - 1) * step + h;
    if yisList
        actuali = cellfun(@(serie) firstRows(serie, last), y, UniformOutput = false);
    else
        actuali = firstRows(y, last);
    end
    aux = reshape(py(:, i, :, :), h, nMethods, nSeries);
    if nSeries == 1
        for j = 1:nMethods
            outj(:, i, j, 1) = errorFun(aux(:, j, 1), actuali);
        end
    else
        for k = 1:nSeries
            for j = 1:nMethods
                if yisList
                    auxx = column(actuali{k}, 1);
                else
                    auxx = column(actuali, k);
                end
                outj(:, i, j, k) = errorFun(aux(:, j, k), auxx);
            end
        end
    end
end
metrics = NaN(h, nMethods);
for m = 1:nMethods
    for j = 1:h
        v = outj(j, :, m, :);
        v = v(~isnan(v));
        metrics(j, m) = options.collectFun(v(:));
    end
end
plot(1:h, metrics);
names = options.methods;
if isempty(names)
    names = "Series " + (1:nMethods);
end
legend(names);
xlabel("Time");
end

function z = firstRows(x, k)
% subset(x, end = k): the first k values of a series
if isvector(x) && ~istimetable(x) && ~istable(x)
    z = x(1:k);
    z = z(:);
else
    z = x(1:k, :);
end
end

function v = column(x, k)
% as.vector(x[, k]): the values of column k
if istimetable(x) || istable(x)
    x = x{:, :};
end
if isvector(x)
    x = x(:);
end
v = x(:, k);
end
