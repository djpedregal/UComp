function out = Accuracy(py, y, stdpy, options)
%ACCURACY Accuracy for time series y and several forecasting methods py.
%   T = Accuracy(PY, Y) measures the accuracy of the forecasts PY (h x
%   nMethods x nSeries) of the series Y (n x nSeries; its last h values are
%   the actual values the forecasts are compared with).
%   T = Accuracy(PY, Y, STDPY) also measures the prediction intervals, with
%   the standard deviations STDPY of the forecasts.
%   T = Accuracy(PY, Y, STDPY, pval=P, s=S, collectFun=F) sets other options
%   (name=value).
%
%   Details:
%     With errors e = forecast - actual, the measures are:
%       Bias: mean of e.
%       MAE: mean of |e|.
%       Bias+MAE: |Bias| + MAE.
%       RMSE: square root of the mean of e^2.
%       MASE: MAE divided by the in-sample MAE of the seasonal naive
%         forecast (only when y is longer than the forecasting horizon).
%       RMSSE: RMSE divided by the in-sample RMSE of the seasonal naive
%         forecast (only when y is longer than the forecasting horizon).
%     When STDPY is given, the prediction intervals are PY +/- z * STDPY,
%     with z the Gaussian quantile for a pval% interval, and with
%     alpha = 1 - pval/100:
%       Coverage: percentage of actual values inside the interval.
%       Range: mean width of the interval (upper - lower).
%       MIS: mean interval score, the mean of (upper - lower), plus
%         2/alpha * (lower - y) when y < lower, plus 2/alpha * (y - upper)
%         when y > upper.
%       Pinball_lower, Pinball_upper: mean pinball loss of the lower bound
%         (quantile alpha/2) and of the upper bound (quantile 1 - alpha/2).
%     Each measure is computed for every series (missing values left out)
%     and then aggregated across series with collectFun.
%
%     If PY and Y are both timetables, they are cut to their common dates:
%     forecasts after the end of Y are left out, and so are the data of Y
%     after the last forecast.
%
%   Arguments:
%     PY          matrix of forecasts (h x nMethods x nSeries): a numeric
%                 array, or a timetable (or table) with one variable per
%                 method for one series. A numeric column is one method.
%     Y           a matrix of actual values (n x nSeries), or a timetable
%     STDPY       standard deviations of the forecasts, of the same
%                 dimensions as PY (default [], no interval measures)
%     pval        nominal coverage of the prediction intervals, in percent
%                 (default 95)
%     s           seasonal period, number of observations per year (default:
%                 the frequency of Y, 1 if it is numeric)
%     collectFun  aggregation function across series (default @mean;
%                 @median, etc.). Missing values are removed before calling
%                 it (na.rm = TRUE in R).
%
%   Value:
%     Table of accuracy results (one row per method, with the method names
%     as row names when PY is a table or timetable)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     yt = y(1:621, :);
%     py = repmat(yt.airpas(end - 11:end), 2, 1);   % seasonal naive
%     py = array2timetable([py, repmat(yt.airpas(end), 24, 1)], ...
%         RowTimes=y.Time(622:645), VariableNames=["snaive", "naive"]);
%     Accuracy(py, y, s=12)
%     stdpy = py;
%     stdpy{:, :} = repmat(sqrt(1:24)' * 40, 1, 2);
%     Accuracy(py, y, stdpy, pval=90)
%
%   See also tests, sumStats, gaussTest, ident, cusum, varTest, slide,
%   plotSlide, tsDisplay.
arguments
    py
    y
    stdpy = []
    options.pval = 95
    options.s = []
    options.collectFun = @mean
end
pval = options.pval;
collectFun = options.collectFun;
intervals = ~isempty(stdpy);
methods = [];
if istimetable(py) || istable(py)
    methods = string(py.Properties.VariableNames);
end
if intervals
    if ~isnumeric(pval) || numel(pval) ~= 1 || isnan(pval) || pval <= 0 || pval >= 100
        error("UComp:Accuracy", "Input 'pval' should be a number between 0 and 100!!!");
    end
    if ~isequal(size(values(stdpy)), size(values(py)))
        error("UComp:Accuracy", "Input 'stdpy' should have the same dimensions as 'py'!!!");
    end
end
s = options.s;
if isempty(s)
    s = 1;
    if istimetable(y)
        f = tsData(y, "Accuracy").frequency;
        if ~isempty(f)
            s = f;
        end
    end
end
if istimetable(py) && istimetable(y)
    tpy = py.Properties.RowTimes;
    ty = y.Properties.RowTimes;
    if min(tpy) > max(ty)
        error("UComp:Accuracy", "No errors to estimate, check dates!!!");
    end
    if max(tpy) > max(ty)
        % Cut forecasts
        [~, k] = min(abs(max(ty) - tpy));
        py = py(1:k, :);
        if intervals
            stdpy = rows(stdpy, k);
        end
    end
    if max(ty) > max(tpy)
        % Cut time series
        [~, k] = min(abs(max(tpy) - ty));
        y = y(1:k, :);
    end
end
py = values(py);
y = values(y);
if intervals
    stdpy = values(stdpy);
end
if isvector(y)
    y = y(:);
end
[h, ny, nSeries] = size(py);
n = size(y, 1);
insample = false;
if n > h
    insample = true;
elseif n < h
    error("UComp:Accuracy", "Insample data should be longer than forecasting horizon!!!");
end
namesc = ["Bias", "MAE", "Bias+MAE", "RMSE"];
if insample
    namesc = [namesc, "MASE", "RMSSE"];
end
if intervals
    namesc = [namesc, "Coverage", "Range", "MIS", "Pinball_lower", "Pinball_upper"];
    alpha = 1 - pval / 100;
    z = -sqrt(2) * erfcinv(2 * (1 - alpha / 2));
end
res = NaN(ny, numel(namesc));
yh = reshape(y(end - h + 1:end, :), h, nSeries);
if insample
    fRW = y(s + 1:n - h, :) - y(1:n - h - s, :);
end
pinball = @(y, q, tau) (y >= q) .* tau .* (y - q) + (y < q) .* (1 - tau) .* (q - y);
for i = 1:ny
    f = reshape(py(:, i, :), h, nSeries);
    e = f - yh;
    bias = colMeans(e);
    mae = colMeans(abs(e));
    rmse = sqrt(colMeans(e .* e));
    aux = [bias, mae, abs(bias) + mae, rmse];
    if insample
        aux = [aux, mae ./ colMeans(abs(fRW)), rmse ./ sqrt(colMeans(fRW .* fRW))]; %#ok<AGROW>
    end
    if intervals
        sd = reshape(stdpy(:, i, :), h, nSeries);
        lower = f - z * sd;
        upper = f + z * sd;
        mis = upper - lower + 2 / alpha * ((lower - yh) .* (yh < lower) + ...
            (yh - upper) .* (yh > upper));
        inside = double(yh >= lower & yh <= upper);
        inside(isnan(yh) | isnan(lower) | isnan(upper)) = NaN;
        aux = [aux, 100 * colMeans(inside), colMeans(upper - lower), colMeans(mis), ...
            colMeans(pinball(yh, lower, alpha / 2)), colMeans(pinball(yh, upper, 1 - alpha / 2))]; %#ok<AGROW>
    end
    for j = 1:size(aux, 2)
        v = aux(:, j);
        res(i, j) = collectFun(v(~isnan(v)));
    end
end
out = array2table(res, VariableNames = namesc);
if ~isempty(methods) && numel(methods) == ny
    out.Properties.RowNames = methods;
end
end

function m = colMeans(x)
% colMeans(x, na.rm = TRUE) in R, one row per series
m = mean(x, 1, "omitnan")';
end

function x = values(x)
if istimetable(x) || istable(x)
    x = x{:, :};
end
end

function x = rows(x, k)
if istable(x) || istimetable(x)
    x = x(1:k, :);
else
    x = x(1:k, :, :);
end
end
