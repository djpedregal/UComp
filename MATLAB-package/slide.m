function [out, methods] = slide(y, orig, forecFun, varargin)
%SLIDE Rolling forecasting of a matrix of time series.
%   PY = slide(Y, ORIG, FORECFUN) runs the forecasting methods implemented in
%   the function FORECFUN h steps ahead along the time series Y, starting at
%   forecasting origin ORIG and moving the origin step observations ahead.
%   PY = slide(Y, ORIG, FORECFUN, ARG1, ARG2, ..., h=H, step=S, window=W,
%   parallel=P) passes ARG1, ARG2, ... to FORECFUN and sets other options
%   (name=value, after the arguments for FORECFUN).
%   [PY, METHODS] = slide(...) also returns the names of the methods.
%
%   Details:
%     FORECFUN is called as FORECFUN(DATA, H, ARG1, ARG2, ...) and returns
%     an H x nModels matrix of forecasts (or a table or timetable, whose
%     variable names are the names of the methods). DATA is the series
%     (numeric or a timetable) up to the origin, or, if Y is a cell array of
%     cell arrays, the cell array of that series with the series up to the
%     origin as its first element (the type of input is detected by calling
%     FORECFUN with both). Forecasts of several series may be run in
%     parallel by setting parallel to true (parfor: in series without
%     Parallel Computing Toolbox). A fixed window width may be specified
%     with input window. The output is of dimensions
%     (h, nOrigs, nModels, nSeries).
%
%     As in R, the forecasts of the first origin use the whole series Y (not
%     the data up to ORIG), the data of the later origins end at ORIG + 1,
%     ORIG + 2, ... whatever step is, and with window they start at
%     ORIG - window + step.
%
%   Arguments:
%     Y         a vector, a matrix (one series per column), a timetable or
%               a cell array of time series (all of the same length), or a
%               cell array of cell arrays whose first element is the series
%     ORIG      starting forecasting origin
%     FORECFUN  user function that implements forecasting methods
%     ARG1...   rest of inputs to FORECFUN
%     h         forecasting horizon (default 12)
%     step      observations ahead to move the forecasting origin (default 1)
%     output    output true/false (not used, as in R)
%     window    fixed window width in number of observations (NaN for non
%               fixed, the default)
%     parallel  run forecasts in parallel (default false)
%
%   Value:
%     An array of forecasts of dimensions (horizon x nOrigs x nModels x
%     nSeries); METHODS are the names of the models (dimnames of the third
%     dimension in R), [] if FORECFUN does not give them.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     forecFun = @(y, h) [repmat(mean(y.airpas), h, 1), repmat(y.airpas(end), h, 1)];
%     py = slide(y, 600, forecFun, h=6);
%     size(py)
%
%   See also plotSlide, Accuracy, tests, sumStats, gaussTest, ident, cusum,
%   varTest, tsDisplay.
[args, opt] = slideOptions(varargin, struct(h = 12, step = 1, output = true, ...
    window = NaN, parallel = false));
h = opt.h;
% Data preparation
yisList = iscell(y);
yisListList = yisList && iscell(y{1});
if ~yisList
    if istimetable(y) && width(y{:, :}) > 1
        vals = y{:, :};
        nSeries = size(vals, 2);
        times = y.Properties.RowTimes;
        series = cell(nSeries, 1);
        for k = 1:nSeries
            series{k} = {timetable(vals(:, k), RowTimes = times, VariableNames = "Series " + k)};
        end
        y = series;
    elseif isnumeric(y) && ~isvector(y)
        nSeries = size(y, 2);
        y = arrayfun(@(k) {y(:, k)}, (1:nSeries)', UniformOutput = false);
    else
        nSeries = 1;
        if isnumeric(y)
            y = y(:);
        end
        y = {{y}};
    end
elseif ~yisListList
    nSeries = numel(y);
    y = cellfun(@(x) {x}, y(:), UniformOutput = false);
else
    nSeries = numel(y);
    y = y(:);
end
% Kind of input of forecFun
test1 = works(@() forecFun(y{1}, h, args{:}));
test2 = works(@() forecFun(y{1}{1}, h, args{:}));
if test1 && ~test2
    isList = true;
elseif ~test1 && test2
    isList = false;
else
    isList = yisList;
end
% Running
listOut = cell(nSeries, 1);
names = cell(nSeries, 1);
if opt.parallel && nSeries > 1
    parfor k = 1:nSeries
        [listOut{k}, names{k}] = slideAux(y{k}, orig, forecFun, h, opt.step, opt.output, ...
            false, opt.window, false, isList, args{:});
    end
else
    for k = 1:nSeries
        [listOut{k}, names{k}] = slideAux(y{k}, orig, forecFun, h, opt.step, opt.output, ...
            false, opt.window, opt.parallel, isList, args{:});
    end
end
% Output array
sz = size(listOut{1}, 1:3);
out = NaN([sz, nSeries]);
for i = 1:nSeries
    if ~isequal(size(listOut{i}, 1:3), sz)
        error("UComp:slide", "number of items to replace is not a multiple of replacement length");
    end
    out(:, :, :, i) = listOut{i};
end
methods = names{1};
end

function ok = works(f)
try
    f();
    ok = true;
catch
    ok = false;
end
end

function [args, opt] = slideOptions(c, opt)
% Name-value options at the end of c (h, step...), the rest for forecFun
args = {};
names = string(fieldnames(opt));
i = 1;
while i <= numel(c)
    if (ischar(c{i}) || (isstring(c{i}) && isscalar(c{i}))) && i < numel(c) && ...
            any(strcmpi(names, string(c{i})))
        opt.(names(strcmpi(names, string(c{i})))) = c{i + 1};
        i = i + 2;
    else
        args{end + 1} = c{i}; %#ok<AGROW>
        i = i + 1;
    end
end
end
