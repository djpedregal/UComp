function [out, names] = slideAux(y, orig, forecFun, h, step, output, graph, window, parallel, isList, varargin) %#ok<INUSD>
%SLIDEAUX Auxiliary function run from slide (one time series).
%   [OUT, NAMES] = slideAux(Y, ORIG, FORECFUN, H, STEP, OUTPUT, GRAPH,
%   WINDOW, PARALLEL, ISLIST, ...) runs the rolling forecasts of the series
%   Y{1} (Y is a cell array, with the series first). OUT is h x nOrigs x
%   nMethods; NAMES are the names of the methods ([] if FORECFUN does not
%   give them). As slideAux in R: the first origin forecasts with the whole
%   series, and the data of origin j + 1 end at ORIG + j (from
%   ORIG - WINDOW + STEP with a window). OUTPUT, GRAPH and PARALLEL are not
%   used.
n = height(y{1});
if isvector(y{1}) && ~istimetable(y{1})
    n = numel(y{1});
end
if orig > n - h && step > 0
    error("UComp:slide", "wrong sign in 'by' argument");
end
origs = orig:step:n - h;
nOr = numel(origs);
if isList
    outi = forecFun(y, h, varargin{:});
else
    outi = forecFun(y{1}, h, varargin{:});
end
[outi, names] = asMatrix(outi);
nMethods = size(outi, 2);
out = NaN(h, nOr, nMethods);
out(:, 1, :) = reshape(outi, h, 1, nMethods);
for j = 1:nOr - 1
    if isnan(window)
        data = subsetRows(y{1}, 1, orig + j);
    else
        data = subsetRows(y{1}, orig - window + step, orig + j);
    end
    if isList
        yj = y;
        yj{1} = data;
        f = forecFun(yj, h, varargin{:});
    else
        f = forecFun(data, h, varargin{:});
    end
    f = asMatrix(f);
    if numel(f) ~= h * nMethods
        error("UComp:slide", "number of items to replace is not a multiple of replacement length");
    end
    out(:, j + 1, :) = reshape(f, h, 1, nMethods);
end
end

function [m, names] = asMatrix(x)
% as.matrix(): a vector is a column; the names of a table are the methods
names = [];
if istimetable(x) || istable(x)
    names = string(x.Properties.VariableNames);
    m = x{:, :};
elseif isvector(x)
    m = x(:);
else
    m = x;
end
end

function z = subsetRows(x, from, to)
% subset(x, start = from, end = to) of a ts (forecast::subset.ts)
if isvector(x) && ~istimetable(x)
    z = x(from:to);
    z = z(:);
else
    z = x(from:to, :);
end
end
