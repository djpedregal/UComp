function sys = UCcommand(command, sys)
%UCCOMMAND Auxiliary function for UC modelling.
%   M = UCcommand(COMMAND, M) runs COMMAND on the UComp object M (created
%   with UC, UCforecast or UCsetup) and fills in the appropriate
%   properties. COMMAND is "forecast", "validate", "filter", "smooth",
%   "disturb", "components" or "all". The model is estimated (identified, if
%   it has any "?") every time.
%
%   UCestim, UCvalidate, UCcomponents, UCfilter, UCsmooth, UCdisturb and UC
%   call it.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("USgdp");
%     cycle = UChp(y);
%     plot(cycle.Time, cycle.USgdp);
%
%   See also UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCcomponents,
%   UCdisturb.
arguments
    command (1, 1) string
    sys (1, 1) UComp
end
isnullu = false;
if isempty(sys.u)
    isnullu = true;
    sys.u = zeros(1, 2);
end
if sys.model == "error"
    error("UComp:UCcommand", "%s", "ERROR: Model not specified or estimation failed!!" + newline);
end
d = tsData(sys.y, "UCcommand");
isTs = istimetable(sys.y);
y = d.values;
seas = d.frequency;
u = sys.u;
if istimetable(u) || istable(u)
    u = u{:, :};
end
if any(sys.rhos < 0)
    if any(sys.rhos == 1)
        sys.periods = 1;
        sys.rhos = 1;
    else
        sys.periods = seas ./ (1:floor(seas / 2))';
        sys.rhos = ones(numel(sys.periods), 1);
    end
end
p0 = sys.p0;
if istable(p0)
    p0 = p0{:, 1};
end
output = ucompMex("UCompC", command, y, double(u), sys.model, sys.h, sys.lambda, ...
    sys.outlier, sys.tTest, sys.criterion, sys.periods, sys.rhos, sys.verbose, ...
    sys.stepwise, p0, sys.arma, sys.TVP, sys.seas, sys.trendOptions, ...
    sys.seasonalOptions, sys.irregularOptions);
if output.model == "error"
    sys.model = "error";
    return
end
if numel(output.yFor) > 0
    sys.yFor = tsVector(output.yFor, d, isTs, d.n, "yFor");
    sys.yForV = tsVector(output.yForV, d, isTs, d.n, "yForV");
end
sys.model = output.model;
sys.h = output.h;
if isempty(sys.hidden)
    sys.hidden = struct();
end
sys.hidden.estimOk = output.estimOk;
sys.criteria = output.criteria;
sys.lambda = output.lambda;
sys.periods = output.periods;
sys.rhos = output.rhos;
parNames = output.parNames;
nPar = numel(output.p);
sys.p = namedVector(output.p, parNames(1:nPar), "p");
% Results start at the first observation (leading missing values out)
nNan = 0;
if isTs
    nNan = find(~isnan(y), 1) - 1;
end
if command == "validate" || command == "all"
    sys.table = output.table;
    sys.v = output.v;
    k = size(output.covp, 1);
    sys.covp = array2table(output.covp, RowNames = parNames(1:k), ...
        VariableNames = parNames(1:k));
    nPar = numel(output.coef);
    sys.coef = namedVector(output.coef, parNames(1:nPar), "coef");
end
if command == "components" || command == "all"
    m = output.m;
    n = numel(output.comp) / m;
    names1 = split(output.compNames, "/");
    comp = rMatrix(output.comp, m, n)';
    compV = rMatrix(output.compV, m, n)';
    names1 = names1(1:size(comp, 2));
    sys.comp = tsMatrix(comp, d, isTs, nNan, names1);
    sys.compV = tsMatrix(compV, d, isTs, nNan, names1);
end
if command == "filter" || command == "smooth" || command == "disturb" || command == "all"
    [m, n] = size(output.a);
    if command == "disturb"
        n = numel(y);
        if isTs
            mEta = numel(output.eta) / n;
            sys.eta = tsVector(rMatrix(output.eta, mEta, n)', d, true, nNan, "eta");
            sys.eps = tsVector(rMatrix(output.eps, 1, n)', d, true, nNan, "eps");
        else
            sys.eta = rMatrix(output.eta, m, n)';
            sys.eps = rMatrix(output.eps, 1, n)';
        end
    else
        a = rMatrix(output.a, m, n)';
        P = rMatrix(output.P, m, n)';
        names1 = split(output.stateNames, "/");
        nNames = numel(names1);
        if size(a, 2) >= nNames
            a = a(:, 1:nNames);
            P = P(:, 1:nNames);
        else
            names1 = [];       % no names: "Series #" of a ts in R
        end
        sys.a = tsMatrix(a, d, isTs, nNan, names1);
        sys.P = tsMatrix(P, d, isTs, nNan, names1);
        sys.yFit = tsVector(output.yFit, d, isTs, nNan, "yFit");
        sys.yFitV = tsVector(output.yFitV, d, isTs, nNan, "yFitV");
        sys.v = tsVector(output.v, d, isTs, nNan + numel(y) - numel(output.v), "v");
    end
end
if isnullu
    sys.u = [];
end
end

function out = tsVector(x, d, isTs, first, name)
% ts(x, start = ...) in R: a timetable with one variable (as many columns as
% x) if y is a timetable; x itself otherwise
if isTs && ~isempty(d.dates)
    out = tsOut(x, d, first, name);
else
    out = x;
end
end

function out = tsMatrix(x, d, isTs, first, names)
% A matrix with column names: timetable (y a timetable) or table. Without
% names (NAMES empty), the ts gets "Series 1", "Series 2"... as in R and the
% matrix stays a matrix
if isempty(names)
    if isTs && ~isempty(d.dates)
        names = "Series " + string(1:size(x, 2));
    else
        out = x;
        return
    end
end
names = string(names(:))';
if isTs && ~isempty(d.dates)
    out = array2timetable(x, RowTimes = d.dates(1) + d.step * (first + (0:size(x, 1) - 1)'), ...
        VariableNames = names);
else
    out = array2table(x, VariableNames = names);
end
end
