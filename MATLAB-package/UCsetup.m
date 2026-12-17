function out = UCsetup(y, options)
%UCSETUP Sets up UC general univariate models.
%   M = UCsetup(Y) creates a UComp object for the time series Y with the
%   default options, without estimating it.
%   M = UCsetup(Y, model="llt/equal/arma(0,0)", h=12, ...) sets other
%   options (name=value).
%
%   See UC for the arguments and the value.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UCsetup(y);
%     m1 = UCsetup(y, outlier=4);
%     m1 = UCsetup(y, model="llt/equal/arma(0,0)");
%     m1 = UCsetup(y, model="?/?/?/?");
%     m1 = UCsetup(y, model="llt/?/equal/?", outlier=4);
%
%   See also UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCdisturb,
%   UCcomponents, UChp.
arguments
    y
    options.u = []
    options.model = "?/none/?/?"
    options.h = 24
    options.lambda = 1
    options.outlier = 9999
    options.tTest = false
    options.criterion = "aic"
    options.periods = NaN
    options.verbose = false
    options.stepwise = false
    options.p0 = -9999.9
    options.arma = false
    options.TVP = []
    options.trendOptions = "none/rw/llt/dt"
    options.seasonalOptions = "none/equal/different"
    options.irregularOptions = "none/arma(0,0)"
end
d = tsData(y, "UCsetup");
isTs = istimetable(y);
if ~isTs
    y = d.values;
end
% Converting u vector to matrix
u = options.u;
if istimetable(u) || istable(u)
    u = u{:, :};
end
u = double(u);
if ~isempty(u) && isvector(u)
    u = reshape(u, 1, []);
end
if ~isempty(u) && size(u, 1) > size(u, 2)
    u = u';
end
TVP = options.TVP;
if isempty(TVP) && ~isempty(u)
    TVP = zeros(size(u, 1), 1);
end
if isempty(TVP) && isempty(u)
    TVP = -9999.9;
end
if isempty(u)
    u = zeros(1, 2);
end
lambda = options.lambda;
if isempty(lambda)
    lambda = 9999.9;
end
% frequency(y): that of the dates of a timetable (1 if they do not say
% it), 1 for a numeric vector
freq = d.frequency;
if isempty(freq)
    freq = 1;
end
seas = freq;
% Checking periods
periods = options.periods;
if isTs && any(isnan(periods)) && isempty(d.frequency)
    error("UComp:UCsetup", ...
        "The frequency of y cannot be deduced from its dates: supply periods!!");
end
if isTs && any(isnan(periods)) && freq > 1
    seas = freq;
    periods = seas ./ (1:floor(seas / 2));
elseif isTs && any(isnan(periods))
    periods = 1;
    seas = 1;
elseif ~isTs && any(isnan(periods))
    error("UComp:UCsetup", "Input ""periods"" should be supplied!!");
end
periods = periods(:);
rhos = ones(numel(periods), 1);
% Estimation starts at the first run of 2 * length(periods) + 3 consecutive observations
nRun = 2 * numel(periods) + 3;
if longestRun(~isnan(d.values)) < nRun
    error("UComp:UCsetup", "Error: Not enough consecutive data to estimate model: " + ...
        "at least %d observations in a row without missing values are needed!!", nRun);
end
out = UComp();
out.y = y;
out.u = u;
out.model = string(options.model);
out.h = options.h;
out.lambda = lambda;
out.arma = logical(options.arma);
out.outlier = -abs(options.outlier);
out.tTest = logical(options.tTest);
out.criterion = string(options.criterion);
out.periods = periods;
out.rhos = rhos;
out.verbose = logical(options.verbose);
out.stepwise = logical(options.stepwise);
out.p0 = options.p0;
out.TVP = TVP;
out.trendOptions = string(options.trendOptions);
out.seasonalOptions = string(options.seasonalOptions);
out.irregularOptions = string(options.irregularOptions);
out.seas = seas;
end

function n = longestRun(ok)
% max(c(0, rle(ok)$lengths[rle(ok)$values])) in R
n = 0;
run = 0;
for i = 1:numel(ok)
    if ok(i)
        run = run + 1;
        n = max(n, run);
    else
        run = 0;
    end
end
end
