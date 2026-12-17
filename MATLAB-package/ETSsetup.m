function m = ETSsetup(y, options)
%ETSSETUP Sets up ETS general univariate models.
%   M = ETSsetup(Y) creates an ETS object for the time series Y with the
%   default options, without estimating it.
%   M = ETSsetup(Y, model="MAM", h=24, ...) sets other options (name=value).
%
%   See ETS for the arguments and the value, and ETSforecast for details.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = ETSsetup(y);
%     m1 = ETSsetup(y, model="???");
%     m1 = ETSsetup(y, model="?AA");
%
%   See also ETS, ETSforecast, ETSvalidate, ETScomponents.
arguments
    y
    options.u = []
    options.model = "???"
    options.s = []
    options.h = []
    options.criterion = "aicc"
    options.lambda = 1
    options.armaIdent = false
    options.identAll = false
    options.forIntervals = false
    options.bootstrap = false
    options.nSimul = 5000
    options.verbose = false
    options.alphaL = [1e-8, 1 - 1e-8]
    options.betaL = []
    options.gammaL = []
    options.phiL = [0.8, 0.98]
    options.p0 = -99999
end
d = tsData(y, "ETSsetup");
if isnumeric(y)
    y = d.values;
end
s = options.s;
if isempty(s)
    if isempty(d.frequency)
        error("UComp:ETSsetup", ...
            "The frequency of y cannot be deduced from its dates: supply s!!");
    end
    s = d.frequency;
end
h = options.h;
if isempty(h)
    h = 2 * s;
end
alphaL = options.alphaL;
betaL = options.betaL;
if isempty(betaL)
    betaL = alphaL;
end
gammaL = options.gammaL;
if isempty(gammaL)
    gammaL = alphaL;
end
phiL = options.phiL;
if alphaL(1) >= alphaL(2)
    error("UComp:ETSsetup", "Wrong alpha limits!!");
end
if betaL(1) >= betaL(2)
    error("UComp:ETSsetup", "Wrong beta limits!!");
end
if gammaL(1) >= gammaL(2)
    error("UComp:ETSsetup", "Wrong gamma limits!!");
end
if phiL(1) >= phiL(2)
    error("UComp:ETSsetup", "Wrong phi limits!!");
end
if s > 24
    error("UComp:ETSsetup", "Data with period greater than 24 are not allowed!!");
end
lambda = options.lambda;
if isempty(lambda)
    lambda = 9999.9;
end
m = ETS();
m.y = y;
m.u = options.u;
m.model = string(options.model);
m.s = s;
m.h = h;
m.p0 = options.p0;
m.criterion = string(options.criterion);
m.lambda = lambda;
m.armaIdent = logical(options.armaIdent);
m.identAll = logical(options.identAll);
m.forIntervals = logical(options.forIntervals);
m.bootstrap = logical(options.bootstrap);
m.nSimul = options.nSimul;
m.verbose = logical(options.verbose);
m.alphaL = alphaL;
m.betaL = betaL;
m.gammaL = gammaL;
m.phiL = phiL;
end
