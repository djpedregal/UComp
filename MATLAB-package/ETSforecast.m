function m1 = ETSforecast(y, options)
%ETSFORECAST Estimates and forecasts ETS general univariate models.
%   M = ETSforecast(Y) identifies, estimates and forecasts an ETS model for
%   the time series Y.
%   M = ETSforecast(Y, model="A?A", h=24, ...) sets other options
%   (name=value).
%
%   Details:
%     ETSforecast is a function for modelling and forecasting univariate
%     time series with ExponenTial Smoothing (ETS) time series models. It
%     sets up the model with a number of control variables that govern the
%     way the rest of functions in the package will work. It also estimates
%     the model parameters by Maximum Likelihood and forecasts the data.
%
%     The arguments are those of ETS, except the default of h, which is
%     max(2 * s, 6) here.
%
%   Value:
%     An object of class ETS (see ETS) with the estimated parameters (p),
%     the criteria, the forecasts (yFor) and their variances (yForV), and
%     the bootstrap simulations (ySimul) if requested.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = ETSforecast(y);
%     m1 = ETSforecast(y, model="A?A");
%
%   See also ETS, ETSvalidate, ETScomponents.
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
if isempty(options.h)
    s = options.s;
    if isempty(s)
        s = tsData(y, "ETSforecast").frequency;
    end
    if ~isempty(s)
        options.h = max(2 * s, 6);
    end
end
args = namedargs2cell(options);
m1 = ETSsetup(y, args{:});
m1 = ETSestim(m1);
if m1.verbose
    fprintf("%s", strjoin(m1.table, " "));
end
end
