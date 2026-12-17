function m1 = TETSforecast(y, options)
%TETSFORECAST Estimates and forecasts TOBIT TETS general univariate models.
%   M = TETSforecast(Y, Ymin=LOW) identifies, estimates and forecasts a
%   TETS model for the time series Y censored from below at LOW.
%   M = TETSforecast(Y, model="A?A", Ymin=LOW, h=24, ...) sets other
%   options (name=value).
%
%   Details:
%     TETSforecast is a function for modelling and forecasting univariate
%     time series with TOBIT ExponenTial Smoothing (TETS) time series
%     models. It sets up the model with a number of control variables that
%     govern the way the rest of functions in the package will work. It
%     also estimates the model parameters by Maximum Likelihood and
%     forecasts the data.
%
%     The arguments are those of TETS, except the default of h, which is
%     max(2 * s, 6) here.
%
%     If no observation is at a limit, the data are not censored: the model
%     is estimated as an ETS model (ETSestim) and M is an ETS object, as in
%     R.
%
%   Value:
%     An object of class TETS (see TETS) with the estimated parameters (p),
%     the criteria, the forecasts (yFor) and their variances (yForV), and
%     the bootstrap simulations (ySimul) if requested.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = TETSforecast(y);
%     m1 = TETSforecast(y, model="A?A");
%
%   See also TETS, TETSvalidate, TETScomponents.
arguments
    y
    options.u = []
    options.model = "???"
    options.s = []
    options.h = []
    options.criterion = "aicc"
    options.forIntervals = false
    options.bootstrap = false
    options.nSimul = 5000
    options.verbose = false
    options.alphaL = [0, 1]
    options.betaL = []
    options.gammaL = []
    options.phiL = [0.8, 0.98]
    options.p0 = -99999
    options.Ymin = -Inf
    options.Ymax = Inf
end
if isempty(options.h)
    s = options.s;
    if isempty(s)
        s = tsData(y, "TETSforecast").frequency;
    end
    if ~isempty(s)
        options.h = max(2 * s, 6);
    end
end
args = namedargs2cell(options);
m1 = TETSsetup(y, args{:});
if ~isa(m1, "TETS")
    m1 = ETSestim(m1);
else
    m1 = TETSestim(m1);
end
if m1.verbose
    fprintf("%s", strjoin(m1.table, " "));
end
end
