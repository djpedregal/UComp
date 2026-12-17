function m = UCforecast(y, options)
%UCFORECAST Estimates and forecasts UC general univariate models.
%   M = UCforecast(Y) identifies, estimates and forecasts an Unobserved
%   Components (UC) model for the time series Y.
%   M = UCforecast(Y, model="llt/equal/arma(0,0)", h=12, ...) sets other
%   options (name=value).
%
%   Details:
%     UCforecast is a function for modelling and forecasting univariate
%     time series according to Unobserved Components models (UC). It sets
%     up the model with a number of control variables that govern the way
%     the rest of functions in the package work. It also estimates the
%     model parameters by Maximum Likelihood and forecasts the data.
%     Standard methods applicable to UComp objects are disp (print),
%     summary, plot, fitted, residuals, logLik, AIC, BIC, coef, predict,
%     tsdiag (see UComp).
%
%     The arguments are those of UC.
%
%   Value:
%     An object of class UComp (see UC) with the estimated parameters (p),
%     the forecasts (yFor) and their variances (yForV) and the criteria.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UCforecast(y);
%     m1 = UCforecast(y, model="llt/equal/arma(0,0)");
%
%   See also UC, UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents,
%   UChp.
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
args = namedargs2cell(options);
m = UCsetup(y, args{:});
m = UCestim(m);
if isempty(options.u)
    m.u = [];
end
end
