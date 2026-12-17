function m = TETSestim(m)
%TETSESTIM Estimates and forecasts TOBIT TETS models.
%   M = TETSestim(M) estimates and forecasts a time series using a TOBIT
%   TETS model.
%
%   Arguments:
%     M   an object of type TETS created with TETSsetup or TETSforecast
%
%   Value:
%     The same input object with the appropriate properties filled in, in
%     particular:
%       p       Estimated parameters
%       yFor    Forecasted values of output
%       yForV   Variance of forecasted values of output
%       ySimul  Bootstrap simulations for forecasting distribution
%               evaluation
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("gdp");
%     y.gdp = log(y.gdp);
%     m1 = TETSsetup(y);
%     m1 = TETSestim(m1);
%
%   See also TETS, TETSforecast, TETSvalidate, TETScomponents.
[output, d] = etsCall(m, "estimate", "TETSestim", "TETSc");
m = etsForecastFields(m, output, d);
end
