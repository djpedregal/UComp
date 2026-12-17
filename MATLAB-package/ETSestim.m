function m = ETSestim(m)
%ETSESTIM Estimates and forecasts ETS models.
%   M = ETSestim(M) estimates and forecasts a time series using an ETS
%   model.
%
%   Arguments:
%     M   an object of type ETS created with ETSsetup or ETSforecast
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
%     m1 = ETSsetup(y);
%     m1 = ETSestim(m1);
%
%   See also ETS, ETSforecast, ETSvalidate, ETScomponents.
[output, d] = etsCall(m, "estimate", "ETSestim");
m = etsForecastFields(m, output, d);
end
