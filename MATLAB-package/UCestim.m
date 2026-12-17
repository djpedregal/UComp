function sys = UCestim(sys)
%UCESTIM Estimates and forecasts UC models.
%   M = UCestim(M) estimates and forecasts a time series using a UC model.
%
%   Details:
%     The optimization method is a BFGS quasi-Newton algorithm with a
%     backtracking line search using Armijo conditions. Parameter names in
%     output table are the following:
%       Damping:   Damping factor for DT trend.
%       Level:     Variance of level disturbance.
%       Slope:     Variance of slope disturbance.
%       Rho(#):    Damping factor of cycle #.
%       Period(#): Estimated period of cycle #.
%       Var(#):    Variance of cycle #.
%       Seas(#):   Seasonal harmonic with period #.
%       Irregular: Variance of irregular component.
%       AR(#):     AR parameter of lag #.
%       MA(#):     MA parameter of lag #.
%       AO#:       Additive outlier in observation #.
%       LS#:       Level shift outlier in observation #.
%       SC#:       Slope change outlier in observation #.
%       Beta(#):   Beta parameter of input #.
%       Cnst:      Constant.
%
%     Standard methods applicable to UComp objects are disp (print),
%     summary, plot, fitted, residuals, logLik, AIC, BIC, coef, predict,
%     tsdiag (see UComp).
%
%   Arguments:
%     M   an object of type UComp created with UC or UCsetup
%
%   Value:
%     The same input object with the appropriate properties filled in, in
%     particular:
%       p         Estimated transformed parameters
%       yFor      Forecast values of output
%       yForV     Forecasted values variance
%       criteria  Value of criteria for estimated model
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UCsetup(y);
%     m1 = UCestim(m1);
%
%   See also UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCdisturb,
%   UCcomponents, UChp.
sys = UCcommand("forecast", sys);
end
