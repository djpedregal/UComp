function sys = UCfilter(sys)
%UCFILTER Runs the Kalman Filter for UC models.
%   M = UCfilter(M) estimates the model and runs the Kalman Filter.
%   Standard methods applicable to UComp objects are disp (print), summary,
%   plot, fitted, residuals, logLik, AIC, BIC, coef, predict, tsdiag (see
%   UComp).
%
%   Arguments:
%     M   an object of type UComp created with UC
%
%   Value:
%     The same input object with the appropriate properties filled in, in
%     particular:
%       yFit   Fitted values of output
%       yFitV  Variance of fitted values of output
%       a      State estimates
%       P      Variance of state estimates (diagonal of covariance
%              matrices)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UC(y);
%     m1 = UCfilter(m1);
%
%   See also UC, UCforecast, UCvalidate, UCsmooth, UCdisturb, UCcomponents,
%   UChp.
VERBOSE = sys.verbose;
sys.verbose = false;
sys = UCcommand("filter", sys);
sys.verbose = VERBOSE;
end
