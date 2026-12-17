function sys = UCdisturb(sys)
%UCDISTURB Runs the Disturbance Smoother for UC models.
%   M = UCdisturb(M) estimates the model and runs the Disturbance Smoother.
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
%       eta  State perturbations estimates
%       eps  Observed perturbations estimates
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UC(y);
%     m1 = UCdisturb(m1);
%
%   See also UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCcomponents,
%   UChp.
VERBOSE = sys.verbose;
sys.verbose = false;
sys = UCcommand("disturb", sys);
sys.verbose = VERBOSE;
end
