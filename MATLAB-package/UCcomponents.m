function sys = UCcomponents(sys)
%UCCOMPONENTS Estimates unobserved components of UC models.
%   M = UCcomponents(M) estimates the model and its components.
%   Standard methods applicable to UComp objects are disp (print), summary,
%   plot, fitted, residuals, logLik, AIC, BIC, coef, predict, tsdiag (see
%   UComp).
%
%   Arguments:
%     M   an object of type UComp created with UC or UCforecast
%
%   Value:
%     The same input object with the appropriate properties filled in, in
%     particular:
%       comp   Estimated components (a table, or a timetable if y is a
%              timetable, with one variable per component)
%       compV  Estimated components variance
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UC(y);
%     m1 = UCcomponents(m1);
%
%   See also UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCdisturb,
%   UChp.
VERBOSE = sys.verbose;
sys.verbose = false;
sys = UCcommand("components", sys);
sys.verbose = VERBOSE;
end
