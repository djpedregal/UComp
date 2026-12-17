function m = TETScomponents(m)
%TETSCOMPONENTS Estimates components of TOBIT TETS models.
%   M = TETScomponents(M) estimates the model (if it was not) and its
%   components. An ETS object (TETSsetup returns one when the data are not
%   censored) is estimated as an ETS model, as in R.
%
%   Arguments:
%     M   an object of type TETS created with TETSsetup or TETSforecast
%
%   Value:
%     The same input object with the appropriate properties filled in, in
%     particular:
%       comp  Estimated components (a table, or a timetable if y is a
%             timetable, with one variable per component: Error, Fit,
%             Level, Slope, Seasonal, and the effects of the inputs)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("gdp");
%     y.gdp = log(y.gdp);
%     m1 = TETS(y);
%     m1 = TETScomponents(m1);
%
%   See also TETS, TETSforecast, TETSvalidate.
[output, d] = etsCall(m, "components", "TETScomponents", tetsCore(m, "TETScomponents"));
m.comp = tsOut(output.comp, d, 0, split(output.compNames, "/"));
end
