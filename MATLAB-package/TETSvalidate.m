function m = TETSvalidate(m)
%TETSVALIDATE Shows a table of estimation and diagnostics results for TOBIT TETS models.
%   M = TETSvalidate(M) estimates the model (if it was not), and computes
%   its components and the table of estimation and validation results.
%   An ETS object (TETSsetup returns one when the data are not censored) is
%   estimated as an ETS model, as in R.
%
%   Arguments:
%     M   an object of type TETS created with TETSsetup or TETSforecast
%
%   Value:
%     The same input object with the appropriate properties filled in, in
%     particular:
%       table  Estimation and validation table (string array, one line per
%              element; disp(M) prints it)
%       comp   Estimated components
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("gdp");
%     y.gdp = log(y.gdp);
%     m1 = TETSforecast(y);
%     m1 = TETSvalidate(m1);
%
%   See also TETS, TETSforecast, TETScomponents.
[output, d] = etsCall(m, "validate", "TETSvalidate", tetsCore(m, "TETSvalidate"));
m.comp = tsOut(output.comp, d, 0, split(output.compNames, "/"));
m.table = output.table;
m = etsForecastFields(m, output, d);
end
