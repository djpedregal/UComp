function m = ETSvalidate(m)
%ETSVALIDATE Shows a table of estimation and diagnostics results for ETS models.
%   M = ETSvalidate(M) estimates the model (if it was not), and computes its
%   components and the table of estimation and validation results.
%
%   Arguments:
%     M   an object of type ETS created with ETSsetup or ETSforecast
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
%     m1 = ETSforecast(y);
%     m1 = ETSvalidate(m1);
%
%   See also ETS, ETSforecast, ETScomponents.
[output, d] = etsCall(m, "validate", "ETSvalidate");
m.comp = tsOut(output.comp, d, 0, split(output.compNames, "/"));
m.table = output.table;
m = etsForecastFields(m, output, d);
end
