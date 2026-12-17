function m = ETScomponents(m)
%ETSCOMPONENTS Estimates components of ETS models.
%   M = ETScomponents(M) estimates the model (if it was not) and its
%   components.
%
%   Arguments:
%     M   an object of type ETS created with ETSsetup or ETSforecast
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
%     m1 = ETS(y);
%     m1 = ETScomponents(m1);
%
%   See also ETS, ETSforecast, ETSvalidate.
[output, d] = etsCall(m, "components", "ETScomponents");
m.comp = tsOut(output.comp, d, 0, split(output.compNames, "/"));
end
