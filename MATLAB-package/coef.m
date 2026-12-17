function out = coef(object)
%COEF Extracts model coefficients of a UComp object.
%   P = coef(M) returns the estimated parameters of the UComp object M (its
%   property p: a table with their names as row names), validating the
%   model first if it was not (UCvalidate without printing).
%
%   It is coef of UComp objects in R. In MATLAB it is a function, not a
%   method of the class UComp, because a method cannot have the name of a
%   property, and the class keeps the property coef (the field coef of R).
%
%   Arguments:
%     M   an object of class UComp created with UC, UCforecast...
%
%   Value:
%     Estimated coefficients of a UC model
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UCforecast(y, model="llt/equal/arma(0,0)");
%     coef(m1)
%
%   See also UC, UComp, UCforecast, UCvalidate.
arguments
    object (1, 1) UComp
end
if object.model == "error"
    error("UComp:coef", "ERROR: Model is not valid!!");
end
if numel(object.table) < 2
    VERBOSE = object.verbose;
    object.verbose = false;
    object = UCvalidate(object, printScreen=false);
    object.verbose = VERBOSE;
end
out = object.p;
end
