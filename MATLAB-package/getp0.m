function p0 = getp0(y, options)
%GETP0 Get initial conditions for parameters of a UComp object.
%   P0 = getp0(Y, model="llt/equal/arma(0,0)") provides initial parameters
%   of a given model for the time series Y.
%   P0 = getp0(Y, model=MODEL, periods=PERIODS) gives the periods (see UC).
%
%   Details:
%     Provides initial parameters of a given model for the time series. They
%     may be changed arbitrarily by the user to include as an input p0 to UC
%     or UCforecast functions. There is no guarantee that the model will
%     converge and selecting initial conditions should be used with care.
%
%     As in R, it stops with "'names' attribute [k] must be the same length
%     as the vector [1]" for any model with more than one parameter: the R
%     function returns the p0 of the object, the input p0 (-9999.9, one
%     value), which UCcommand does not update, named after the k estimated
%     parameters.
%
%   Arguments:
%     Y        a time series to forecast
%     model    any valid UComp model without any ?. Default
%              "llt/equal/arma(0,0)".
%     periods  vector of fundamental period and harmonics required.
%              Default NaN (from the dates of Y).
%
%   Value:
%     A set of parameters p0 of an object of class UComp (a table, with
%     their names as row names) to use as input to UC, UCforecast.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     try
%         p0 = getp0(y, model="llt/equal/arma(0,0)");
%     catch err
%         disp(err.message)
%     end
%
%   See also UC, UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents,
%   UChp.
arguments
    y
    options.model = "llt/equal/arma(0,0)"
    options.periods = NaN
end
model = string(options.model);
if model == "error"
    error("UComp:getp0", "ERROR: Model is not valid!!");
end
if contains(model, "?")
    error("UComp:getp0", "UComp ERROR: Model should not contain any '?'!!!");
end
sys = UCsetup(y, model=model, periods=options.periods, verbose=false);
sys = UCestim(sys);
p0 = sys.p0(:);
p1 = coef(sys);
% names(p0) = names(p1) in R
if height(p1) > numel(p0)
    error("UComp:getp0", "'names' attribute [%d] must be the same length as the vector [%d]", ...
        height(p1), numel(p0));
end
names = string(p1.Properties.RowNames);
names(end + 1:numel(p0)) = "NA";
p0 = namedVector(p0, names, "p0");
end
