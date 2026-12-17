function m = etsForecastFields(m, output, d)
%ETSFORECASTFIELDS Store the estimation and forecasts of an ETS or TETS model.
%   M = etsForecastFields(M, OUTPUT, D) copies to M the model, lambda, the
%   parameters, the forecasts and the criteria in the output of the core, as
%   the second half of ETSestim and ETSvalidate in R. D describes the time
%   series (tsData): the forecasts get the dates after the end of y.
m.model = output.model;
m.lambda = output.lambda;
m.p = output.p;
m.truep = output.truep;
lu = inputLength(m.u);
if lu > 0
    m.h = lu - d.n;
end
if m.h > 0
    m.yFor = tsOut(output.yFor, d, d.n, "yFor");
    m.yForV = tsOut(output.yForV, d, d.n, "yForV");
    if m.bootstrap
        m.ySimul = tsOut(output.ySimul, d, d.n, "ySimul");
    end
end
m.criteria = output.criteria;
end

function n = inputLength(u)
% size(u)[1] in R: the length of a vector, the rows of a matrix
if istimetable(u) || istable(u)
    n = height(u);
elseif isvector(u)
    n = numel(u);
else
    n = size(u, 1);
end
end
