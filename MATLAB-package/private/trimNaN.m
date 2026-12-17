function d = trimNaN(d)
%TRIMNAN removeNaNs() of R: the missing values at the start and at the end out.
%   D = trimNaN(D) keeps, in the struct D of diagSeries, the values x (and
%   their times) from the first to the last that are not missing.
ind = find(~isnan(d.x));
if isempty(ind)
    error("UComp:removeNaNs", "No data in y!!");
end
d.x = d.x(ind(1):ind(end));
d.time = d.time(ind(1):ind(end));
end
