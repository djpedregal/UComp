function d = diagSeries(y, fun)
%DIAGSERIES The series of a diagnostic tool, as as.ts(y) in R.
%   D = diagSeries(Y, FUN) takes Y (a numeric vector or matrix, a timetable,
%   or a model: an ETS, TETS or UComp object, whose residuals are used, as
%   residuals(y) of a list in R) and returns a struct with:
%     x          the values (a column; a matrix is read column by column)
%     time       their times: dates of a timetable, 1, 2, ... otherwise
%     frequency  frequency() of the ts in R (1 if Y has no dates or its
%                frequency is unknown)
%     isModel    whether Y is a model
%     length     length(y) in R: number of values, or of fields of a model
%                (its properties)
%     missing    sum(is.na(y)) in R: missing values, or fields of a model
%                that are a single NA (scalar NaN properties)
d = struct();
d.isModel = isa(y, "ETS") || isa(y, "UComp");
if d.isModel
    props = string(properties(y));
    d.length = numel(props);
    d.missing = 0;
    for p = props'
        v = y.(p);
        if isnumeric(v) && isscalar(v) && isnan(v)
            d.missing = d.missing + 1;
        end
    end
    y = residuals(y);
end
if istimetable(y) || istable(y)
    info = tsData(y, fun);
    d.x = y{:, :};
    d.x = d.x(:);
    if istimetable(y)
        d.time = y.Properties.RowTimes;
    else
        d.time = (1:numel(d.x))';
    end
    d.frequency = info.frequency;
    if isempty(d.frequency)
        d.frequency = 1;
    end
elseif isnumeric(y) || islogical(y)
    d.x = double(y(:));
    d.time = (1:numel(d.x))';
    d.frequency = 1;
else
    error("UComp:" + fun, "Input y should be a numeric vector, a timetable or a model!!");
end
if ~d.isModel
    d.length = numel(d.x);
    d.missing = sum(isnan(d.x));
end
end
