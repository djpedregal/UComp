function d = tsData(y, fun)
%TSDATA Values, dates and frequency of a time series.
%   D = tsData(Y, FUN) takes the time series Y of the function FUN (used in
%   the error identifiers) and returns a struct with fields
%     values     numeric column vector
%     n          number of observations
%     dates      row times of a timetable ([] for a numeric vector)
%     step       time step between rows (calendarDuration or duration; [])
%     frequency  observations per year, as frequency() of a ts in R: 12
%                for monthly data, 4 for quarterly, 1 for annual (12 / k
%                for a step of k months dividing 12); 1 for a numeric
%                vector, as as.ts() in R; [] when the dates do not say it
%   Y is a numeric vector or a regular timetable with one numeric variable.
if istimetable(y)
    if width(y) ~= 1 || ~isnumeric(y{:, 1}) || ~iscolumn(y{:, 1})
        error("UComp:" + fun, "y must be a timetable with one numeric variable!!");
    end
    d.values = double(y{:, 1});
    d.dates = y.Properties.RowTimes;
    d.n = numel(d.values);
    d.step = [];
    d.frequency = [];
    if d.n < 2
        % no time step: results without dates, as for a numeric vector
        d.dates = [];
        return
    end
    if isdatetime(d.dates)
        [regular, step] = isregular(y, "months");
        if regular
            k = calmonths(step);
            d.step = step;
            if k > 0 && mod(12, k) == 0
                d.frequency = 12 / k;
            end
            return
        end
    end
    [regular, step] = isregular(y, "time");
    if ~regular
        error("UComp:" + fun, "The dates of y must be regular!!");
    end
    d.step = step;
elseif isnumeric(y) && (isvector(y) || isempty(y))
    d.values = double(y(:));
    d.n = numel(d.values);
    d.dates = [];
    d.step = [];
    d.frequency = 1;
else
    error("UComp:" + fun, "y must be a numeric vector or a timetable!!");
end
end
