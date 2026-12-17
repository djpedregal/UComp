function out = tsOut(x, d, first, names)
%TSOUT Result with the dates of the time series.
%   OUT = tsOut(X, D, FIRST, NAMES) gives the rows of the matrix X the dates
%   of the time series described by D (tsData) from its observation FIRST + 1
%   on (FIRST = 0: the same start as the series; FIRST = D.n: the period
%   after its end), as ts(X, start = ...) in R.
%     - Y was a timetable: a timetable with variables NAMES (one name: X is
%       one variable, with as many columns as X).
%     - Y was a numeric vector: X itself if NAMES has one name, or a table
%       with variables NAMES.
if isscalar(names)
    if isempty(d.dates)
        out = x;
    else
        out = timetable(rowTimes(d, first, size(x, 1)), x, VariableNames = names);
    end
elseif isempty(d.dates)
    out = array2table(x, VariableNames = names);
else
    out = array2timetable(x, RowTimes = rowTimes(d, first, size(x, 1)), ...
        VariableNames = names);
end
end

function t = rowTimes(d, first, n)
t = d.dates(1) + d.step * (first + (0:n - 1)');
end
