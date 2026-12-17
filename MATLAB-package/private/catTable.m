function catTable(t)
%CATTABLE cat(table) in R: the lines of a table separated by a space.
%   catTable(T) prints the string array T as cat() does in R, or "NA" if T
%   is NaN (a table not computed, NA in R).
if isstring(t) || ischar(t) || iscellstr(t)
    fprintf("%s", strjoin(string(t), " "));
else
    fprintf("NA");
end
end
