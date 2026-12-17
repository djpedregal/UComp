function out = namedVector(x, names, varName)
%NAMEDVECTOR A named numeric vector of R as a table.
%   OUT = namedVector(X, NAMES, VARNAME) is a table with one variable
%   VARNAME holding the values X (a column) and the names NAMES as row
%   names, as names(x) = names in R (p, coef of a UComp object).
out = table(double(x(:)), VariableNames = cellstr(varName), RowNames = cellstr(string(names(:))));
end
