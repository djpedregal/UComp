function lines = rPrint(cols, colNames, rowNames)
%RPRINT Lines of print() of a matrix or data.frame in R.
%   LINES = rPrint(COLS, COLNAMES, ROWNAMES) are the lines that R prints for
%   a matrix or data.frame with the columns COLS (a cell array: numeric
%   columns are formatted together with rFormat, string columns are printed
%   as they are), the column names COLNAMES and the row names ROWNAMES: a
%   header with the column names right-justified, then one line per row,
%   with its name left-justified and each value right-justified to the
%   width of its column, separated by a space.
nc = numel(cols);
nr = numel(rowNames);
cells = strings(nr, nc);
for j = 1:nc
    c = cols{j};
    if isnumeric(c) || islogical(c)
        cells(:, j) = rFormat(c(:));
    else
        cells(:, j) = string(c(:));
    end
end
rowNames = string(rowNames(:));
wr = max([0; strlength(rowNames)]);
header = pad("", wr);
body = pad(rowNames, wr, "right");
for j = 1:nc
    w = max([strlength(colNames(j)); strlength(cells(:, j))]);
    header = header + " " + pad(colNames(j), w, "left");
    body = body + " " + pad(cells(:, j), w, "left");
end
lines = [header; body];
end
