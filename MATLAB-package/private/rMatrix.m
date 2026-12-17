function out = rMatrix(x, nr, nc)
%RMATRIX matrix(x, nr, nc) in R.
%   OUT = rMatrix(X, NR, NC) fills an NR x NC matrix with the values of X in
%   column-major order, recycling them when there are fewer, with the
%   warnings of R when their number does not fit the matrix (identifier
%   UComp:UCcommand, the R function that calls matrix()).
x = x(:);
len = numel(x);
nrc = nr * nc;
if len > 1 && mod(nrc, len) ~= 0
    if (len > nr && mod(len, nr) ~= 0) || (len < nr && mod(nr, len) ~= 0)
        warning("UComp:UCcommand", ...
            "data length [%d] is not a sub-multiple or multiple of the number of rows [%d]", len, nr);
    elseif (len > nc && mod(len, nc) ~= 0) || (len < nc && mod(nc, len) ~= 0)
        warning("UComp:UCcommand", ...
            "data length [%d] is not a sub-multiple or multiple of the number of columns [%d]", len, nc);
    end
elseif len > 1 && nrc == 0
    warning("UComp:UCcommand", "non-empty data for zero-extent matrix");
elseif len > nrc
    warning("UComp:UCcommand", "data length differs from size of matrix: [%d != %d x %d]", len, nr, nc);
end
if len == 0
    out = NaN(nr, nc);
else
    out = reshape(x(mod(0:nrc - 1, len) + 1), nr, nc);
end
end
