function out = tetsCensored(y, Ymin, Ymax, fun)
%TETSCENSORED Whether a TETS model has censored data (the test of TETSsetup).
%   OUT = tetsCensored(Y, YMIN, YMAX, FUN) is false when
%       min(Ymax - y, na.rm = TRUE) != 0 && min(y - Ymin, na.rm = TRUE) != 0
%   in R (TETSsetup then returns an ETS object) and true otherwise. Y is the
%   numeric column of the series; YMIN and YMAX are scalars or vectors. As in
%   R, the vectors are recycled to the longest one (with R's warning when
%   its length is not a multiple of the other, identifier "UComp:<FUN>"),
%   missing values are removed and the minimum of nothing is Inf.
out = ~(rMin(rMinus(Ymax, y, fun)) ~= 0 && rMin(rMinus(y, Ymin, fun)) ~= 0);
end

function z = rMinus(a, b, fun)
% a - b with R's recycling of vectors
a = double(a(:));
b = double(b(:));
na = numel(a);
nb = numel(b);
if na == 0 || nb == 0
    z = zeros(0, 1);
    return
end
n = max(na, nb);
if mod(n, na) ~= 0 || mod(n, nb) ~= 0
    warning("UComp:" + fun, ...
        "longer object length is not a multiple of shorter object length");
end
z = a(mod(0:n - 1, na) + 1) - b(mod(0:n - 1, nb) + 1);
end

function m = rMin(x)
% min(x, na.rm = TRUE) in R
x = x(~isnan(x));
if isempty(x)
    m = Inf;
else
    m = min(x);
end
end
