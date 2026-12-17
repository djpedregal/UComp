function q = quantile7(x, p)
%QUANTILE7 quantile(x, p, na.rm = TRUE) of type 7 (the default) in R.
%   Q = quantile7(X, P), without the Statistics Toolbox.
x = sort(x(~isnan(x)));
n = numel(x);
q = NaN(size(p));
if n == 0
    return
end
for k = 1:numel(p)
    h = (n - 1) * p(k) + 1;
    lo = floor(h);
    hi = min(lo + 1, n);
    q(k) = (1 - (h - lo)) * x(lo) + (h - lo) * x(hi);
end
end
