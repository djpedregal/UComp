function [stat, p] = boxTest(x, lag, fitdf, fun)
%BOXTEST Box.test(x, lag, type = "Ljung-Box", fitdf) in R.
%   [STAT, P] = boxTest(X, LAG, FITDF, FUN) is the Ljung-Box statistic of
%   the vector X (missing values allowed: acf with na.pass) for lags 1 to
%   LAG and its p value, 1 - pchisq(STAT, LAG - FITDF) as in R. With
%   LAG - FITDF < 0, P is NaN with the warning of R ("NaNs produced",
%   identifier UComp:FUN).
if nargin < 3
    fitdf = 0;
end
if nargin < 4
    fun = "tsdiag";
end
r = acfNaPass(x, lag);
n = sum(~isnan(x));
obs = NaN(lag, 1);
k = min(lag, numel(r) - 1);
obs(1:k) = r(2:k + 1);
stat = n * (n + 2) * sum(obs .^ 2 ./ (n - (1:lag))');
df = lag - fitdf;
if df < 0 || isnan(stat)
    if df < 0
        warning("UComp:" + fun, "NaNs produced");
    end
    p = NaN;
elseif df == 0
    p = 0;              % chi-square with 0 degrees of freedom: all at 0
else
    p = 1 - gammainc(stat / 2, df / 2);
end
end
