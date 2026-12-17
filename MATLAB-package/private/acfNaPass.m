function [r, lags, sampleT] = acfNaPass(x, lagMax)
%ACFNAPASS acf(x, lag.max, plot = FALSE, na.action = na.pass)$acf in R.
%   [R, LAGS, N] = acfNaPass(X, LAGMAX) is the autocorrelation function of
%   the vector X for lags 0 to LAGMAX ([]: floor(10 * log10(N)), at most
%   N - 1), as the C code of stats: X is demeaned without its missing
%   values, and the sum of the complete pairs of each lag is divided by
%   their number plus the lag. N is the number of values of X, missing
%   values included.
x = x(:);
sampleT = numel(x);
if isempty(lagMax)
    lagMax = floor(10 * log10(sampleT));
end
lagMax = min(lagMax, sampleT - 1);
x = x - mean(x, "omitnan");
c = NaN(lagMax + 1, 1);
for lag = 0:lagMax
    pairs = x(1 + lag:end) .* x(1:end - lag);
    ok = ~isnan(pairs);
    nu = sum(ok);
    if nu > 0
        c(lag + 1) = sum(pairs(ok)) / (nu + lag);
    end
end
r = c / c(1);
r = max(min(r, 1), -1);
lags = (0:lagMax)';
end
