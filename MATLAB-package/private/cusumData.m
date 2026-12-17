function c = cusumData(d)
%CUSUMDATA The lines of cusum in R.
%   C = cusumData(D) computes, for the series D of diagSeries (missing
%   values at both ends out), the CUSUM (cumulative sum of the standardized
%   observations) and the CUSUMsq (cumulative sum of the squared deviations
%   over their total), both missing where the series is missing, and their
%   bands as in R: +-(0.948 sqrt(n) + 2 0.948 t / sqrt(n)) and
%   t / n +- 0.32894.
d = trimNaN(d);
x = d.x;
n = numel(x);
mz = mean(x, "omitnan");
stdz = std(x, "omitnan");
ok = ~isnan(x);
zmi = x(ok) - mz;
c.cusum = NaN(n, 1);
c.cusumsq = NaN(n, 1);
c.cusum(ok) = cumsum(zmi / stdz);
c.cusumsq(ok) = cumsum(zmi .^ 2 / sum(zmi .^ 2));
t = (1:n)';
c.cusumBand = 0.948 * sqrt(n) + 2 * 0.948 * t / sqrt(n);
c.cusumsqBand = [-.32894 + t / n, .32894 + t / n];
c.t = t;
end
