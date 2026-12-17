function out = sumStatsTable(d, decimals)
%SUMSTATSTABLE The calculations of sumStats in R.
%   OUT = sumStatsTable(D, DECIMALS) is the table of summary statistics of
%   the series D of diagSeries (missing values at both ends out), rounded
%   to DECIMALS decimals, with the row names of R and a variable "Serie 1".
%   The number of data and of missing values are those of the input
%   (length(y) and sum(is.na(y)) in R: see diagSeries).
dl = d.length;
dm = d.missing;
d = trimNaN(d);
x = d.x;
q = quantile7(x, [0.25, 0.75]);
maxx = max(x, [], "omitnan");
minx = min(x, [], "omitnan");
meanx = mean(x, "omitnan");
sdx = std(x, "omitnan");
ind = ~isnan(x);
n = sum(ind);
m1 = x(ind) - meanx;
m2 = sum(m1 .^ 2);
skewness = (sum(m1 .^ 3) / n) / ((m2 / n) ^ (3 / 2));
kurtosis = (sum(m1 .^ 4) / n) / ((m2 / n) ^ 2) - 3;
aux = [dl; dm; minx; q(1); meanx; 2 * pt(-abs(meanx / (sdx / sqrt(n))), n - 1); ...
    median(x, "omitnan"); q(2); maxx; q(2) - q(1); maxx - minx; sdx; sdx * sdx; ...
    skewness; kurtosis];
names = ["Data points: ", "Missing: ", "Minimum: ", "1st quartile: ", "Mean: ", ...
    "P(Mean = 0): ", "Median: ", "3rd quartile:", "Maximum: ", "Interquartile range: ", ...
    "Range: ", "Satandard deviation: ", "Variance: ", "Skewness: ", "Kurtosis: "];
out = table(round(aux, decimals), VariableNames = "Serie 1", RowNames = names);
end

function p = pt(t, df)
% pt(t, df) in R (lower tail), without the Statistics Toolbox
p = 0.5 * betainc(df / (df + t ^ 2), df / 2, 0.5);
if t > 0
    p = 1 - p;
end
end
