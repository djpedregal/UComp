function tl = tsdiagPlot(v, gofLag)
%TSDIAGPLOT Diagnostic plots of residuals, as tsdiag of an Arima model in R.
%   TL = tsdiagPlot(V, GOFLAG) plots, in a tiled layout TL of three tiles:
%     - "Standardized Residuals": V (sigma2 = 1) as vertical lines
%     - "ACF of Residuals": acf(V, na.action = na.pass) with the limits
%       +-qnorm(0.975) / sqrt(n)
%     - "p values for Ljung-Box statistic": Box.test(V, i, "Ljung-Box") for
%       i = 1, ..., GOFLAG, with a line at 0.05
%   V is a timetable (the lags are in years, as for a ts in R) or a vector.
if istimetable(v)
    x = v{:, 1};
    t = v.Properties.RowTimes;
    d = tsData(v, "tsdiag");
    freq = d.frequency;
    if isempty(freq)
        freq = 1;
    end
else
    x = v(:);
    t = (1:numel(x))';
    freq = 1;
end
x = x(:, 1);
tl = tiledlayout(3, 1);
ax = nexttile(tl);
stem(ax, t, x, Marker = "none", Color = "k");
yline(ax, 0);
title(ax, "Standardized Residuals");
[r, lags, nUsed] = acfNaPass(x, []);
ax = nexttile(tl);
stem(ax, lags / freq, r, Marker = "none", Color = "k");
clim = 1.959963984540054 / sqrt(nUsed);
yline(ax, 0);
yline(ax, [clim, -clim], "--b");
xlabel(ax, "Lag");
ylabel(ax, "ACF");
title(ax, "ACF of Residuals");
pval = zeros(gofLag, 1);
for i = 1:gofLag
    [~, pval(i)] = boxTest(x, i);
end
ax = nexttile(tl);
plot(ax, 1:gofLag, pval, "o", Color = "k");
ylim(ax, [0, 1]);
yline(ax, 0.05, "--b");
xlabel(ax, "lag");
ylabel(ax, "p value");
title(ax, "p values for Ljung-Box statistic");
end
