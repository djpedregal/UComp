function drawBar(ax, ACF, s, n, label)
%DRAWBAR The plot of plotBar in R.
%   drawBar(AX, ACF, S, N, LABEL) draws in AX the values ACF as vertical
%   lines from zero at lags 1, 2, ... (tag "bars"), the bands +-2/sqrt(N) in
%   red dashed lines (if N is not NaN; tag "band") and, if S > 1, the
%   values at the lags multiple of S again in red (tag "seasonal"; zero at
%   the other lags, as in R).
ACF = ACF(:);
ncoef = numel(ACF);
lag = (1:ncoef)';
stem(ax, lag, ACF, Marker = "none", Color = "k", Tag = "bars");
hold(ax, "on");
yline(ax, 0, "k");
if ~isnan(n)
    band = 2 / sqrt(n);
    yline(ax, [band, -band], "--r", Tag = "band");
end
if s > 1
    % as R: one segment per lag, zero at the lags that are not multiples of s
    ACFs = zeros(ncoef, 1);
    k = (s:s:ncoef)';
    ACFs(k) = ACF(k);
    stem(ax, lag, ACFs, Marker = "none", Color = "r", Tag = "seasonal");
end
hold(ax, "off");
xlabel(ax, "lag");
ylabel(ax, label);
end
