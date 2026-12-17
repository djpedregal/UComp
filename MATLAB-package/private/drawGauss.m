function drawGauss(ax1, ax2, x)
%DRAWGAUSS The two plots of gaussTest in R.
%   drawGauss(AX1, AX2, X) draws in AX1 the histogram of X (floor(sqrt(n))
%   bins as geom_histogram, the first one centred at the minimum), its
%   kernel density (density() of R over the range of X: Gaussian kernel,
%   bandwidth bw.nrd0, 512 points) and the Gaussian density with the mean
%   and standard deviation of X (101 points over the range of X); and
%   in AX2 the normal QQ plot (qnorm(ppoints(n)) against the sorted data)
%   with the line through the quartiles (stat_qq_line). The objects carry
%   the tags "histogram", "density", "normal", "qq" and "qqline".
x = x(~isnan(x));
n = numel(x);
% Histogram (ggplot2: width = range / (bins - 1), boundary = width / 2)
bins = floor(sqrt(n));
lo = min(x);
hi = max(x);
if bins > 1
    width = (hi - lo) / (bins - 1);
else
    width = hi - lo;
end
edges = lo - width / 2 + width * (0:bins);
histogram(ax1, x, edges, Normalization = "pdf", FaceColor = [0, 0.6, 0.97], ...
    EdgeColor = "k", Tag = "histogram");
hold(ax1, "on");
% Kernel density
[dx, dy] = densityR(x, lo, hi, 512);
fill(ax1, [dx; flip(dx)], [dy; zeros(size(dy))], [0.97, 0.34, 0], FaceAlpha = 0.6, ...
    EdgeColor = "none", Tag = "densityArea");
plot(ax1, dx, dy, "k", LineWidth = 1, Tag = "density");
% Gaussian density
nx = linspace(lo, hi, 101)';
mu = mean(x);
sd = std(x);
plot(ax1, nx, exp(-0.5 * ((nx - mu) / sd) .^ 2) / (sd * sqrt(2 * pi)), "k", Tag = "normal");
hold(ax1, "off");
xlabel(ax1, "x");
ylabel(ax1, "density");
% QQ plot
if n <= 10
    a = 3 / 8;
else
    a = 1 / 2;
end
theo = -sqrt(2) * erfcinv(2 * ((1:n)' - a) / (n + 1 - 2 * a));
smp = sort(x);
plot(ax2, theo, smp, ".k", MarkerSize = 10, Tag = "qq");
hold(ax2, "on");
qx = -sqrt(2) * erfcinv(2 * [0.25; 0.75]);
qy = quantile7(smp, [0.25; 0.75]);
slope = diff(qy) / diff(qx);
intercept = qy(1) - slope * qx(1);
lx = [min(theo); max(theo)];
plot(ax2, lx, slope * lx + intercept, Color = [0.55, 0, 0], LineWidth = 1, Tag = "qqline");
hold(ax2, "off");
xlabel(ax2, "theoretical");
ylabel(ax2, "sample");
end

function [x, y] = densityR(data, from, to, nUser)
% density(data, from = from, to = to, n = nUser) of R (bw.nrd0, Gaussian
% kernel): linear binning on 2n points and convolution by FFT
nx = numel(data);
hi = std(data);
q = quantile7(data, [0.25, 0.75]);
lo = min(hi, (q(2) - q(1)) / 1.34);
if lo == 0
    lo = hi;
    if lo == 0
        lo = abs(data(1));
        if lo == 0
            lo = 1;
        end
    end
end
bw = 0.9 * lo * nx ^ (-0.2);
n = max(nUser, 512);
if n > 512
    n = 2 ^ ceil(log2(n));
end
lo = from - 4 * bw;
up = to + 4 * bw;
% BinDist
y = zeros(2 * n, 1);
xdelta = (up - lo) / (n - 1);
w = 1 / nx;
for i = 1:nx
    xpos = (data(i) - lo) / xdelta;
    ix = floor(xpos);
    fx = xpos - ix;
    if ix >= 0 && ix <= n - 2
        y(ix + 1) = y(ix + 1) + w * (1 - fx);
        y(ix + 2) = y(ix + 2) + w * fx;
    elseif ix == -1
        y(1) = y(1) + w * fx;
    elseif ix == n - 1
        y(ix + 1) = y(ix + 1) + w * (1 - fx);
    end
end
% (old.coords = FALSE, the default since R 4.4.0)
kords = linspace(0, (2 * n - 1) / (n - 1) * (up - lo), 2 * n)';
kords(n + 2:2 * n) = -kords(n:-1:2);
kords = exp(-0.5 * (kords / bw) .^ 2) / (bw * sqrt(2 * pi));
kords = ifft(fft(y) .* conj(fft(kords)));
kords = max(0, real(kords(1:n)));
xords = linspace(lo, up, n)';
x = linspace(from, to, nUser)';
y = interp1(xords, kords, x);
end
