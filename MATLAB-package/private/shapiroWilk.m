function [w, pw] = shapiroWilk(x, fun)
%SHAPIROWILK Shapiro-Wilk normality test, as shapiro.test in R.
%   [W, P] = shapiroWilk(X, FUN) is the statistic W and the p value of the
%   Shapiro-Wilk test of the values of X (missing values removed), with
%   the algorithm AS R94 (Royston, 1995) of swilk.c in R, and its errors
%   (identifier UComp:FUN): fewer than 3 or more than 5000 values, all
%   values identical.
x = sort(x(~isnan(x)));
n = numel(x);
if n < 3 || n > 5000
    error("UComp:" + fun, "sample size must be between 3 and 5000");
end
rng = x(n) - x(1);
if rng < 1e-10
    error("UComp:" + fun, "all 'x' values are identical");
end
if rng < 1
    x = x / rng;
end
[w, pw] = swilk(x);
end

function [w, pw] = swilk(x)
% swilk.c (R), without censoring (n1 = n)
g = [-2.273, .459];
c1 = [0., .221157, -.147981, -2.07119, 4.434685, -2.706056];
c2 = [0., .042981, -.293762, -1.752461, 5.682633, -3.582633];
c3 = [.544, -.39978, .025054, -6.714e-4];
c4 = [1.3822, -.77857, .062767, -.0020322];
c5 = [-1.5861, -.31082, -.083751, .0038915];
c6 = [-.4803, -.082676, .0030302];
n = numel(x);
nn2 = floor(n / 2);
an = n;
a = zeros(nn2, 1);
if n == 3
    a(1) = sqrt(0.5);
else
    an25 = an + .25;
    m = zeros(nn2, 1);
    for i = 1:nn2
        m(i) = qnorm((i - .375) / an25);
    end
    summ2 = 2 * sum(m .^ 2);
    ssumm2 = sqrt(summ2);
    rsn = 1 / sqrt(an);
    a1 = poly(c1, 6, rsn) - m(1) / ssumm2;
    if n > 5
        i1 = 3;
        a2 = -m(2) / ssumm2 + poly(c2, 6, rsn);
        fac = sqrt((summ2 - 2 * m(1) ^ 2 - 2 * m(2) ^ 2) / (1 - 2 * a1 ^ 2 - 2 * a2 ^ 2));
        a(2) = a2;
    else
        i1 = 2;
        fac = sqrt((summ2 - 2 * m(1) ^ 2) / (1 - 2 * a1 ^ 2));
    end
    a(1) = a1;
    for i = i1:nn2
        a(i) = m(i) / (-fac);
    end
end
range = x(n) - x(1);
xx = x(1) / range;
sx = xx;
sa = -a(1);
i = 1;
j = n - 1;
while i < n
    xi = x(i + 1) / range;
    sx = sx + xi;
    i = i + 1;
    if i ~= j
        sa = sa + sign(i - j) * a(min(i, j));
    end
    j = j - 1;
end
sa = sa / n;
sx = sx / n;
ssa = 0;
ssx = 0;
sax = 0;
j = n - 1;
for i = 0:n - 1
    if i ~= j
        asa = sign(i - j) * a(1 + min(i, j)) - sa;
    else
        asa = -sa;
    end
    xsx = x(i + 1) / range - sx;
    ssa = ssa + asa * asa;
    ssx = ssx + xsx * xsx;
    sax = sax + asa * xsx;
    j = j - 1;
end
ssassx = sqrt(ssa * ssx);
w1 = (ssassx - sax) * (ssassx + sax) / (ssa * ssx);
w = 1 - w1;
if n == 3
    pi6 = 1.90985931710274;
    stqr = 1.04719755119660;
    pw = pi6 * (asin(sqrt(w)) - stqr);
    pw = max(pw, 0);
    return
end
y = log(w1);
xx = log(an);
if n <= 11
    gamma = poly(g, 2, an);
    if y >= gamma
        pw = 1e-99;
        return
    end
    y = -log(gamma - y);
    mm = poly(c3, 4, an);
    s = exp(poly(c4, 4, an));
else
    mm = poly(c5, 4, xx);
    s = exp(poly(c6, 3, xx));
end
pw = 0.5 * erfc((y - mm) / s / sqrt(2));
end

function r = poly(cc, nord, x)
% poly() of swilk.c
r = cc(1);
if nord > 1
    p = x * cc(nord);
    for j = nord - 1:-1:2
        p = (p + cc(j)) * x;
    end
    r = r + p;
end
end

function q = qnorm(p)
q = -sqrt(2) * erfcinv(2 * p);
end
