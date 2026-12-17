function s = rFormat(x, digits)
%RFORMAT format(x, digits) of a numeric vector in R (formatReal in format.c).
%   S = rFormat(X, DIGITS) formats the values of X together, as R prints a
%   numeric vector or a column of a matrix or data.frame: with DIGITS
%   significant digits (default 7, getOption("digits")) for the value that
%   needs most, the same number of decimals for all, in fixed notation
%   unless the scientific one is narrower, right-justified to a common
%   width. Missing values are "NA". S is a string array of the size of X.
if nargin < 2
    digits = 7;
end
sz = size(x);
x = double(x(:));
fin = isfinite(x);
neg = false;
mxsl = -Inf;
rgt = -Inf;
mxe = -Inf;
mne = Inf;
mxns = -Inf;
mxl = -Inf;
for i = find(fin)'
    [isneg, kpower, nsig, widens] = scientific(x(i), digits);
    left = kpower + 1;
    if widens
        left = left - 1;
    end
    sleft = isneg + max(left, 1);
    right = nsig - left;
    neg = neg || isneg;
    rgt = max(rgt, right);
    mxl = max(mxl, left);
    mxsl = max(mxsl, sleft);
    mxns = max(mxns, nsig);
    mxe = max(mxe, kpower);
    mne = min(mne, kpower);
end
s = strings(numel(x), 1);
if any(fin)
    if mxl < 0
        mxsl = 1 + neg;
    end
    rgt = max(rgt, 0);
    wF = mxsl + rgt + (rgt ~= 0);
    if mxe >= 100 || mne <= -99
        e = 2;
    else
        e = 1;
    end
    d = mxns - 1;
    wE = neg + (d > 0) + d + 4 + e;
    if wF <= wE
        for i = find(fin)'
            s(i) = sprintf("%.*f", rgt, x(i));
        end
    else
        for i = find(fin)'
            s(i) = sciString(x(i), d, e);
        end
    end
end
s(isnan(x)) = "NA";
s(x == Inf) = "Inf";
s(x == -Inf) = "-Inf";
w = max(strlength(s));
s = pad(s, w, "left");
s = reshape(s, sz);
end

function [neg, kpower, nsig, widens] = scientific(x, R)
% scientific() of format.c: sign, decimal exponent and significant digits
% of x rounded to R significant digits
neg = x < 0;
alpha = abs(x);
if alpha == 0
    kpower = 0;
    nsig = 1;
    widens = false;
    return
end
kp = floor(log10(alpha)) - R + 1;
rPrec = alpha / 10 ^ kp;
if rPrec < 10 ^ (R - 1)
    rPrec = rPrec * 10;
    kp = kp - 1;
end
a = round(rPrec);
nsig = R;
for j = 1:R
    a = a / 10;
    if a == floor(a)
        nsig = nsig - 1;
    else
        break
    end
end
if nsig == 0 && R > 0
    nsig = 1;
    kp = kp + 1;
end
kpower = kp + R - 1;
rgt = min(max(R - kpower, 0), 22);
fuzz = 0.5 / 10 ^ rgt;
widens = kpower > 0 && kpower <= 22 && alpha < 10 ^ kpower - fuzz;
end

function s = sciString(x, d, e)
% %.de with an exponent of at least e digits (two in C, as R prints them)
s = string(sprintf("%.*e", d, x));
parts = split(s, "e");
ex = str2double(parts(2));
sgn = "+";
if ex < 0
    sgn = "-";
end
s = parts(1) + "e" + sgn + sprintf("%0*d", max(e, 2), abs(ex));
end
