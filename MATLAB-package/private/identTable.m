function [out, ACF, PACF, n] = identTable(d, nCoef, nPar, fun)
%IDENTTABLE The calculations of ident in R.
%   [OUT, ACF, PACF, N] = identTable(D, NCOEF, NPAR, FUN) works on the series
%   D of diagSeries: at least frequency() coefficients, missing values at
%   the start and at the end out, then the autocorrelations (sums of the
%   complete pairs over the sum of squares), the partial autocorrelations
%   (Durbin-Levinson from them), the bands +-2/sqrt(N), the signs and the
%   Ljung-Box tests with NPAR parameters. OUT is the table of R (SACF, sa,
%   LB, p.val, SPACF, sp, rounded to 3 decimals); ACF and PACF are not
%   rounded; N is the length of the series without the missing values at
%   both ends.
nCoef = max(nCoef, d.frequency);
d = trimNaN(d);
x = d.x - mean(d.x, "omitnan");
n = numel(x);
aux = zeros(nCoef + 1, 1);
for i = 0:nCoef
    prod = x(1:n - i) .* x(i + 1:n);
    aux(i + 1) = sum(prod(~isnan(prod)));
end
aux = aux / aux(1);
ACF = aux(end - nCoef + 1:end);
% PACF from ACF
PACF = ACF;
fi = zeros(nCoef, 1);
fi(1) = ACF(1);
for i = 1:nCoef - 1
    fi(i + 1) = (ACF(i + 1) - sum(fi(1:i) .* flip(ACF(1:i)))) / (1 - sum(fi .* ACF(1:numel(fi))));
    PACF(i + 1) = fi(i + 1);
    fi(1:i) = fi(1:i) - fi(i + 1) * flip(fi(1:i));
end
BAND = repmat(2 / sqrt(n), nCoef, 1);
SIGa = repmat(".", nCoef, 1);
SIGa(ACF > BAND) = "+";
SIGa(ACF < -BAND) = "-";
SIGp = repmat(".", nCoef, 1);
SIGp(PACF > BAND) = "+";
SIGp(PACF < -BAND) = "-";
BOX = NaN(nCoef, 1);
pval = BOX;
for i = 1:nCoef
    [BOX(i), pval(i)] = boxTest(x, i, nPar, fun);
end
out = table(round(ACF, 3), SIGa, round(BOX, 3), round(pval, 3), round(PACF, 3), SIGp, ...
    VariableNames = ["SACF", "sa", "LB", "p.val", "SPACF", "sp"]);
end
