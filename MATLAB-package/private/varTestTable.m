function out = varTestTable(d, parts)
%VARTESTTABLE The calculations of varTest in R.
%   OUT = varTestTable(D, PARTS) is var.test(head(x, n1), tail(x, n1)) of R
%   for the series D of diagSeries (missing values at both ends out), with
%   n1 = floor(n * PARTS): F = var(first) / var(last) without their missing
%   values, and p value 2 * min(pf(F), 1 - pf(F)). OUT is the one-row table
%   of R (Portion_of_data as text, F_statistic and p.value rounded to 4
%   decimals).
d = trimNaN(d);
n = numel(d.x);
n1 = floor(n * parts);
a = d.x(1:n1);
b = d.x(n - n1 + 1:n);
a = a(isfinite(a));
b = b(isfinite(b));
F = var(a) / var(b);
dfa = numel(a) - 1;
dfb = numel(b) - 1;
p = betainc(dfa * F / (dfa * F + dfb), dfa / 2, dfb / 2);
p = 2 * min(p, 1 - p);
out = table(string(sprintf("%.15g", round(parts, 5))), round(F, 4), round(p, 4), ...
    VariableNames = ["Portion_of_data", "F_statistic", "p.value"]);
end
