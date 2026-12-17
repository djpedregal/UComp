function x = inv_box_cox(x, lambda)
%INV_BOX_COX Runs inverse of Box-Cox transform of a time series.
%   X = inv_box_cox(Z, LAMBDA) is the inverse of box_cox: exp(Z) if
%   |LAMBDA| < 1e-4, Z if LAMBDA is between 0.99 and 1.01, and
%   (Z * LAMBDA + 1) ^ (1 / LAMBDA) otherwise. It is inv.box.cox of R
%   (MATLAB does not allow dots in names).
%
%   Arguments:
%     Z       transformed time series (a numeric array or a timetable)
%     LAMBDA  lambda parameter used for Box-Cox transform
%
%   Value:
%     Inverse Box-Cox transformed time series
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y = inv_box_cox(box_cox(y, 0.5), 0.5);
%     plot(y.Time, y.airpas);
%
%   See also box_cox, invBoxCox, auxInvBoxCox, UC, UCforecast, UCvalidate,
%   UCfilter, UCsmooth, UCdisturb, UCcomponents.
if istimetable(x)
    x{:, :} = inv_box_cox(x{:, :}, lambda);
elseif abs(lambda) < 1e-4
    x = exp(x);
elseif lambda > 0.99 && lambda < 1.01
    % x as it is
else
    x = rPower(x * lambda + 1, 1 / lambda);
end
end
