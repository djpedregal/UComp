function x = box_cox(x, lambda)
%BOX_COX Runs Box-Cox transform of a time series.
%   Z = box_cox(X, LAMBDA) is the Box-Cox transform of X: log(X) if
%   |LAMBDA| < 1e-4, X if LAMBDA is between 0.99 and 1.01, and
%   (X ^ LAMBDA - 1) / LAMBDA otherwise. It is box.cox of R (MATLAB does
%   not allow dots in names).
%
%   Arguments:
%     X       time series (a numeric array or a timetable)
%     LAMBDA  lambda parameter for Box-Cox transform
%
%   Value:
%     Box-Cox transformed time series
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     z = box_cox(y, 0.5);
%     plot(z.Time, z.airpas);
%
%   See also inv_box_cox, invBoxCox, auxInvBoxCox, UC, UCforecast,
%   UCvalidate, UCfilter, UCsmooth, UCdisturb, UCcomponents.
if istimetable(x)
    x{:, :} = box_cox(x{:, :}, lambda);
elseif abs(lambda) < 1e-4
    x = log(x);
elseif lambda > 0.99 && lambda < 1.01
    % x as it is
else
    x = (rPower(x, lambda) - 1) / lambda;
end
end
