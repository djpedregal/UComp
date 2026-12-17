function out = invBoxCox(y, yVar, lambda, const)
%INVBOXCOX Inverse of Box-Cox transformation with confidence bands.
%   OUT = invBoxCox(Y, YVAR, LAMBDA) calculates the inverse of the Box-Cox
%   transformation of Y (auxInvBoxCox) with confidence bands, calculated as
%   const times the standard error: the inverse of Y - 2 * sqrt(YVAR) and
%   of Y + 2 * sqrt(YVAR).
%   OUT = invBoxCox(Y, YVAR, LAMBDA, CONST) uses CONST standard errors.
%
%   Arguments:
%     Y       matrix, array or vector (or a timetable)
%     YVAR    matrix, array or vector of variances of Y
%     LAMBDA  lambda parameter of Box-Cox transformation
%     CONST   number of standard error for confidence band (default 2)
%
%   Value:
%     Inverse of Box-Cox heteroskedasticity transformation with confidence
%     bands. As in R, for a vector Y a table with the variables "y",
%     "conf-" and "conf+" (a matrix with those column names in R); for any
%     other Y (a matrix or a timetable; a list in R) a struct with the
%     fields y, confMinus and confPlus ("conf-" and "conf+" in R: MATLAB
%     does not allow those field names).
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = log([112; 118; 132; 129; 121]);
%     out = invBoxCox(y, repmat(0.01, 5, 1), 0)
%
%   See also auxInvBoxCox, inv_box_cox, box_cox.
arguments
    y
    yVar
    lambda
    const = 2
end
if istimetable(yVar)
    yVar = yVar{:, :};
end
lo = minusConst(y, const * sqrt(yVar));
hi = minusConst(y, -const * sqrt(yVar));
if isnumeric(y) && isvector(y)
    out = table(auxInvBoxCox(y(:), lambda), auxInvBoxCox(lo(:), lambda), ...
        auxInvBoxCox(hi(:), lambda), VariableNames = ["y", "conf-", "conf+"]);
else
    out = struct("y", auxInvBoxCox(y, lambda), "confMinus", auxInvBoxCox(lo, lambda), ...
        "confPlus", auxInvBoxCox(hi, lambda));
end
end

function z = minusConst(y, c)
% y - c, also for a timetable
if istimetable(y)
    z = y;
    z{:, :} = y{:, :} - fit(c, y{:, :});
else
    z = y - fit(c, y);
end
end

function c = fit(c, y)
% c in the shape of y (a scalar is used as it is)
if ~isscalar(c)
    c = reshape(c, size(y));
end
end
