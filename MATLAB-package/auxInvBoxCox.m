function out = auxInvBoxCox(y, lambda)
%AUXINVBOXCOX Inverse of Box-Cox transformation.
%   X = auxInvBoxCox(Y, LAMBDA) is exp(Y) if |LAMBDA| < 0.02, Y if
%   LAMBDA > 0.98, and (Y * LAMBDA + 1) ^ (1 / LAMBDA) otherwise (other
%   limits than inv_box_cox, as in R).
%
%   Arguments:
%     Y       matrix, array or vector (or a timetable)
%     LAMBDA  lambda parameter of Box-Cox transformation
%
%   Value:
%     Inverse of Box-Cox heteroskedasticity transformation
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     x = auxInvBoxCox(log([10, 20, 30]), 0);
%
%   See also invBoxCox, inv_box_cox, box_cox.
if istimetable(y)
    out = y;
    out{:, :} = auxInvBoxCox(y{:, :}, lambda);
elseif abs(lambda) < 0.02
    out = exp(y);
elseif lambda > 0.98
    out = y;
else
    out = rPower(y * lambda + 1, 1 / lambda);
end
end
