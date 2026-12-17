function out = UChp(y, lambda)
%UCHP Hodrick-Prescott filter estimation.
%   CYCLE = UChp(Y) estimates the cycle of the time series Y (a timetable)
%   as Y minus the trend of an integrated random walk model
%   ("irw/none/arma(0,0)").
%   CYCLE = UChp(Y, LAMBDA) sets the smoothing constant (default 1600).
%
%   As in R, LAMBDA is not used: the R function stores it where the core
%   does not read it, so the variances of the model are estimated by
%   Maximum Likelihood whatever LAMBDA is.
%
%   Arguments:
%     Y       a time series (a timetable with one variable)
%     LAMBDA  smoothing constant (default: 1600)
%
%   Value:
%     The cycle estimation (a timetable with the dates of Y)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("USgdp");
%     cycle = UChp(y);
%     plot(cycle.Time, cycle.USgdp);
%
%   See also UC, UCforecast, UCvalidate, UCfilter, UCsmooth, UCcomponents,
%   UCdisturb.
arguments
    y
    lambda = 1600
end
m = UCsetup(y, model="irw/none/arma(0,0)");
m.hidden.truePar = [log(1 / lambda) / 2, 0];
m = UCcomponents(m);
trend = m.comp(:, 1);
if istimetable(y)
    % y - m$comp[, 1] of two ts in R: the dates in both
    [ok, loc] = ismember(y.Properties.RowTimes, trend.Properties.RowTimes);
    out = y(ok, :);
    out{:, 1} = y{ok, 1} - trend{loc(ok), 1};
else
    out = y - trend{1:numel(y), 1};
end
end
