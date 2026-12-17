function out = sumStats(y, decimals)
%SUMSTATS Summary statistics of a matrix of variables.
%   S = sumStats(Y) returns the summary statistics of Y: position,
%   dispersion, skewness, kurtosis, etc.
%   S = sumStats(Y, DECIMALS) rounds them to DECIMALS decimals (default 5).
%
%   Arguments:
%     Y         a numeric vector, a timetable or a model (ETS, TETS or
%               UComp object: its residuals). Missing values at the start
%               and at the end are left out.
%     DECIMALS  number of decimals for table
%
%   Value:
%     Table of values (one variable, "Serie 1", with the names of the
%     statistics as row names)
%
%   With a model, as in R, "Data points" and "Missing" are those of the
%   object (number of properties and of properties that are NaN), not of
%   its residuals.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     s = sumStats(y)
%
%   See also tests, gaussTest, ident, cusum, varTest, slide, plotSlide,
%   Accuracy, tsDisplay.
arguments
    y
    decimals = 5
end
out = sumStatsTable(diagSeries(y, "sumStats"), decimals);
end
