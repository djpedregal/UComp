function out = varTest(y, parts)
%VARTEST Ratio of variances test.
%   T = varTest(Y) is the F test of equal variances of the first and the
%   last third of Y (var.test in R).
%   T = varTest(Y, PARTS) uses the first and last PARTS of the sample.
%
%   Arguments:
%     Y      a numeric vector, a timetable or a model (ETS, TETS or UComp
%            object: its residuals). Missing values at the start and at the
%            end are left out.
%     PARTS  portion of sample to estimate variances (default 1/3)
%
%   Value:
%     Table with test results (Portion_of_data, F_statistic, p.value)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     t = varTest(y)
%
%   See also tests, sumStats, gaussTest, ident, cusum, slide, plotSlide,
%   Accuracy, tsDisplay.
arguments
    y
    parts = 1 / 3
end
out = varTestTable(diagSeries(y, "varTest"), parts);
end
