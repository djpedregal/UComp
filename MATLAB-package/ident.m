function out = ident(y, options)
%IDENT Autocorrelation functions of a time series.
%   T = ident(Y) plots the sample autocorrelation (ACF) and partial
%   autocorrelation (PACF) functions of Y and returns them in a table with
%   the Ljung-Box tests.
%   T = ident(Y, nCoef=N, nPar=K, runFromTests=true) sets other options
%   (name=value).
%
%   Arguments:
%     Y             a numeric vector, a timetable or a model (ETS, TETS or
%                   UComp object: its residuals)
%     nCoef         number of autocorrelation coefficients to estimate
%                   (default min(37, floor(length(Y) / 4)); at least the
%                   seasonal period of Y)
%     nPar          number of parameters in a model if Y is a residual
%                   (degrees of freedom of the Ljung-Box tests)
%     runFromTests  internal check: true does not plot
%
%   Value:
%     A table with the ACF (SACF), its significance (sa: + or - outside
%     the bands +-2/sqrt(n), . inside), the Ljung-Box statistic (LB) and its
%     p value (p.val), the PACF (SPACF) and its significance (sp), rounded
%     to 3 decimals.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     t = ident(y);
%
%   See also tests, sumStats, gaussTest, cusum, varTest, slide, plotSlide,
%   Accuracy, tsDisplay, plotAcfPacf, plotBar.
arguments
    y
    options.nCoef = []
    options.nPar = 0
    options.runFromTests = false
end
d = diagSeries(y, "ident");
nCoef = options.nCoef;
if isempty(nCoef)
    nCoef = min(37, floor(d.length / 4));
end
[out, ACF, PACF, n] = identTable(d, nCoef, options.nPar, "ident");
if ~options.runFromTests
    plotAcfPacf(ACF, PACF, s=d.frequency, n=n);
end
end
