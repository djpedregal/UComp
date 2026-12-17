function tl = plotAcfPacf(ACF, PACF, options)
%PLOTACFPACF Plot of ACF and PACF.
%   plotAcfPacf(ACF, PACF) plots ACF and PACF in bars, one above the other,
%   in the current figure.
%   plotAcfPacf(ACF, PACF, s=S, n=N) sets other options (name=value).
%   TL = plotAcfPacf(...) returns the tiled layout.
%
%   Arguments:
%     ACF          variable to plot
%     PACF         second variable to plot
%     s            seasonal period (default 1)
%     n            number of observations, for the bands (default NaN)
%     runFromTest  internal check variable: true does not plot
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     t = ident(y, runFromTests=true);
%     plotAcfPacf(t.SACF, t.SPACF, s=12, n=height(y));
%
%   See also plotBar, ident, tsDisplay.
arguments
    ACF
    PACF
    options.s = 1
    options.n = NaN
    options.runFromTest = false
end
tl = [];
if options.runFromTest
    return
end
tl = tiledlayout(2, 1);
drawBar(nexttile(tl), ACF, options.s, options.n, "ACF");
drawBar(nexttile(tl), PACF, options.s, options.n, "PACF");
end
