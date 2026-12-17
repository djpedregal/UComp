function ax = plotBar(ACF, options)
%PLOTBAR Plot variable in bars.
%   AX = plotBar(ACF) plots ACF as vertical bars at lags 1, 2, ... in the
%   current axes and returns them.
%   AX = plotBar(ACF, s=S, n=N, label=LABEL) sets other options (name=value).
%
%   Arguments:
%     ACF    variable to plot
%     s      seasonal period: the bars at its multiples are drawn in red
%            (default 1)
%     n      number of observations: confidence bands +-2/sqrt(n) (default
%            NaN, no bands)
%     label  label for plot (default "ACF")
%
%   Value:
%     Handle of plot (the axes)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     t = ident(y, runFromTests=true);
%     ax = plotBar(t.SACF, s=12, n=height(y));
%
%   See also plotAcfPacf, ident, tsDisplay.
arguments
    ACF
    options.s = 1
    options.n = NaN
    options.label = "ACF"
end
ax = gca;
drawBar(ax, ACF, options.s, options.n, options.label);
end
