function drawCusum(ax1, ax2, c)
%DRAWCUSUM The two plots of cusum in R.
%   drawCusum(AX1, AX2, C) draws the CUSUM with its bands and the zero line
%   in AX1 and the CUSUMsq with its bands and the line t / n in AX2, from
%   the struct C of cusumData. The lines carry the tags "cusum", "band",
%   "cusumsq".
plot(ax1, c.t, c.cusum, "k", Tag = "cusum");
hold(ax1, "on");
plot(ax1, c.t, [c.cusumBand, -c.cusumBand], "--r", Tag = "band");
plot(ax1, c.t, zeros(size(c.t)), "r");
hold(ax1, "off");
ylabel(ax1, "CUSUM");
xlabel(ax1, "Time");
plot(ax2, c.t, c.cusumsq, "k", Tag = "cusumsq");
hold(ax2, "on");
plot(ax2, c.t, c.cusumsqBand, "--r", Tag = "band");
plot(ax2, c.t, c.t / numel(c.t), "r");
hold(ax2, "off");
ylabel(ax2, "CUSUMsq");
xlabel(ax2, "Time");
end
