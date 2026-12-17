function out = TETSsetup(y, options)
%TETSSETUP Sets up TOBIT TETS general univariate models.
%   M = TETSsetup(Y, Ymin=LOW) creates a TETS object for the time series Y
%   censored from below at LOW, with the default options, without
%   estimating it.
%   M = TETSsetup(Y, model="AAA", Ymin=LOW, Ymax=HIGH, ...) sets other
%   options (name=value).
%
%   If no observation is at a limit (min(Ymax - Y) and min(Y - Ymin) are
%   not 0), the data are not censored and M is an ETS object (with the
%   properties Ymin and Ymax set), as in R.
%
%   See TETS for the arguments and the value, and TETSforecast for details.
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = TETSsetup(y);
%     m1 = TETSsetup(y, model="???");
%     m1 = TETSsetup(y, model="?AA");
%
%   See also TETS, TETSforecast, TETSvalidate, TETScomponents.
arguments
    y
    options.u = []
    options.model = "???"
    options.s = []
    options.h = []
    options.criterion = "aicc"
    options.forIntervals = false
    options.bootstrap = false
    options.nSimul = 5000
    options.verbose = false
    options.alphaL = [0, 1]
    options.betaL = []
    options.gammaL = []
    options.phiL = [0.8, 0.98]
    options.p0 = -99999
    options.Ymin = -Inf
    options.Ymax = Inf
end
out = ETSsetup(y, u=options.u, model=options.model, s=options.s, h=options.h, ...
    criterion=options.criterion, lambda=1, armaIdent=false, identAll=false, ...
    forIntervals=options.forIntervals, bootstrap=options.bootstrap, ...
    nSimul=options.nSimul, verbose=options.verbose, alphaL=options.alphaL, ...
    betaL=options.betaL, gammaL=options.gammaL, phiL=options.phiL, p0=options.p0);
out.Ymin = options.Ymin;
out.Ymax = options.Ymax;
if tetsCensored(tsData(out.y, "TETSsetup").values, out.Ymin, out.Ymax, "TETSsetup")
    out = etsCopy(TETS(), out);
end
end
