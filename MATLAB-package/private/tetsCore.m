function core = tetsCore(m, fun)
%TETSCORE Core command of TETSvalidate and TETScomponents for an object.
%   CORE = tetsCore(M, FUN) is "ETSc" when R would use ETSc
%   (inherits(m, "ETS"): an ETS object, which TETSsetup returns when the
%   data are not censored) and "TETSc" otherwise.
%   In MATLAB, TETS is a subclass of ETS, so the test is that M is not a
%   TETS object. A TETS object whose data are not censored (the TETS
%   constructor makes one, because it cannot return an ETS object) also
%   uses "ETSc", as the ETS object that the R function TETS returns.
%   The test of censoring is the one of TETSsetup, which has already warned
%   about limits of another length: here it does not warn again.
if ~isa(m, "TETS")
    core = "ETSc";
    return
end
w = warning("off", "UComp:" + fun);
c = onCleanup(@() warning(w));
if tetsCensored(tsData(m.y, fun).values, m.Ymin, m.Ymax, fun)
    core = "TETSc";
else
    core = "ETSc";
end
end
