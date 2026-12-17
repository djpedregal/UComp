function [output, d] = etsCall(m, command, fun, core)
%ETSCALL Run a command of the ETS or TETS core (ETSc or TETSc in the R package).
%   [OUTPUT, D] = etsCall(M, COMMAND, FUN) prepares the inputs of the ETS
%   object M as the R functions ETSestim, ETSvalidate and ETScomponents do,
%   calls the MEX with COMMAND ("estimate", "validate" or "components") and
%   returns its output (a struct with the fields of the R list) and the time
%   series description D (tsData). The errors of the core stop with the
%   identifier "UComp:<FUN>" and the core's message, as stop() in R.
%   [OUTPUT, D] = etsCall(M, COMMAND, FUN, "TETSc") calls the TETS core, with
%   the censoring limits M.Ymin and M.Ymax at the end (TETSestim,
%   TETSvalidate and TETScomponents in R).
%   With bootstrap, the seed of the core's random numbers is drawn from the
%   MATLAB generator, so rng() makes the simulations reproducible.
if nargin < 4
    core = "ETSc";
end
d = tsData(m.y, fun);
u = inputMatrix(m.u);
args = {core, command, d.values, u, m.model, m.s, m.h, ...
    m.criterion, m.armaIdent, m.identAll, m.forIntervals, ...
    m.bootstrap, m.nSimul, m.verbose, m.lambda, ...
    m.alphaL, m.betaL, m.gammaL, m.phiL, m.p0};
if core == "TETSc"
    args = [args, {double(m.Ymin), double(m.Ymax)}];
end
if m.bootstrap
    args{end + 1} = randi(intmax("int32"));
end
output = ucompMex(args{:});
if isfield(output, "errorExit")
    error("UComp:" + fun, "%s", output.errorText);
end
end

function u = inputMatrix(u)
% As in R: NULL stays NULL, a vector is a row, a matrix is passed as it is
% (the core transposes it if it has more rows than columns)
if istimetable(u) || istable(u)
    u = u{:, :};
end
u = double(u);
if ~isempty(u) && isvector(u)
    u = reshape(u, 1, []);
end
end
