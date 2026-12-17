function expect_ets(tc, m, r, tol)
%EXPECT_ETS Compare an ETS or TETS object with its R reference (ets_ref()).
%   expect_ets(TC, M, R) compares the object M with the fields R written by
%   ets_ref() in reference/make_reference.R: the model, lambda, s and h,
%   the criteria, parameters, forecasts and components (expect_ref), the
%   names of the components, the dates of the results, the size of the
%   bootstrap simulations and the printed table (expect_text).
%   expect_ets(TC, M, R, TOL) sets tolerances (struct; missing fields keep
%   their default):
%     crit     criteria and lambda                    (default 1e-6)
%     par      p and truep (scores at a limit in p:   (default 1e-6)
%              only their sign)
%     fore     yFor and yForV                         (default 1e-6)
%     comp     comp and v                             (default 1e-6)
%     textRel, textAbs   numbers of the printed table (default 0: identical)
%   Larger tolerances only with the reason written in the test.
arguments
    tc
    m
    r
    tol (1, 1) struct = struct()
end
def = struct(crit = 1e-6, par = 1e-6, fore = 1e-6, comp = 1e-6, textRel = 0, textAbs = 0);
for f = string(fieldnames(def))'
    if ~isfield(tol, f)
        tol.(f) = def.(f);
    end
end
tc.verifyEqual(m.model, r.model, "model");
expect_ref(tc, m.lambda, r.lambda, tol.crit, "lambda");
tc.verifyEqual(m.s, r.s, "s");
tc.verifyEqual(m.h, r.h, "h");
expect_ref(tc, m.criteria, r.criteria, tol.crit, "criteria");
expect_ref(tc, m.truep, r.truep, tol.par, "truep");
% The first numel(truep) values of p are the scores of the smoothing
% parameters (truep = their transformation into [lower, upper]). A score
% beyond +-10 is a parameter at its limit (within 5e-5 of the range): its
% value is wherever the optimizer stopped on a flat objective, so only its
% side is compared; the other values of p, with the tolerance.
tc.verifyEqual(numel(m.p), numel(r.p), "p (number of values)");
if numel(m.p) == numel(r.p)
    sat = false(size(r.p));
    sat(1:numel(r.truep)) = abs(r.p(1:numel(r.truep))) > 10;
    tc.verifyEqual(sign(m.p(sat)), sign(r.p(sat)), "p (scores at a limit)");
    tc.verifyTrue(all(abs(m.p(sat)) > 5), "p (scores at a limit)");
    expect_ref(tc, m.p(~sat), r.p(~sat), tol.par, "p");
end
expect_ref(tc, values(m.yFor), r.yFor, tol.fore, "yFor");
expect_ref(tc, values(m.yForV), r.yForV, tol.fore, "yForV");
expect_ref(tc, values(m.comp), r.comp, tol.comp, "comp");
expect_ref(tc, values(m.v), r.v, tol.comp, "v");
if isempty(r.compNames)
    tc.verifyEmpty(m.comp, "comp");
else
    tc.verifyEqual(string(m.comp.Properties.VariableNames(:)), r.compNames, "compNames");
end
if istimetable(m.y)
    tc.verifyTrue(isempty(m.yFor) || istimetable(m.yFor), "yFor is a timetable");
    tc.verifyTrue(isempty(m.comp) || istimetable(m.comp), "comp is a timetable");
end
expect_start(tc, m.yFor, r.yForTime, "yFor");
expect_start(tc, m.comp, r.compTime, "comp");
if isempty(r.ySimulDim)
    tc.verifyEmpty(m.ySimul, "ySimul");
else
    tc.verifyEqual(size(values(m.ySimul)), r.ySimulDim(:)', "ySimul");
end
if numel(r.table) < 3
    tc.verifyEqual(m.table(:), r.table(:), "table");    % not validated
else
    expect_text(tc, m.table, r.table, tol.textRel, tol.textAbs, "table");
end
if ~isempty(r.text)
    text = splitlines(string(evalc("disp(m)")));
    if text(end) == ""
        text(end) = [];
    end
    expect_text(tc, text, r.text, tol.textRel, tol.textAbs, "printed table");
end
end

function x = values(x)
% Numbers of a result (timetable, table or matrix)
if istimetable(x) || istable(x)
    x = x{:, :};
end
end

function expect_start(tc, x, info, msg)
% First date of a result against start() and frequency() of the R ts
if isempty(info) || isempty(x)
    return
end
if ~istimetable(x)
    return      % y was a numeric vector (R makes it a ts of frequency 1)
end
start = info.start;
freq = info.frequency;
tc.verifyEqual(x.Properties.RowTimes(1), ...
    datetime(start(1), (start(2) - 1) * 12 / freq + 1, 1), msg + " (first date)");
end
