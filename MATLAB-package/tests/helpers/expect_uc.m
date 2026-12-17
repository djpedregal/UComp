function expect_uc(tc, m, r, tol)
%EXPECT_UC Compare a UComp object with its R reference (uc_ref()).
%   expect_uc(TC, M, R) compares every property of the UComp object M with
%   the fields R written by uc_ref() in reference/make_reference.R: the
%   list of properties (the fields of the R object; u is always there,
%   empty when R removed it), strings exactly, numbers with expect_ref,
%   the names of the named vectors (row names of p, coef, covp) and of the
%   matrices (variables of comp, compV, a, P), the first date of the results
%   with dates and the printed table (expect_text).
%   expect_uc(TC, M, R, TOL) sets tolerances (struct; missing fields keep
%   their default):
%     crit     criteria, lambda and the inputs         (default 1e-6)
%     par      p and coef                             (default 1e-6)
%     covp     covp                                   (default 1e-6)
%     fore     yFor and yForV                         (default 1e-6)
%     comp     comp, compV, a, P, v, yFit, yFitV,     (default 1e-6)
%              eta and eps
%     textRel, textAbs   numbers of the printed table (default 0: identical)
%   Larger tolerances only with the reason written in the test.
arguments
    tc
    m
    r
    tol (1, 1) struct = struct()
end
def = struct(crit = 1e-6, par = 1e-6, covp = 1e-6, fore = 1e-6, comp = 1e-6, ...
    textRel = 0, textAbs = 0);
for f = string(fieldnames(def))'
    if ~isfield(tol, f)
        tol.(f) = def.(f);
    end
end
tc.verifyClass(m, "UComp");
% Properties: the fields of R, in their order. The fields R does not have
% (u, removed by UC and UCforecast when it was NULL; hidden and compV, added
% by UCcommand) are empty properties
names = string(r.names(:));
props = string(properties(m));
tc.verifyEqual(props(ismember(props, names)), names, "properties");
for f = props(~ismember(props, names))'
    tc.verifyEmpty(m.(f), f + " (not in the R object)");
end
groups = struct( ...
    crit = ["y", "u", "h", "lambda", "arma", "outlier", "tTest", "periods", "rhos", ...
            "verbose", "stepwise", "p0", "criteria", "TVP", "seas", "compPlus", "compMinus"], ...
    par = ["p", "coef"], covp = "covp", fore = ["yFor", "yForV"], ...
    comp = ["comp", "compV", "a", "P", "v", "yFit", "yFitV", "eta", "eps"]);
strings = ["model", "criterion", "trendOptions", "seasonalOptions", "irregularOptions", "estimOk"];
for f = string(fieldnames(r.fields))'
    expected = r.fields.(f);
    actual = m.(f);
    if f == "estimOk"
        tc.verifyEqual(stop_text(actual), stop_text(expected), f);
    elseif any(strings == f)
        tc.verifyEqual(string(actual), expected, f);
    elseif f == "table"
        if numel(expected) < 3
            tc.verifyEqual(actual, expected, "table");    % NA: not validated
        else
            expect_text(tc, actual, expected, tol.textRel, tol.textAbs, "table");
        end
    elseif f == "hidden"
        if isempty(expected)
            tc.verifyEmpty(actual, "hidden");
        else
            tc.verifyEqual(string(fieldnames(actual)), string(fieldnames(expected)), "hidden");
            tc.verifyEqual(stop_text(actual.estimOk), stop_text(expected.estimOk), ...
                "hidden.estimOk");
        end
    else
        g = "";
        for k = string(fieldnames(groups))'
            if any(groups.(k) == f)
                g = k;
            end
        end
        tc.assertNotEqual(g, "", "field " + f + " not in a group");
        if f == "p" && numel(values(actual)) == numel(expected)
            % p holds the logs of the standard deviations relative to the
            % concentrated one: below -5, a variance below 5e-5 times the
            % concentrated variance (-300: constrained to zero). The likelihood
            % is flat there and the value is wherever the optimizer stopped
            % (-6.86 in MATLAB and -8.23 in R for the irregular of llt/equal of
            % log(airpas), a variance of 5e-8 with |T| = 0), so these are only
            % compared by being below -5
            pa = values(actual);
            zero = expected < -5;
            tc.verifyTrue(all(pa(zero) < -5), "p (variances at zero)");
            expect_ref(tc, pa(~zero), expected(~zero), tol.(g), f);
        else
            expect_ref(tc, values(actual), expected, tol.(g), f);
        end
        expect_names(tc, actual, r, f);
        expect_start(tc, actual, r.times.(f), f);
    end
end
if ~isempty(r.text)
    text = splitlines(string(evalc("disp(m)")));
    if text(end) == ""
        text(end) = [];
    end
    expect_text(tc, text, r.text, tol.textRel, tol.textAbs, "printed table");
end
end

function expect_names(tc, x, r, f)
% Names of a named vector (row names of a table) and column names of a matrix
% (variables of a table), as in R. The ts without column names (v, yFit,
% eta... "Series 1" in R) are timetables with a variable named after the
% field (MATLAB/DESIGN.md)
vnames = r.vnames.(f);
cnames = r.colnames.(f);
rnames = r.rownames.(f);
if ~isempty(vnames)
    tc.verifyTrue(istable(x), f + " is a table");
    if istable(x)
        tc.verifyEqual(string(x.Properties.RowNames), vnames(:), f + " (names)");
    end
end
if ~isempty(rnames)
    tc.verifyEqual(string(x.Properties.RowNames), rnames(:), f + " (row names)");
end
if ~isempty(cnames) && ~all(startsWith(cnames, "Series ") & ~any(f == ["a", "P"]))
    tc.verifyTrue(istable(x) || istimetable(x), f + " is a table");
    if istable(x) || istimetable(x)
        tc.verifyEqual(string(x.Properties.VariableNames(:)), cnames(:), f + " (column names)");
    end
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
if isempty(info)
    tc.verifyFalse(istimetable(x), msg + " (not a ts in R)");
    return
end
if istimetable(x)
    start = info.start;
    freq = info.frequency;
    tc.verifyEqual(x.Properties.RowTimes(1), ...
        datetime(start(1), (start(2) - 1) * 12 / freq + 1, 1), msg + " (first date)");
else
    tc.verifyFail(msg + " should be a timetable");
end
end
