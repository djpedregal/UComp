function d = expect_ref(tc, actual, expected, tol, msg)
%EXPECT_REF Compare numbers with R's all.equal() semantics.
%   D = expect_ref(TC, ACTUAL, EXPECTED) verifies, in the test case TC
%   (matlab.unittest), that ACTUAL and EXPECTED hold the same numbers,
%   ignoring names and dimensions (both are flattened in column-major
%   order; structs, tables and cells are flattened field by field, as R's
%   unlist(); only the numeric and logical variables of a table): same count, missing values (NaN) and infinite values in the
%   same positions, and a mean relative difference of the rest <= TOL
%   (default 1e-6). As all.equal(), the difference is absolute when the
%   mean absolute value of EXPECTED is <= TOL. D is that difference.
%   Compare strings, dates and sizes with verifyEqual.
%
%   Relax TOL only with a reason written in the test (an optimizer, a
%   simulation).
%
%   See also READ_REF.
arguments
    tc (1, 1) matlab.unittest.TestCase
    actual
    expected
    tol (1, 1) double = 1e-6
    msg (1, 1) string = ""
end
a = to_num(actual);
b = to_num(expected);
d = NaN;
tc.verifyEqual(numel(a), numel(b), msg + " (number of values)");
if numel(a) ~= numel(b)
    return
end
tc.verifyEqual(isnan(a), isnan(b), msg + " (missing values)");
inf_a = isinf(a);
tc.verifyEqual(inf_a, isinf(b), msg + " (infinite values)");
tc.verifyEqual(a(inf_a & isinf(b)), b(inf_a & isinf(b)), msg + " (infinite values)");
ok = isfinite(a) & isfinite(b);
if ~any(ok)
    d = 0;
    return
end
d = mean(abs(a(ok) - b(ok)));
scale = mean(abs(b(ok)));
if isfinite(scale) && scale > tol
    d = d / scale;
end
diagnostic = msg + " (mean relative difference)";
if ~(d <= tol)
    diagnostic = diagnostic + newline + values_text(a, b);
end
tc.verifyLessThanOrEqual(d, tol, diagnostic);
end

function s = values_text(a, b)
% The values compared, for the diagnostic of a failure: all of them if there
% are few, otherwise the ones with the largest differences
i = (1:numel(a))';
if numel(a) > 8
    [~, k] = sort(abs(a - b), "descend", MissingPlacement = "last");
    i = sort(k(1:8));
end
s = "    position    MATLAB    R" + newline + ...
    join(compose("    %d    %.10g    %.10g", i, a(i), b(i)), newline);
end

function v = to_num(x)
if isnumeric(x) || islogical(x)
    v = double(x(:));
elseif istable(x) || istimetable(x)
    % numeric and logical variables only, in order (column-major)
    parts = {};
    for name = string(x.Properties.VariableNames)
        col = x.(name);
        if isnumeric(col) || islogical(col)
            parts{end + 1} = double(col(:)); %#ok<AGROW>
        end
    end
    v = vertcat(zeros(0, 1), parts{:});
elseif isstruct(x)
    c = struct2cell(x(:));
    v = to_num(c(:));
elseif iscell(x)
    parts = cellfun(@to_num, x(:), UniformOutput = false);
    v = vertcat(zeros(0, 1), parts{:});
else
    error("expect_ref:type", "Cannot compare values of class %s as numbers.", ...
        class(x));
end
end
