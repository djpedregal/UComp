function expect_text(tc, actual, expected, reltol, abstol, msg)
%EXPECT_TEXT Compare printed lines, allowing small differences in the numbers.
%   expect_text(TC, ACTUAL, EXPECTED, RELTOL, ABSTOL) verifies that the
%   string arrays ACTUAL and EXPECTED have the same lines once every number
%   is replaced by a mark, and that each pair of numbers satisfies
%   |a - b| <= ABSTOL + RELTOL * |b|. With RELTOL = ABSTOL = 0 the lines
%   must be the same; with tolerances, the amount of white space between
%   words does not count.
%
%   Used for the estimation and validation tables, whose numbers come from an
%   optimizer that stops at slightly different points with another compiler
%   and BLAS (MATLAB/DESIGN.md, "Diferencias numéricas con R"). With
%   tolerances, in the lines of the parameters (a label and four numbers:
%   value, S.E., |T|, |Grad|) only the value is compared: the gradient at
%   the end is optimizer noise, and the S.E. and |T| of a parameter at its
%   limit depend on how far its score went (a factor of exp(0.3) for a
%   score of -18.5 instead of -18.8).
arguments
    tc (1, 1) matlab.unittest.TestCase
    actual string
    expected string
    reltol (1, 1) double = 0
    abstol (1, 1) double = 0
    msg (1, 1) string = ""
end
% (the stopping criterion of the optimizer is not compared: stop_text)
actual = stop_text(actual(:));
expected = stop_text(expected(:));
tc.verifyEqual(numel(actual), numel(expected), msg + " (number of lines)");
if numel(actual) ~= numel(expected)
    return
end
number = "[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?";
exact = reltol == 0 && abstol == 0;
for i = 1:numel(actual)
    a = regexprep(actual(i), number, "#");
    b = regexprep(expected(i), number, "#");
    if ~exact
        % numbers of another width move the columns: -0.0000 for 0.0000,
        % 10.1234 for 9.8765
        a = regexprep(strtrim(a), "\s+", " ");
        b = regexprep(strtrim(b), "\s+", " ");
    end
    tc.verifyEqual(a, b, msg + sprintf(" (line %d)", i));
    a = str2double(regexp(actual(i), number, "match"));
    b = str2double(regexp(expected(i), number, "match"));
    if numel(a) ~= numel(b)
        continue
    end
    if exact
        tc.verifyEqual(regexp(actual(i), number, "match"), ...
            regexp(expected(i), number, "match"), msg + sprintf(" (line %d)", i));
    else
        if ~isempty(regexp(regexprep(expected(i), number, "#"), "^\s*\S+:(\s+#){4}\s*$", "once"))
            a = a(1);       % line of a parameter: its value only
            b = b(1);
        end
        bad = abs(a - b) > abstol + reltol * abs(b);
        tc.verifyFalse(any(bad), msg + sprintf(" (line %d: %s / R: %s)", i, ...
            strtrim(actual(i)), strtrim(expected(i))));
    end
end
end
