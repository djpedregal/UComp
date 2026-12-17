function tests = test_examples
%TEST_EXAMPLES Every exported function has a help text with its sections,
%   and the code of its "Examples:" section runs (as R CMD check runs the
%   examples of the help pages).
tests = functiontests(localfunctions);
end

function setupOnce(tc)
here = fileparts(mfilename("fullpath"));
addpath(fileparts(here), fullfile(here, "helpers"));
old = get(groot, "DefaultFigureVisible");
set(groot, "DefaultFigureVisible", "off");
tc.addTeardown(@() set(groot, "DefaultFigureVisible", old));
tc.addTeardown(@() close("all"));
end

function test_help_and_examples(tc)
for name = exported()
    text = string(help(name));
    tc.verifyNotEmpty(strfind(text, "Examples:"), name + ": no Examples section");
    tc.verifyNotEmpty(strfind(text, "See also"), name + ": no See also line");
    code = examples(text);
    tc.verifyNotEmpty(code, name + ": empty Examples section");
    try
        runExample(code);
    catch e
        tc.verifyFail(name + ": the example fails: " + e.message);
    end
end
end

function names = exported()
% Functions and classes in the root of the MATLAB version
root = fileparts(fileparts(mfilename("fullpath")));
files = string({dir(fullfile(root, "*.m")).name});
names = erase(files, ".m");
names = setdiff(names, ["buildfile" "run_tests" "Contents"]);
end

function code = examples(text)
% Lines between "Examples:" and "See also", without the indentation
lines = splitlines(text);
first = find(contains(lines, "Examples:"), 1);
last = find(contains(lines, "See also"), 1);
code = strtrim(lines(first + 1:last - 1));
code = code(code ~= "");
end

function runExample(code)
evalc(strjoin(code, newline));
end
