function results = run_tests(name)
%RUN_TESTS Run the tests of the MATLAB version of UComp.
%   From the root of the MATLAB version:  matlab -batch "run_tests"
%   run_tests("estim") runs only tests/test_estim.m.
%   The tests compare the results with the reference results written by the
%   R package in ../reference (read_ref, expect_ref in tests/helpers).
arguments
    name (1, 1) string = ""
end
here = fileparts(mfilename('fullpath'));
addpath(here);
addpath(fullfile(here, 'tests', 'helpers'));
if name == ""
    % (the folder is given as a suite: runtests(".../tests") would take it
    % for the function tests of the package)
    results = run(matlab.unittest.TestSuite.fromFolder(fullfile(here, 'tests')));
else
    results = runtests(fullfile(here, 'tests', "test_" + name + ".m"));
end
disp(table(results));
fprintf('\n%d passed, %d failed, %d incomplete\n', sum([results.Passed]), ...
    sum([results.Failed]), sum([results.Incomplete]));
if any([results.Failed])
    error('UComp:tests', 'Some tests failed.');
end
end
