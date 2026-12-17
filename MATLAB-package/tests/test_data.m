function tests = test_data
%TEST_DATA load_data against the datasets of the R package (reference/data.json).
tests = functiontests(localfunctions);
end

function setupOnce(~)
here = fileparts(mfilename("fullpath"));
addpath(fileparts(here), fullfile(here, "helpers"));
end

function test_datasets(tc)
r = read_ref(ref_file("data"));
for name = ["airpas" "ch4" "gdp" "ipi" "OECDgdp" "sales" "USgdp"]
    y = load_data(name);
    tc.verifyClass(y, "timetable");
    tc.verifyEqual(string(y.Properties.VariableNames), name);
    % exact values
    tc.verifyEqual(y.(name), r.(name).y, name);
    % dates: start and frequency of the ts
    freq = r.(name).frequency;
    start = r.(name).start;
    tc.verifyEqual(y.Time(1), datetime(start(1), (start(2) - 1) * 12 / freq + 1, 1), name);
    [regular, step] = isregular(y, "months");
    tc.verifyTrue(regular, name);
    tc.verifyEqual(calmonths(step), 12 / freq, name);
end
end

function test_unknown(tc)
tc.verifyError(@() load_data("AirPassengers"), "MATLAB:validators:mustBeMember");
end
