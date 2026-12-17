function f = ref_file(name)
%REF_FILE Path of a reference result written by reference/make_reference.R.
%   F = ref_file(NAME) is ../reference/NAME.json from the root of the MATLAB
%   version (UComp7/reference here, reference/ in the GitHub repository).
here = fileparts(mfilename("fullpath"));            % tests/helpers
f = fullfile(here, "..", "..", "..", "reference", name + ".json");
if ~isfile(f)
    error("UComp:tests", "Reference %s not found: run reference/make_reference.R", f);
end
end
