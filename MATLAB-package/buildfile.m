function plan = buildfile
%BUILDFILE Build plan of UComp for MATLAB (R2022b or later, for developers).
%   buildtool sync    copies the C++ core of the R package into src/core, the
%                     datasets of ../reference/data into data/, the license
%                     (../github/LICENSE here, ../LICENSE in the repository)
%                     into LICENSE and ../logo_UComp.png into logo_UComp.png
%   buildtool mex     compiles the MEX gateway into private/ (default task)
%   buildtool test    runs the tests
%   buildtool toolbox packages UComp.mltbx with the MEX files there are in
%                     private/, the sources and the Armadillo headers (R2023a
%                     or later; see packaging/package_toolbox)
%
%   The core is an exact copy of the R package's src/ (UComp7/src when this
%   folder is UComp7/MATLAB, R-package/src in the GitHub repository); it is
%   never edited here. Armadillo is taken from the environment variable
%   ARMADILLO_INCLUDE (a folder with the header "armadillo") or, if it is not
%   set, from the R package RcppArmadillo, so that both front ends compile the
%   core with the same Armadillo.
plan = buildplan(localfunctions);
plan.DefaultTasks = "mex";
plan("mex").Dependencies = "sync";
plan("test").Dependencies = "mex";
end

function syncTask(~)
% Copy the C++ core from the R package into src/core, and the datasets from
% the reference results into data/
root = fileparts(mfilename("fullpath"));
from = coreSource(root);
if from == ""
    fprintf("R package sources not found: src/core is used as it is.\n");
else
    copyChanged(from, fullfile(root, "src", "core"), coreFiles(), "src/core");
end
from = fullfile(fileparts(root), "reference", "data");
if ~isfolder(from)
    fprintf("Reference datasets not found: data/ is used as it is.\n");
else
    files = string({dir(fullfile(from, "*.csv")).name});
    copyChanged(from, fullfile(root, "data"), files, "data");
end
from = licenseSource(root);
if from == ""
    fprintf("License not found: LICENSE is used as it is.\n");
else
    [folder, name, ext] = fileparts(from);
    copyChanged(folder, root, string(name) + ext, "LICENSE");
end
% The logo, at the root of the repository and of the R package folder
if ~isfile(fullfile(fileparts(root), "logo_UComp.png"))
    fprintf("Logo not found: logo_UComp.png is used as it is.\n");
else
    copyChanged(fileparts(root), root, "logo_UComp.png", "logo_UComp.png");
end
end

function mexTask(~)
% Compile src/UComp_mex.cpp and the core into private/UComp_mex (with
% private/buildMex, the same function that compiles it on the first call
% when the toolbox has no MEX file for the platform)
root = fileparts(mfilename("fullpath"));
for f = coreFiles()
    if ~isfile(fullfile(root, "src", "core", f))
        error("UComp:build", "src/core/%s is missing: run buildtool sync", f);
    end
end
buildMex(root, armadilloInclude());
end

function testTask(~)
% Run the tests
root = fileparts(mfilename("fullpath"));
% (the folder is given as a suite: runtests(".../tests") would take it for
% the function tests of the package)
results = run(matlab.unittest.TestSuite.fromFolder(fullfile(root, "tests"), ...
    IncludeSubfolders = true));
disp(table(results));
assertSuccess(results);
end

function toolboxTask(~)
% Package UComp.mltbx
root = fileparts(mfilename("fullpath"));
addpath(fullfile(root, "packaging"));
package_toolbox(fullfile(root, "UComp.mltbx"), Armadillo = armadilloInclude());
end

% ---- helpers ---------------------------------------------------------------------
function copyChanged(from, to, files, label)
% Copy into the folder TO the files of the folder FROM that differ
if ~isfolder(to)
    mkdir(to);
end
changed = strings(0);
for f = files
    a = fullfile(from, f);
    b = fullfile(to, f);
    if ~isfile(a)
        error("UComp:build", "File %s not found in %s", f, from);
    end
    if ~isfile(b) || ~isequal(fileread(a), fileread(b))
        copyfile(a, b, "f");
        changed(end + 1) = f; %#ok<AGROW>
    end
end
if isempty(changed)
    fprintf("%s is up to date with %s\n", label, from);
else
    fprintf("Copied into %s: %s\n", label, strjoin(changed, ", "));
end
end

function files = coreFiles()
% Files of the R package's src/ that make up the core (not the Rcpp layer:
% UCompC.cpp and RcppExports.cpp)
files = ["ARMAmodel.h" "BSMmodel.h" "DJPTtools.h" "ETSmodel.h" "SSpace.h" ...
         "TETSmodel.h" "boxcox.h" "qnpp.h" "qnpp.cpp" "stats.h"];
end

function from = coreSource(root)
% src/ of the R package next to this folder, if there is one
from = "";
parent = fileparts(root);
for cand = [fullfile(parent, "src"), fullfile(parent, "R-package", "src")]
    if isfile(fullfile(cand, "UCompC.cpp"))
        from = cand;
        return
    end
end
end

function from = licenseSource(root)
% The license of the GitHub repository: github/LICENSE of the R package
% folder (UComp7) or LICENSE of the repository root
from = "";
parent = fileparts(root);
for cand = [fullfile(parent, "github", "LICENSE"), fullfile(parent, "LICENSE")]
    if isfile(cand)
        from = cand;
        return
    end
end
end

function inc = armadilloInclude()
% Folder with the header "armadillo"
inc = string(getenv("ARMADILLO_INCLUDE"));
if inc == ""
    [st, out] = system('Rscript -e "cat(system.file(''include'', package = ''RcppArmadillo''))"');
    if st == 0
        inc = string(strtrim(out));
    end
end
if inc == "" || ~isfile(fullfile(inc, "armadillo"))
    error("UComp:build", ...
        "Armadillo not found: set ARMADILLO_INCLUDE to the folder with the header ""armadillo""");
end
end
