function file = package_toolbox(file, options)
%PACKAGE_TOOLBOX Package UComp for MATLAB as a toolbox file (.mltbx).
%   F = package_toolbox() writes UComp.mltbx in the root of the MATLAB
%   version and returns its path.
%   F = package_toolbox(FILE) writes it in FILE.
%   F = package_toolbox(..., Armadillo=FOLDER) takes the Armadillo headers
%   from FOLDER, the include folder of an official Armadillo release (with
%   LICENSE.txt and NOTICE.txt in the folder above). By default, the
%   environment variable ARMADILLO_INCLUDE.
%   F = package_toolbox(..., RequireAllPlatforms=true) stops with an error if
%   a MEX file for Windows, Linux or macOS (Apple silicon) is missing from
%   private/ (GitHub Actions gathers the three there before packaging).
%   Without it, a missing MEX file gives a warning: there, the MEX file will be
%   compiled on the first call (private/ucompMex), which needs a compiler.
%
%   The toolbox has the functions, the classes, private/ (with the MEX
%   files), data/, Contents.m, README.md, LICENSE, logo_UComp.png and, so
%   that the MEX file can be compiled where there is none (Intel Macs, for
%   example) or the one there cannot be loaded, the C++ sources (src/: the
%   gateway, the compatibility header, the core) and the Armadillo headers
%   with their license (src/armadillo, copied for packaging and removed
%   afterwards). Not the tests, the build files nor this folder. Its version
%   is the one in the second line of Contents.m, and its identifier is fixed,
%   so that a new version replaces the installed one. It declares all the
%   platforms as supported.
%
%   Needs MATLAB R2023a or later (matlab.addons.toolbox.ToolboxOptions).
%
%   See also buildfile.
arguments
    file (1, 1) string = fullfile(fileparts(fileparts(mfilename("fullpath"))), "UComp.mltbx")
    options.Armadillo (1, 1) string = getenv("ARMADILLO_INCLUDE")
    options.RequireAllPlatforms (1, 1) logical = false
end
root = fileparts(fileparts(mfilename("fullpath")));
% MEX files of each platform
mexFiles = ["mexw64", "mexa64", "mexmaca64"];
platform = ["Windows", "Linux", "macOS (Apple silicon)"];
has = arrayfun(@(e) isfile(fullfile(root, "private", "UComp_mex." + e)), mexFiles);
if ~all(has)
    msg = "MEX file missing for " + strjoin(platform(~has), ", ") + ...
        " (private/UComp_mex." + strjoin(mexFiles(~has), ", ") + ")";
    if options.RequireAllPlatforms
        error("UComp:package", "%s", msg);
    end
    warning("UComp:package", "%s: it will be compiled there on the first call", msg);
end
% Armadillo headers, with their license, into src/armadillo while packaging
arma = fullfile(root, "src", "armadillo");
if isfolder(arma)
    error("UComp:package", "%s already exists: remove it", arma);
end
copyArmadillo(options.Armadillo, arma);
cleanup = onCleanup(@() rmdir(arma, "s"));
% Files of the toolbox
files = [dirFiles(root, "*.m"); dirFiles(fullfile(root, "private"), "*.m"); ...
    dirFiles(fullfile(root, "data"), "*.csv"); ...
    fullfile(root, "private", "UComp_mex." + mexFiles(has)'); ...
    fullfile(root, "src", "UComp_mex.cpp"); dirFiles(fullfile(root, "src", "compat"), "*"); ...
    dirFiles(fullfile(root, "src", "core"), "*"); ...
    dirFiles(arma, "**/*")];
files = files(~ismember(baseName(files), ["buildfile.m", "run_tests.m"]));
for f = ["README.md", "LICENSE", "logo_UComp.png"]
    if ~isfile(fullfile(root, f))
        error("UComp:package", "%s not found: run buildtool sync", f);
    end
    files(end + 1) = fullfile(root, f); %#ok<AGROW>
end
% Options
opts = matlab.addons.toolbox.ToolboxOptions(root, "1c6cf8cd-4dd3-43b1-9815-8b73a29af412");
opts.ToolboxFiles = cellstr(files);
opts.ToolboxMatlabPath = {root};
opts.ToolboxName = "UComp";
opts.ToolboxVersion = contentsVersion(root);
opts.Summary = "Automatic UC, ETS and TETS time series models";
opts.Description = "UComp identifies, estimates and forecasts univariate time " + ...
    "series models automatically: Unobserved Components (UC) models, " + ...
    "ExponenTial Smoothing (ETS) models and Tobit ETS (TETS) models for " + ...
    "censored series. It searches among many candidate models, picks the best " + ...
    "one by an information criterion, estimates it by maximum likelihood and " + ...
    "returns forecasts with their uncertainty, the estimated components and " + ...
    "diagnostics. It also has Box-Cox transformations, forecast accuracy " + ...
    "measures, rolling-origin forecast evaluation and diagnostic tests. The C++ " + ...
    "core is the one of the R package UComp, with the same functions, " + ...
    "arguments and results. No other toolbox is needed.";
opts.AuthorName = "Diego J. Pedregal";
opts.AuthorCompany = "Universidad de Castilla-La Mancha";
opts.MinimumMatlabRelease = "R2022b";
opts.ToolboxImageFile = fullfile(root, "logo_UComp.png");
% Platforms: all (where there is no MEX file, as on Intel Macs, it is
% compiled on the first call; MATLAB Online runs Linux)
p = opts.SupportedPlatforms;
for f = string(fieldnames(p))'
    p.(f) = true;
end
opts.SupportedPlatforms = p;
opts.OutputFile = fullfile(file);    % (Windows: no forward slashes)
matlab.addons.toolbox.packageToolbox(opts);
fprintf("Toolbox %s written in %s\n", opts.ToolboxVersion, file);
end

function copyArmadillo(inc, to)
% Copy the Armadillo headers of the include folder INC (the header
% "armadillo" and armadillo_bits/) into TO/include, and the license and
% notice of the release (in the folder above INC) into TO
if inc == "" || ~isfile(fullfile(inc, "armadillo"))
    error("UComp:package", "Armadillo not found: give Armadillo= or set ARMADILLO_INCLUDE " + ...
        "to the include folder of an official Armadillo release");
end
release = fileparts(fileparts(fullfile(inc, "armadillo")));
for f = ["LICENSE.txt", "NOTICE.txt"]
    if ~isfile(fullfile(release, f))
        error("UComp:package", "%s of Armadillo not found in %s: use the include folder " + ...
            "of an official Armadillo release", f, release);
    end
end
mkdir(fullfile(to, "include"));
copyfile(fullfile(inc, "armadillo"), fullfile(to, "include"));
copyfile(fullfile(inc, "armadillo_bits"), fullfile(to, "include", "armadillo_bits"));
copyfile(fullfile(release, "LICENSE.txt"), to);
copyfile(fullfile(release, "NOTICE.txt"), to);
end

function files = dirFiles(folder, pattern)
% Full paths of the files of FOLDER that match PATTERN
d = dir(fullfile(folder, pattern));
d = d(~[d.isdir]);
files = string(fullfile({d.folder}, {d.name}))';
end

function names = baseName(files)
[~, n, e] = fileparts(files);
names = n + e;
end

function v = contentsVersion(root)
% Version in the second line of Contents.m ("% Version 7.0.0 (R2022b) ...")
lines = splitlines(string(fileread(fullfile(root, "Contents.m"))));
tok = regexp(lines(2), "^% Version (\S+)", "tokens", "once");
if isempty(tok)
    error("UComp:package", "No version in the second line of Contents.m");
end
v = tok(1);
end
