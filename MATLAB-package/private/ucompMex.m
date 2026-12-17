function varargout = ucompMex(varargin)
%UCOMPMEX Call the MEX file of the C++ core, compiling it first if needed.
%   OUTPUT = ucompMex(ARGS...) is OUTPUT = UComp_mex(ARGS...).
%
%   The toolbox file has the MEX file for Windows, Linux and macOS on Apple
%   silicon. If there is none for this platform in private/ (an Intel Mac, for
%   example), or the one there cannot be loaded, it is compiled once from the
%   sources the toolbox file carries in src/ (the gateway, the core and the
%   Armadillo headers) and the call goes on. This needs a C++17 compiler set
%   up for MATLAB (mex -setup C++). From the sources of the repository,
%   without src/armadillo, the Armadillo headers are taken from the
%   environment variable ARMADILLO_INCLUDE.
%   It is compiled at most once per session: if the MEX file compiled here
%   cannot be loaded either, the error says so.
persistent checked compiled
if isempty(checked)
    compiled = false;
    if ~isfile(fullfile(fileparts(mfilename("fullpath")), "UComp_mex." + mexext))
        compileMex("there is no MEX file for this platform (" + mexext + ")");
        compiled = true;
    end
    checked = true;
end
try
    [varargout{1:nargout}] = UComp_mex(varargin{:});
catch err
    if err.identifier ~= "MATLAB:mex:ErrInvalidMEXFile"
        rethrow(err);
    end
    if compiled
        error("UComp:mex", "The MEX file of UComp, compiled on this computer, cannot be " + ...
            "loaded either:\n%s", err.message);
    end
    compiled = true;
    compileMex("the MEX file cannot be loaded on this computer (" + err.message + ")");
    [varargout{1:nargout}] = UComp_mex(varargin{:});
end
end

function compileMex(reason)
% Compile private/UComp_mex.<mexext> from src/, with clear errors if it cannot
root = fileparts(fileparts(mfilename("fullpath")));
armadillo = fullfile(root, "src", "armadillo", "include");
if ~isfile(fullfile(armadillo, "armadillo"))
    armadillo = string(getenv("ARMADILLO_INCLUDE"));
end
if armadillo == "" || ~isfile(fullfile(armadillo, "armadillo")) || ...
        ~isfile(fullfile(root, "src", "UComp_mex.cpp"))
    error("UComp:mex", "UComp cannot run: %s, and the sources to compile it are not " + ...
        "here. Install UComp.mltbx, or compile it from the sources with buildtool mex " + ...
        "(see README.md).", reason);
end
fprintf("UComp: %s.\nCompiling it from the sources (only this time; it may take a minute)...\n", ...
    reason);
clear("UComp_mex");
try
    file = buildMex(root, armadillo, true);
catch err
    error("UComp:mex", "UComp could not compile its MEX file: it needs a C++17 compiler " + ...
        "set up for MATLAB (Xcode on macOS, g++ on Linux, Visual Studio on Windows). " + ...
        "Install one, run ""mex -setup C++"" and try again. The message of mex was:\n%s", ...
        err.message);
end
rehash;
fprintf("UComp: MEX file compiled in %s\n", file);
end
