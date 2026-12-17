function file = buildMex(root, armadillo, quiet)
%BUILDMEX Compile the MEX gateway and the C++ core into private/UComp_mex.
%   F = buildMex(ROOT, ARMADILLO) compiles ROOT/src/UComp_mex.cpp and
%   ROOT/src/core/qnpp.cpp with C++17 (with MSVC, also /bigobj; on Linux,
%   with the C++ library linked statically), with the
%   include folders ROOT/src/compat (first: its RcppArmadillo.h), ARMADILLO
%   (the folder with the header "armadillo") and ROOT/src/core, linked to the
%   LAPACK and BLAS of MATLAB, and returns the path of the MEX file,
%   ROOT/private/UComp_mex.<mexext>.
%   F = buildMex(ROOT, ARMADILLO, true) compiles without the messages of mex.
%
%   Used by buildtool mex (buildfile.m) and, when there is no MEX file for the
%   platform or it cannot be loaded, by ucompMex on the first call.
if nargin < 3
    quiet = false;
end
src = fullfile(root, "src");
for f = [fullfile(src, "UComp_mex.cpp"), fullfile(src, "compat", "RcppArmadillo.h"), ...
         fullfile(src, "core", "qnpp.cpp"), fullfile(armadillo, "armadillo")]
    if ~isfile(f)
        error("UComp:build", "%s not found", f);
    end
end
inc = ["-I" + fullfile(src, "compat"), ...      % first: its RcppArmadillo.h
       "-I" + armadillo, ...
       "-I" + fullfile(src, "core")];
libs = strings(1, 0);
if ispc
    % (_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR: compiled with Visual Studio 2022
    % 17.10 or later, std::mutex crashes with the older MSVCP140.dll that
    % MATLAB loads, as R2022b does: access violation in MSVCP140.dll)
    flags = ["COMPFLAGS=$COMPFLAGS /std:c++17 /bigobj", ...
             "-D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR"];
elseif ismac
    flags = "CXXFLAGS=$CXXFLAGS -std=c++17";
else
    % Linux: the C++ library linked statically, because MATLAB loads its own
    % libstdc++, older than the one of a recent g++ (with it, the MEX file
    % cannot be loaded: "version `GLIBCXX_3.4.xx' not found"). The options of
    % mex link with -lstdc++, which -static-libstdc++ does not replace, so
    % libstdc++.a goes as an input file, before them.
    flags = ["CXXFLAGS=$CXXFLAGS -std=c++17", ...
             "LDFLAGS=$LDFLAGS -static-libstdc++ -static-libgcc"];
    libs = staticLibstdcxx();
end
out = fullfile(root, "private");
if ~isfolder(out)
    mkdir(out);
end
args = [cellstr(flags), cellstr(inc), {fullfile(src, "UComp_mex.cpp"), ...
    fullfile(src, "core", "qnpp.cpp")}, cellstr(libs), {"-lmwlapack", "-lmwblas", ...
    "-outdir", out, "-output", "UComp_mex"}];
if quiet
    args{end + 1} = "-silent";
end
mex(args{:});
file = fullfile(out, "UComp_mex." + mexext);
end

function lib = staticLibstdcxx()
% Path of libstdc++.a of the C++ compiler of mex (none if it is not found)
lib = strings(1, 0);
cc = mex.getCompilerConfigurations("C++", "Selected");
if isempty(cc)
    return
end
[st, out] = system(sprintf('"%s" -print-file-name=libstdc++.a', cc(1).Details.CompilerExecutable));
out = strtrim(string(out));
if st == 0 && isfile(out)
    lib = out;
end
end
