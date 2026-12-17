function s = stop_text(s)
%STOP_TEXT The message of the optimizer, without the criterion it stopped by.
%   S = stop_text(S) replaces "Gradient convergence", "Function convergence"
%   and "Parameter convergence" in the strings S by "convergence", so that
%   they compare equal. The optimizer can stop at the same point by another
%   criterion with another compiler or BLAS (MATLAB R2022b and R2023b in
%   GitHub Actions, with the numbers of R): the message describes the path,
%   not the result. "No convergence!!" and "Maximum number of iterations
%   reached" are kept, and are still compared.
s = regexprep(string(s), "(Gradient|Function|Parameter) convergence", "convergence");
end
