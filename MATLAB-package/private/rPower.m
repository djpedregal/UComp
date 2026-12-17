function z = rPower(x, e)
%RPOWER x ^ e of R: NaN (not a complex number) for a negative x and a
%   non-integer e.
z = x .^ e;
if ~isreal(z)
    bad = imag(z) ~= 0;
    z = real(z);
    z(bad) = NaN;
end
end
