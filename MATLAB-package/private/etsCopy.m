function to = etsCopy(to, from)
%ETSCOPY Copy every property of an ETS object into another (ETS or TETS).
%   TO = etsCopy(TO, FROM) gives the object TO (usually an empty TETS) the
%   values of all the properties of the ETS object FROM. It changes the class
%   of an object, as structure(out, class = "TETS") in R.
for p = string(properties("ETS"))'
    to.(p) = from.(p);
end
end
