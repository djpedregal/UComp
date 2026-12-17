function x = read_ref(file)
%READ_REF Read a reference result written in R by save_ref() (ref_json.R).
%   X = read_ref(FILE) decodes the JSON file FILE:
%     numbers      double arrays with R's dimensions (a vector of length n
%                  is n x 1), missing values NaN, infinite values +-Inf;
%                  logical when the R value was logical without NAs
%     strings      string arrays (missing values <missing>)
%     Date/POSIXct datetime (POSIXct in UTC; missing values NaT)
%     data.frame   table
%     named list   struct (fields from matlab.lang.makeValidName)
%     other list   column cell array
%     NULL         []
%   Names of vectors and dimnames are not attached: when a test needs them,
%   read them from jsondecode(fileread(FILE)).
%
%   See also EXPECT_REF.
x = decode_ref(jsondecode(fileread(file)));
end

function x = decode_ref(e)
switch e.type
    case "null"
        x = [];
    case "numeric"
        x = reshape(double(e.data), dims(e));
        x(pos(e, "na")) = NaN;
        x(pos(e, "posinf")) = Inf;
        x(pos(e, "neginf")) = -Inf;
        if e.class == "logical" && isempty(pos(e, "na"))
            x = logical(x);
        end
    case {"character", "date", "datetime"}
        s = reshape(string(e.data), dims(e));
        s(pos(e, "na")) = missing;
        switch e.type
            case "character"
                x = s;
            case "date"
                x = datetime(s, InputFormat = "yyyy-MM-dd");
            otherwise
                x = datetime(s, TimeZone = "UTC", ...
                    InputFormat = "yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'");
        end
    case "table"
        cols = items(e.columns);
        x = table(cols{:}, VariableNames = cellstr(string(e.names)));
    case "list"
        c = items(e.items);
        names = string(e.names);
        if ~isempty(c) && numel(names) == numel(c) && all(names ~= "")
            f = matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(names));
            x = struct();
            for i = 1:numel(c)
                x.(f(i)) = c{i};
            end
        else
            x = c(:);
        end
    otherwise
        error("read_ref:type", "Unknown type '%s'.", e.type);
end
end

function d = dims(e)
d = double(e.dim(:)');
if isscalar(d)
    d = [d 1];
end
end

function p = pos(e, field)
if isfield(e, field)
    p = double(e.(field));
else
    p = [];
end
end

function c = items(a)
% jsondecode gives a struct array when every element has the same fields
if isempty(a)
    c = {};
elseif isstruct(a)
    c = arrayfun(@decode_ref, a, UniformOutput = false);
else
    c = cellfun(@decode_ref, a, UniformOutput = false);
end
c = c(:);
end
