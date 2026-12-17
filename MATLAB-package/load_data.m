function y = load_data(name)
%LOAD_DATA Datasets of UComp.
%   Y = load_data(NAME) returns the dataset NAME as a timetable with one
%   variable called NAME (the datasets of the R package are ts objects):
%
%     "airpas"   Airpassengers in Spain. Foreign arrivals by air in Spain in
%                thousands of passengers. Monthly data from 1969.
%                https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
%     "ch4"      Methane concentration at Cape Grim in Australia. Monthly
%                data from January 1992 to December 2019.
%                Source: CH4 data, https://www.csiro.au/en/research/natural-environment/atmosphere/Latest-greenhouse-gas-data
%     "gdp"      Spanish GDP. Quarterly real Spanish Gross Domestic Product.
%                Quarterly since 1995.
%                https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
%     "ipi"      Spanish Industrial Production Index. Monthly since 1975.
%                https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
%     "OECDgdp"  OECD GDP. Seasonally adjusted quarterly OECD real gross
%                domestic product. Quarterly data from 1962 to 2019.
%                https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
%     "sales"    Sales index for large retailers in Spain. Sales index for
%                food of large retailers in Spain. Monthly data from January
%                1995 to December 2019.
%                https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
%     "USgdp"    US GDP. Seasonally adjusted quarterly US real gross domestic
%                product. Quarterly data from 1962 to 2019.
%                Source: USgdp, https://www.nber.org/
%
%   The dates are the first day of each period.
%
%   Examples:
%     y = load_data("airpas");
%     m1 = ETS(y);
%     plot(y.Time, y.airpas)
%
%   See also ETS, UC, TETS.
arguments
    name (1, 1) string {mustBeMember(name, ...
        ["airpas" "ch4" "gdp" "ipi" "OECDgdp" "sales" "USgdp"])}
end
file = fullfile(fileparts(mfilename("fullpath")), "data", name + ".csv");
opts = detectImportOptions(file, TextType = "string");
opts = setvartype(opts, "date", "datetime");
opts = setvaropts(opts, "date", InputFormat = "yyyy-MM-dd");
opts = setvartype(opts, name, "double");
t = readtable(file, opts);
dates = t.date;
if numel(dates) > 1 && calmonths(between(dates(1), dates(2), "months")) == 3
    dates.Format = "yyyy-QQQ";
else
    dates.Format = "MMM yyyy";
end
y = timetable(dates, t.(name), VariableNames = name);
y.Properties.DimensionNames{1} = 'Time';
end
