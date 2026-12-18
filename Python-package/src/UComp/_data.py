"""Datasets of the R package (data/*.rda), as CSV files in UComp/data."""

from importlib import resources

import pandas as pd

from ._errors import UCompError

# pandas 2 reads some decimals of a CSV one bit off with its default parser;
# "round_trip" reads them exactly (pandas 3 does by default and deprecates it)
CSV_EXACT = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}

_DATASETS = ("airpas", "ch4", "gdp", "ipi", "OECDgdp", "sales", "USgdp")


def load_data(name):
    """Datasets of UComp.

    Returns the dataset ``name`` as a ``pandas.Series`` with a
    ``PeriodIndex`` (the datasets of the R package are ``ts`` objects),
    called ``name``:

    - ``"airpas"``: Airpassengers in Spain. Foreign arrivals by air in Spain
      in thousands of passengers. Monthly data from 1969.
      https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
    - ``"ch4"``: Methane concentration at Cape Grim in Australia. Monthly
      data from January 1992 to December 2019. Source: CH4 data,
      https://www.csiro.au/en/research/natural-environment/atmosphere/Latest-greenhouse-gas-data
    - ``"gdp"``: Spanish GDP. Quarterly real Spanish Gross Domestic Product.
      Quarterly since 1995.
      https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
    - ``"ipi"``: Spanish Industrial Production Index. Monthly since 1975.
      https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
    - ``"OECDgdp"``: OECD GDP. Seasonally adjusted quarterly OECD real gross
      domestic product. Quarterly data from 1962 to 2019.
      https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
    - ``"sales"``: Sales index for large retailers in Spain. Sales index for
      food of large retailers in Spain. Monthly data from January 1995 to
      December 2019.
      https://portal.mineco.gob.es/es-es/economiayempresa/EconomiaInformesMacro/Paginas/bdsice.aspx
    - ``"USgdp"``: US GDP. Seasonally adjusted quarterly US real gross
      domestic product. Quarterly data from 1962 to 2019. Source: USgdp,
      https://www.nber.org/

    Parameters
    ----------
    name : str
        one of the names above.

    Returns
    -------
    pandas.Series

    See Also
    --------
    ETS

    Examples
    --------
    >>> from UComp import ETS, load_data
    >>> y = load_data("airpas")
    >>> m1 = ETS(y)
    """
    if name not in _DATASETS:
        raise UCompError("Unknown dataset '%s'. Available: %s" % (name, ", ".join(_DATASETS)))
    with resources.files("UComp").joinpath("data", name + ".csv").open("r") as fh:
        t = pd.read_csv(fh, **CSV_EXACT)
    dates = pd.DatetimeIndex(pd.to_datetime(t["date"], format="%Y-%m-%d"))
    months = (dates[1].year - dates[0].year) * 12 + dates[1].month - dates[0].month
    index = dates.to_period({1: "M", 3: "Q", 12: "Y"}[months])
    return pd.Series(t[name].to_numpy(dtype=float), index=index, name=name)
