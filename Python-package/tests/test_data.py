"""load_data against the datasets of the R package (reference/data.json)."""

import numpy as np
import pandas as pd
import pytest
from conftest import ref

from UComp import UCompError, load_data

NAMES = ["airpas", "ch4", "gdp", "ipi", "OECDgdp", "sales", "USgdp"]


@pytest.mark.parametrize("name", NAMES)
def test_dataset(name):
    r = ref("data")[name]
    y = load_data(name)
    assert isinstance(y, pd.Series) and y.name == name
    assert isinstance(y.index, pd.PeriodIndex)
    # exact values
    np.testing.assert_array_equal(y.to_numpy(), r["y"])
    # start and frequency of the ts
    freq = int(r["frequency"][0])
    start = r["start"]
    assert {12: "M", 4: "Q"}[freq] == y.index.freqstr[0]
    assert y.index[0] == pd.Period(year=int(start[0]), month=int((start[1] - 1) * 12 / freq + 1),
                                   freq=y.index.freq)


def test_unknown():
    with pytest.raises(UCompError, match="Unknown dataset"):
        load_data("AirPassengers")
