"""Exporters must not crash when the predictions frame has no height/width."""
import json

import numpy as np
import pandas as pd

from DeepSlice.read_and_write.QuickNII_functions import (
    read_QUINT_JSON,
    read_QuickNII_XML,
    write_QUINT_JSON,
    write_QuickNII_XML,
)

_VEC = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]


def _frame():
    data = {"Filenames": ["a.png", "b.png"], "nr": [1, 2]}
    data.update({k: [1.0, 2.0] for k in _VEC})
    return pd.DataFrame(data)


def test_quint_json_without_size_columns(tmp_path):
    base = str(tmp_path / "out")
    write_QUINT_JSON(_frame(), base, "DeepSlice", "vol")
    with open(base + ".json", encoding="utf-8") as fh:
        slices = json.load(fh)["slices"]
    assert all("height" not in s and "width" not in s for s in slices)
    df, target = read_QUINT_JSON(base + ".json")
    assert target == "vol" and list(df.Filenames) == ["a.png", "b.png"]


def test_quicknii_xml_without_size_columns(tmp_path):
    base = str(tmp_path / "out")
    write_QuickNII_XML(_frame(), base, "DeepSlice")
    df = read_QuickNII_XML(base + ".xml")
    assert list(df.Filenames) == ["a.png", "b.png"]
    assert not np.isnan(df.ox.values).any()
