import json

import numpy as np
import pandas as pd

from DeepSlice.read_and_write import QuickNII_functions as q

COLS = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]


def _frame():
    df = pd.DataFrame({"Filenames": ["a", "b"], "height": [10, 10], "width": [5, 5]})
    df[COLS] = [[1.0] * 9, [np.nan] * 9]
    return df


def _strict(token):
    raise AssertionError(f"non-standard JSON token {token}")


def test_unaligned_section_writes_valid_json(tmp_path):
    base = str(tmp_path / "out")
    q.write_QUINT_JSON(_frame(), base, "v", "t")
    with open(base + ".json") as f:
        data = json.load(f, parse_constant=_strict)
    assert "anchoring" not in data["slices"][1]
    assert len(data["slices"][0]["anchoring"]) == 9


def test_roundtrip_keeps_unaligned_as_nan(tmp_path):
    base = str(tmp_path / "out")
    q.write_QUINT_JSON(_frame(), base, "v", "t")
    df, _ = q.read_QUINT_JSON(base + ".json")
    assert df.loc[0, COLS].notna().all()
    assert df.loc[1, COLS].isna().all()
