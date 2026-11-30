"""Exporting QUINT JSON must not add a fabricated ``nr`` column to the caller's frame."""
import json

import pandas as pd

from DeepSlice.read_and_write import QuickNII_functions as q


def _df():
    cols = {k: [1.0, 2.0] for k in ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]}
    return pd.DataFrame({"Filenames": ["a", "b"], **cols, "height": [5, 5], "width": [6, 6]})


def test_export_leaves_input_frame_unchanged(tmp_path):
    df = _df()
    q.write_QUINT_JSON(df, str(tmp_path / "out"), "x", "t")
    assert "nr" not in df.columns


def test_export_still_numbers_sections(tmp_path):
    q.write_QUINT_JSON(_df(), str(tmp_path / "out"), "x", "t")
    data = json.loads((tmp_path / "out.json").read_text())
    assert [s["nr"] for s in data["slices"]] == [1, 2]
