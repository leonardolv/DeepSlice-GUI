import numpy as np
import pandas as pd

from DeepSlice.read_and_write import QuickNII_functions as q

COLS = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]


def _frame(aligned):
    df = pd.DataFrame({"Filenames": ["a", "b"], "height": [10, 10], "width": [5, 5]})
    df[COLS] = [[1.0] * 9 if a else [np.nan] * 9 for a in aligned]
    return df


def test_unaligned_slice_has_no_anchoring_attribute(tmp_path):
    base = str(tmp_path / "o")
    q.write_QuickNII_XML(_frame([True, False]), base, "v")
    text = open(base + ".xml").read()
    assert "nan" not in text.lower()
    out = q.read_QuickNII_XML(base + ".xml")
    assert out.loc[0, COLS].notna().all()
    assert out.loc[1, COLS].isna().all()


def test_all_unaligned_roundtrips(tmp_path):
    base = str(tmp_path / "o")
    q.write_QuickNII_XML(_frame([False, False]), base, "v")
    out = q.read_QuickNII_XML(base + ".xml")
    assert list(out.Filenames) == ["a", "b"]
    assert out[COLS].isna().all().all()
