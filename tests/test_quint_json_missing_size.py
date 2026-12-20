import json

import pandas as pd

from DeepSlice.read_and_write.QuickNII_functions import (
    read_QUINT_JSON,
    write_QUINT_JSON,
    write_QuickNII_XML,
)


def _sample(tmp_path):
    path = tmp_path / "in.json"
    path.write_text(
        json.dumps(
            {
                "target": "t",
                "slices": [
                    {"filename": "a_s001.png", "nr": 1, "anchoring": list(range(1, 10))},
                    {"filename": "a_s002.png"},
                ],
            }
        )
    )
    return read_QUINT_JSON(str(path))


def test_missing_size_and_nr_are_nan_not_lists(tmp_path):
    df, _ = _sample(tmp_path)
    assert df.height.isna().all() and df.width.isna().all()
    assert df.nr.tolist() == [1, 2]


def test_json_roundtrip_omits_missing_size(tmp_path):
    df, target = _sample(tmp_path)
    out = tmp_path / "out"
    write_QUINT_JSON(df, str(out), "x", target)
    data = json.loads((tmp_path / "out.json").read_text())
    for s in data["slices"]:
        assert "height" not in s and "width" not in s


def test_xml_export_does_not_crash_without_size(tmp_path):
    df, _ = _sample(tmp_path)
    out = tmp_path / "out"
    write_QuickNII_XML(df, str(out), "x")
    text = (tmp_path / "out.xml").read_text()
    assert "height" not in text and "[]" not in text
