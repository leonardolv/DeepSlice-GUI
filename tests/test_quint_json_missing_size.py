"""A QUINT JSON without height/width must load and re-export cleanly."""
import json
import xml.etree.ElementTree as ET

import numpy as np

from DeepSlice.read_and_write import QuickNII_functions as q


def _load(tmp_path):
    src = tmp_path / "in.json"
    src.write_text(
        json.dumps(
            {
                "target": "t",
                "slices": [
                    {"filename": "a_s1.png", "anchoring": [1.0] * 9, "nr": 1},
                    {"filename": "b_s2.png", "anchoring": [2.0] * 9, "nr": 2, "height": 20, "width": 30},
                ],
            }
        )
    )
    return q.read_QUINT_JSON(str(src))


def test_missing_size_is_nan_not_empty_list(tmp_path):
    df, _ = _load(tmp_path)
    assert np.isnan(df.height.iloc[0]) and np.isnan(df.width.iloc[0])
    assert df.height.iloc[1] == 20


def test_reexport_json_omits_missing_size(tmp_path):
    df, target = _load(tmp_path)
    q.write_QUINT_JSON(df, str(tmp_path / "o"), "DS", target)
    slices = json.loads((tmp_path / "o.json").read_text())["slices"]
    assert "height" not in slices[0] and "width" not in slices[0]
    assert slices[1]["height"] == 20


def test_reexport_xml_does_not_crash(tmp_path):
    df, _ = _load(tmp_path)
    q.write_QuickNII_XML(df, str(tmp_path / "o"), "DS")
    first = ET.parse(tmp_path / "o.xml").getroot()[0]
    assert "height" not in first.attrib
