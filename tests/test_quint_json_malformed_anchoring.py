"""Null/short anchoring and slice-less files must load as unaligned/empty, not crash."""
import json

import numpy as np
import pytest

from DeepSlice.read_and_write.QuickNII_functions import (
    read_QUINT_JSON,
    read_QuickNII_XML,
    write_QUINT_JSON,
    write_QuickNII_XML,
)


def _write(tmp_path, slices):
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"target": "x", "slices": slices}))
    return str(path)


@pytest.mark.parametrize("bad", [None, [], [1, 2], "oops"])
def test_bad_anchoring_is_unaligned(tmp_path, bad):
    good = [1.0] * 9
    df, _ = read_QUINT_JSON(
        _write(tmp_path, [{"filename": "a", "anchoring": bad, "nr": 1},
                          {"filename": "b", "anchoring": good, "nr": 2}])
    )
    assert np.isnan(df.loc[0, "ox"]) and df.loc[1, "ox"] == 1.0
    write_QuickNII_XML(df, str(tmp_path / "o"), "x")
    write_QUINT_JSON(df, str(tmp_path / "o"), "x", "t")


def test_empty_slices_and_empty_xml(tmp_path):
    df, _ = read_QUINT_JSON(_write(tmp_path, []))
    assert len(df) == 0
    xml = tmp_path / "e.xml"
    xml.write_text('<series first="1" last="1" name="x" aligner="y"></series>')
    assert len(read_QuickNII_XML(str(xml))) == 0
