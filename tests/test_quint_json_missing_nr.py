import json

from DeepSlice.read_and_write.QuickNII_functions import (
    read_QUINT_JSON,
    write_QuickNII_XML,
)


def test_missing_nr_falls_back_to_position(tmp_path):
    path = tmp_path / "in.json"
    path.write_text(
        json.dumps(
            {
                "target": "t",
                "slices": [
                    {"filename": "a.png", "nr": 7, "anchoring": list(range(1, 10))},
                    {"filename": "b.png"},
                ],
            }
        )
    )
    df, _ = read_QUINT_JSON(str(path))
    assert df.nr.tolist() == [7, 2]
    write_QuickNII_XML(df, str(tmp_path / "out"), "x")
    assert "[]" not in (tmp_path / "out.xml").read_text()
