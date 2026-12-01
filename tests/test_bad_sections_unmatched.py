import pandas as pd
import pytest

from DeepSlice.coord_post_processing import spacing_and_indexing as si


def _df(n=4, nr=True):
    d = pd.DataFrame(
        {
            "Filenames": [f"a_s{i}.png" for i in range(n)],
            "ox": 0.0, "oy": [100.0 + i for i in range(n)], "oz": 0.0,
            "ux": 456.0, "uy": 0.0, "uz": 0.0,
            "vx": 0.0, "vy": 0.0, "vz": -320.0,
        }
    )
    if nr:
        d["nr"] = range(1, n + 1)
    return d


def test_unmatched_identifier_is_reported():
    d = _df()
    with pytest.raises(ValueError, match="zzz"):
        si.set_bad_sections_util(d, ["a_s1.png", "zzz"])
    assert "bad_section" not in d.columns


def test_matching_identifiers_still_work():
    out = si.set_bad_sections_util(_df(), ["a_s1.png"])
    assert out.bad_section.tolist() == [False, True, False, False]


def test_auto_without_section_numbers_is_a_clear_error():
    with pytest.raises(ValueError, match="section numbers"):
        si.set_bad_sections_util(_df(nr=False), [], auto=True)
