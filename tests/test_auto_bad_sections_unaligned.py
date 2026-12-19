import numpy as np

from DeepSlice.coord_post_processing.spacing_and_indexing import (
    set_bad_sections_util,
)
from tests.test_auto_bad_sections_noise_floor import _coronal_series


def _with_unaligned(depths, unaligned):
    df = _coronal_series(depths)
    cols = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]
    df.loc[unaligned, cols] = np.nan
    return df


def test_unaligned_sections_do_not_break_auto_detection():
    depths = 100 + 10.0 * np.arange(1, 13)
    depths[8] += 80.0
    df = _with_unaligned(depths, [2, 3])
    out = set_bad_sections_util(df, [], auto=True)
    assert bool(out["bad_section"].iloc[8])
    # unaligned sections cannot be judged, so they are not flagged
    assert not out["bad_section"].iloc[[2, 3]].any()
    assert out["bad_section"].sum() <= 2


def test_linear_series_with_unaligned_flags_nothing():
    df = _with_unaligned(100 + 10.0 * np.arange(1, 13), [0, 5])
    out = set_bad_sections_util(df, [], auto=True)
    assert not out["bad_section"].any()
