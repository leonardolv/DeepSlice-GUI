"""propagate_angles must ignore unaligned sections (NaN anchoring).

A partially aligned QuickNII/QUINT file loads its unaligned sections with NaN
vectors. Before the fix, "mean" propagation averaged those NaNs into the mean
angle and then wrote NaN over every section (the whole series lost its
alignment), "weighted_mean" raised "cannot convert float NaN to integer", and
DSModel.propagate_angles reported non-convergence because NaN != NaN.
"""

import numpy as np
import pandas as pd
import pytest

from DeepSlice.coord_post_processing.angle_methods import propagate_angles

COLS = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]


def _series(unaligned_rows=(2,)):
    rows = []
    for i in range(6):
        rows.append(
            dict(
                Filenames=f"s_{i + 1:03d}.png",
                nr=i + 1,
                ox=100 + 2 * i,
                oy=200 + 10 * i,
                oz=300,
                ux=-450,
                uy=5,
                uz=3,
                vx=2,
                vy=-4,
                vz=-300,
            )
        )
    df = pd.DataFrame(rows)
    for row in unaligned_rows:
        df.loc[row, COLS] = np.nan
    return df


@pytest.mark.parametrize("method", ["mean", "weighted_mean"])
def test_unaligned_section_does_not_wipe_the_series(method):
    out = propagate_angles(_series(), method, "mouse")
    aligned = out.drop(index=2)
    assert np.isfinite(aligned[COLS].to_numpy(dtype=float)).all()
    # The unaligned section stays unaligned rather than being invented.
    assert out.loc[2, COLS].isna().all()


@pytest.mark.parametrize("method", ["mean", "weighted_mean"])
def test_angles_match_the_fit_without_the_unaligned_section(method):
    with_gap = propagate_angles(_series(), method, "mouse")
    reference = propagate_angles(_series(unaligned_rows=()).drop(index=2), method, "mouse")
    np.testing.assert_allclose(
        with_gap.drop(index=2)[COLS].to_numpy(dtype=float),
        reference[COLS].to_numpy(dtype=float),
    )


def test_all_unaligned_raises_clear_error():
    with pytest.raises(ValueError, match="no usable sections"):
        propagate_angles(_series(unaligned_rows=range(6)), "mean", "mouse")


def test_dsmodel_converges_with_an_unaligned_section():
    from DeepSlice.main import DSModel

    obj = object.__new__(DSModel)
    obj.predictions = _series()
    obj.species = "mouse"
    obj._log = lambda *a, **k: None
    assert obj.propagate_angles(method="mean") is True
    assert np.isfinite(obj.predictions.drop(index=2)[COLS].to_numpy(dtype=float)).all()
