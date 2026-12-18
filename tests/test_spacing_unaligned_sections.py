"""Index ordering and spacing must ignore unaligned sections (NaN anchoring).

A partially aligned QuickNII/QUINT file loads its unaligned sections with NaN
vectors. Before the fix, ``space_according_to_index`` raised "cannot convert
float NaN to integer", and ``enforce_section_ordering`` sorted the NaN depth
last, moving the unaligned section's NaN ``oy`` onto an aligned section (and
the direction of indexing came out wrong because the NaN made it undecidable).
"""

import numpy as np
import pandas as pd
import pytest

from DeepSlice.coord_post_processing.spacing_and_indexing import (
    enforce_section_ordering,
    space_according_to_index,
)

COLS = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]
UNALIGNED = 2


def _series(unaligned_rows=(UNALIGNED,), bad_rows=()):
    rows = []
    for i in range(6):
        jitter = 3 if i % 2 else -3
        rows.append(
            dict(
                Filenames=f"s_{i + 1:03d}.png",
                nr=i + 1,
                ox=100 + 2 * i,
                oy=200 + 10 * i + jitter,
                oz=300,
                ux=-450,
                uy=5,
                uz=3,
                vx=2,
                vy=-4,
                vz=-300,
                bad_section=i in bad_rows,
            )
        )
    df = pd.DataFrame(rows)
    for row in unaligned_rows:
        df.loc[row, COLS] = np.nan
    return df


def test_ordering_keeps_the_unaligned_section_in_place():
    out = enforce_section_ordering(_series())
    assert np.isnan(out.loc[UNALIGNED, "oy"])
    aligned = out.drop(index=UNALIGNED)
    assert np.isfinite(aligned["oy"]).all()
    # The aligned sections keep their own depths, reordered by index.
    assert sorted(aligned["oy"]) == sorted(_series().drop(index=UNALIGNED)["oy"])


def test_ordering_matches_the_series_without_the_unaligned_section():
    with_gap = enforce_section_ordering(_series()).drop(index=UNALIGNED)
    reference = enforce_section_ordering(_series(unaligned_rows=()).drop(index=UNALIGNED))
    np.testing.assert_allclose(with_gap["oy"].to_numpy(), reference["oy"].to_numpy())


def test_ordering_with_a_bad_and_an_unaligned_section():
    out = enforce_section_ordering(_series(bad_rows=(4,)))
    original = _series(bad_rows=(4,))
    assert np.isnan(out.loc[UNALIGNED, "oy"])
    assert out.loc[4, "oy"] == original.loc[4, "oy"]


@pytest.mark.parametrize("thickness", [None, 250])
def test_spacing_ignores_the_unaligned_section(thickness):
    out = space_according_to_index(
        _series(), section_thickness=thickness, voxel_size=25
    )
    assert out.loc[UNALIGNED, COLS].isna().all()
    assert np.isfinite(out.drop(index=UNALIGNED)[COLS].to_numpy(dtype=float)).all()


@pytest.mark.parametrize("thickness", [None, 250])
def test_spacing_matches_the_fit_without_the_unaligned_section(thickness):
    with_gap = space_according_to_index(
        _series(), section_thickness=thickness, voxel_size=25
    ).drop(index=UNALIGNED)
    reference = space_according_to_index(
        _series(unaligned_rows=()).drop(index=UNALIGNED).reset_index(drop=True),
        section_thickness=thickness,
        voxel_size=25,
    )
    np.testing.assert_allclose(
        with_gap["oy"].to_numpy(dtype=float), reference["oy"].to_numpy(dtype=float)
    )


def test_fewer_than_two_aligned_sections_is_a_clear_error():
    df = _series(unaligned_rows=(0, 1, 2, 3, 4))
    with pytest.raises(ValueError, match="two aligned sections"):
        space_according_to_index(df, voxel_size=25)
