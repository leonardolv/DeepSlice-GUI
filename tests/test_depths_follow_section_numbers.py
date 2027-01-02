"""Filled and distributed depths must leave room for sections that are missing."""
import numpy as np
import pytest

from DeepSlice.coord_post_processing.depth_estimation import calculate_brain_center_depths
from DeepSlice.gui.state import DeepSliceAppState
from test_unsaved_session_guard import (  # noqa: F401  (fixtures)
    _predictions,
    app,
    prompts,
    window,
)

NUMBERS = [1, 2, 10, 11, 12, 20]
COORDINATES = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]


def _series(numbers=NUMBERS):
    """A brain cut at 4 voxels per section number, tilted so center depth differs from oy."""
    frame = _predictions(len(numbers))
    frame["nr"] = numbers
    frame["uy"], frame["vy"] = 12.0, -7.0
    frame["oy"] = 420.0 - 4.0 * np.asarray(numbers, dtype=float)
    return frame


def _depths(frame):
    return np.asarray(calculate_brain_center_depths(frame), dtype=float)


def _show(win, frame):
    # The window starts with the saved default species, which may be rat.
    win.state.species = "mouse"
    win.state.predictions = frame
    win.state.is_dirty = False
    win._refresh_all_views()
    win.stack.setCurrentIndex(3)


def test_interpolate_button_restores_the_true_depth(window):
    frame = _series()
    truth = _depths(frame)
    frame["bad_section"] = [False, True, False, True, False, False]
    frame.loc[[1, 3], "oy"] += [50.0, -35.0]
    wrong = _depths(frame)
    _show(window, frame)

    window.interpolate_bad_depth_button.click()

    np.testing.assert_allclose(_depths(window.state.predictions), truth, atol=1e-9)
    window.undo_button.click()
    np.testing.assert_allclose(_depths(window.state.predictions), wrong, atol=1e-9)


def test_distribute_button_leaves_room_for_missing_sections(window):
    frame = _series()
    original = _depths(frame)
    _show(window, frame)
    targets = {1: 400.0, 4: 340.0}
    for row, depth in targets.items():
        window.slice_flag_list.setCurrentRow(row)
        window.anchor_depth_spin.setValue(depth)
        window.set_anchor_button.click()

    window.apply_anchor_interpolation_button.click()

    got = _depths(window.state.predictions)
    np.testing.assert_allclose(got[1:5], np.interp(NUMBERS[1:5], [2, 12], [400.0, 340.0]), atol=1e-9)
    # Outside the anchors the sections move with the nearest one.
    assert got[0] - original[0] == pytest.approx(400.0 - original[1])
    assert got[5] - original[5] == pytest.approx(340.0 - original[4])


@pytest.mark.parametrize("numbers", [[1, 2, 3, 4, 5, 6], [5, 11, 17, 23, 29, 35]])
def test_even_series_gives_the_same_result_as_row_order(numbers):
    results = []
    for drop_numbers in (False, True):
        frame = _series(numbers)
        frame["bad_section"] = [False, True, True, False, False, False]
        frame.loc[[1, 2], "oy"] += 40.0
        state = DeepSliceAppState()
        state.predictions = frame.drop(columns="nr") if drop_numbers else frame
        assert state.interpolate_bad_section_depths() == 2
        state.distribute_between_anchors({0: 410.0, 5: 300.0})
        results.append(_depths(state.predictions))
    np.testing.assert_allclose(results[0], results[1], atol=1e-9)


def test_rows_out_of_section_order_use_their_nearest_numbers():
    frame = _series()
    truth = _depths(frame)
    frame["bad_section"] = [False, False, True, False, False, False]
    frame.loc[2, "oy"] += 60.0
    shuffle = [4, 2, 0, 5, 1, 3]
    state = DeepSliceAppState()
    state.predictions = frame.iloc[shuffle].reset_index(drop=True)
    assert state.interpolate_bad_section_depths() == 1
    np.testing.assert_allclose(_depths(state.predictions), truth[shuffle], atol=1e-9)


def test_equal_section_numbers_use_the_middle():
    frame = _series([1, 5, 5, 5, 9, 10])
    frame["oy"] = [400.0, 390.0, 0.0, 380.0, 370.0, 360.0]
    frame["bad_section"] = [False, False, True, False, False, False]
    state = DeepSliceAppState()
    state.predictions = frame
    assert state.interpolate_bad_section_depths() == 1
    assert state.predictions.loc[2, "oy"] == pytest.approx(385.0)


def test_unaligned_neighbor_does_not_erase_a_flagged_section():
    frame = _series()
    truth = _depths(frame)
    frame["bad_section"] = [False, True, False, False, False, True]
    frame.loc[1, "oy"] += 50.0
    frame.loc[2, COORDINATES] = np.nan
    state = DeepSliceAppState()
    state.predictions = frame
    assert state.interpolate_bad_section_depths() == 1
    got = _depths(state.predictions)
    assert got[1] == pytest.approx(truth[1])
    assert np.isnan(got[2])


def test_refused_anchor_change_keeps_the_session_as_it_was():
    frame = _series()
    frame.loc[3, COORDINATES] = np.nan
    state = DeepSliceAppState()
    state.predictions = frame
    before = frame.copy()
    with pytest.raises(ValueError):
        state.distribute_between_anchors({0: 400.0, 5: 300.0})
    assert state.predictions.equals(before)
    assert not state.is_dirty and not state.undo_stack
