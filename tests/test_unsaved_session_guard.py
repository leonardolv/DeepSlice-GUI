"""Curated work must survive New Session, Load Session, Recent files and closing the window."""
import json
import os
import threading
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QCoreApplication, QSettings, Qt, QThreadPool
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from DeepSlice.gui import main_window as mw
from DeepSlice.gui.state import DeepSliceAppState


def _predictions(n=6):
    return pd.DataFrame(
        {
            "Filenames": [f"brain_s{i + 1:03d}.png" for i in range(n)],
            "nr": np.arange(1, n + 1),
            "ox": 460.0,
            "oy": [400.0 - 20.0 * i for i in range(n)],
            "oz": 320.0,
            "ux": -456.0,
            "uy": 0.0,
            "uz": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "vz": -320.0,
            "height": 320.0,
            "width": 456.0,
        }
    )


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def prompts(monkeypatch):
    """Run as an interactive user: answer each message box by its button text."""

    class Prompts:
        answers = []
        seen = []

    record = Prompts()
    record.answers, record.seen = [], []

    def fake_exec(box):
        labels = [button.text() for button in box.buttons()]
        record.seen.append((box.windowTitle(), box.text(), labels))
        answer = record.answers.pop(0) if record.answers else "Cancel"
        for button in box.buttons():
            if button.text() == answer:
                button.click()
                return 0
        raise AssertionError(f"No button {answer!r} in {box.windowTitle()!r}: {labels}")

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    return record


@pytest.fixture()
def window(app, prompts, monkeypatch, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    # These are session tests, not atlas rendering tests. Block the I/O
    # boundary too, so another preview path cannot silently fetch a volume.
    fetch = Mock(side_effect=AssertionError("Session tests must not fetch atlas volumes"))
    monkeypatch.setattr(mw.metadata_loader, "get_data_path", fetch)
    monkeypatch.setattr(mw.DeepSliceMainWindow, "_update_prediction_atlas_view",
                        lambda *args, **kwargs: None)
    win = mw.DeepSliceMainWindow()
    win._settings = settings
    # The atlas volume is a network download that these tests do not need.
    monkeypatch.setattr(win, "_request_atlas_preview", lambda _row: None)
    win.resize(1300, 850)
    win.show()
    # Only now act as an interactive session, so no start-up dialogs appear.
    monkeypatch.setattr(mw, "_is_headless", lambda: False)
    yield win
    monkeypatch.setattr(mw, "_is_headless", lambda: True)
    win.state.is_dirty = False
    win.close()
    win.deleteLater()
    fetch.assert_not_called()


def _load_curation(win):
    win.state.predictions = _predictions()
    win.state.is_dirty = False
    win._refresh_all_views()
    win.stack.setCurrentIndex(3)
    QApplication.processEvents()


def _curate(win):
    """Move the series through the real anchor buttons."""
    _load_curation(win)
    before = win.state.predictions["oy"].copy()
    for row, depth in ((0, 440.0), (5, 250.0)):
        win.slice_flag_list.setCurrentRow(row)
        win.anchor_depth_spin.setValue(depth)
        win.set_anchor_button.click()
    win.apply_anchor_interpolation_button.click()
    assert win.state.is_dirty
    assert not np.allclose(before, win.state.predictions["oy"])
    return win.state.predictions.copy()


def _other_session(tmp_path):
    other = DeepSliceAppState()
    other.predictions = _predictions(3)
    path = tmp_path / "other.deepslice-session.json"
    path.write_text(json.dumps(other.to_session_dict()), encoding="utf-8")
    return str(path)


def _pick_open(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (path, "")))


def _pick_save(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (path, "")))


def test_cancel_on_load_keeps_curated_sections(window, prompts, monkeypatch, tmp_path):
    curated = _curate(window)
    _pick_open(monkeypatch, _other_session(tmp_path))
    prompts.answers = ["Cancel"]

    window.load_session_action.trigger()

    assert [seen[0] for seen in prompts.seen] == ["Unsaved Changes"]
    pd.testing.assert_frame_equal(window.state.predictions, curated)
    assert window.state.is_dirty


def test_recent_session_and_shortcut_are_guarded(window, prompts, monkeypatch, tmp_path):
    other = _other_session(tmp_path)
    window._add_recent_session(other)
    curated = _curate(window)
    prompts.answers = ["Cancel", "Cancel"]

    window.recent_sessions_actions[0].trigger()
    pd.testing.assert_frame_equal(window.state.predictions, curated)

    _pick_open(monkeypatch, other)
    window.activateWindow()
    QTest.keyClick(window, Qt.Key_O, Qt.ControlModifier)
    pd.testing.assert_frame_equal(window.state.predictions, curated)
    assert len(prompts.seen) == 2


def test_quicknii_load_is_guarded(window, prompts, monkeypatch, tmp_path):
    curated = _curate(window)
    quint = tmp_path / "series.json"
    quint.write_text('{"slices": []}', encoding="utf-8")
    _pick_open(monkeypatch, str(quint))
    started = []
    monkeypatch.setattr(window.thread_pool, "start", started.append)
    prompts.answers = ["Cancel"]

    window.load_session_action.trigger()

    assert started == []
    pd.testing.assert_frame_equal(window.state.predictions, curated)


def test_dont_save_loads_the_other_session(window, prompts, monkeypatch, tmp_path):
    _curate(window)
    _pick_open(monkeypatch, _other_session(tmp_path))
    prompts.answers = ["Don't Save"]

    window.load_session_action.trigger()

    assert len(window.state.predictions) == 3
    assert not window.state.is_dirty


def test_clean_session_loads_without_a_question(window, prompts, monkeypatch, tmp_path):
    _load_curation(window)
    _pick_open(monkeypatch, _other_session(tmp_path))

    window.load_session_action.trigger()

    assert prompts.seen == []
    assert len(window.state.predictions) == 3


def test_emptied_workspace_is_not_worth_a_question(window, prompts, monkeypatch, tmp_path):
    window.clear_images_btn.click()
    _pick_open(monkeypatch, _other_session(tmp_path))
    window.load_session_action.trigger()
    assert prompts.seen == []
    assert len(window.state.predictions) == 3


def test_new_session_can_save_first(window, prompts, monkeypatch, tmp_path):
    curated = _curate(window)
    saved = tmp_path / "mine.deepslice-session.json"
    _pick_save(monkeypatch, str(saved))
    prompts.answers = ["Save Session"]

    window.new_session_btn.click()

    assert window.state.predictions is None
    restored = DeepSliceAppState()
    restored.load_session_dict(json.loads(saved.read_text(encoding="utf-8")))
    np.testing.assert_allclose(
        restored.predictions[["ox", "oy", "oz"]].to_numpy(float),
        curated[["ox", "oy", "oz"]].to_numpy(float),
    )


def test_cancelled_or_failed_save_does_not_discard(window, prompts, monkeypatch, tmp_path):
    curated = _curate(window)
    prompts.answers = ["Save Session"]
    _pick_save(monkeypatch, "")
    window.new_session_btn.click()
    pd.testing.assert_frame_equal(window.state.predictions, curated)

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(mw, "write_json_atomic", fail)
    monkeypatch.setattr(window, "_show_logged_exception", lambda **_kwargs: None)
    _pick_save(monkeypatch, str(tmp_path / "full"))
    prompts.answers = ["Save Session"]
    assert window.close() is False
    pd.testing.assert_frame_equal(window.state.predictions, curated)
    assert window.state.is_dirty


def test_close_offers_save_and_cancel_keeps_window_open(window, prompts, monkeypatch, tmp_path):
    _curate(window)
    prompts.answers = ["Cancel"]
    assert window.close() is False
    assert window.isVisible()

    saved = tmp_path / "exit.deepslice-session.json"
    _pick_save(monkeypatch, str(saved))
    prompts.answers = ["Save Session"]
    assert window.close() is True
    assert saved.is_file()


def test_loaded_alignment_without_images_opens_review_and_export(window):
    """A QuickNII file carries no images; re-curating it must still be possible."""
    window.state.predictions = _predictions()
    window._refresh_all_views()
    for step in (3, 4):
        window.step_list.setCurrentRow(step)
        assert window.stack.currentIndex() == step


def test_anchor_edits_count_as_unsaved(window):
    _load_curation(window)
    window.slice_flag_list.setCurrentRow(1)
    window.anchor_depth_spin.setValue(300.0)

    window._set_anchor_for_current_slice()
    assert window.state.is_dirty
    assert window.windowTitle().endswith("*")

    window.state.is_dirty = False
    window._remove_anchor_for_current_slice()
    assert window.state.is_dirty

    window._set_anchor_for_current_slice()
    window.state.is_dirty = False
    window._clear_anchor_points()
    assert window.state.is_dirty


def test_title_shows_unsaved_marker_after_curation(window):
    _curate(window)
    assert window.windowTitle().endswith("*")
    assert window.session_status_text().startswith("\u25cf")


def _start_blocked_alignment(win, monkeypatch, tmp_path):
    """Run the real prediction worker with inference replaced by a cancellable wait."""
    image = tmp_path / "brain_s001.png"
    from PIL import Image

    second_image = tmp_path / "brain_s002.png"
    Image.fromarray(np.full((64, 64), 180, dtype=np.uint8)).save(image)
    Image.fromarray(np.full((64, 64), 180, dtype=np.uint8)).save(second_image)
    win.state.set_images([str(image), str(second_image)])
    win.enable_section_numbers_checkbox.setChecked(False)
    errors, _ = win._validate_before_prediction()
    assert not errors, errors
    win.state.is_dirty = False
    entered, release = threading.Event(), threading.Event()

    def run_prediction(progress_callback=None, **_kwargs):
        entered.set()
        for _ in range(500):
            if release.wait(0.01):
                break
            progress_callback(0, 1, "primary")
        return {"slice_count": 1}

    monkeypatch.setattr(win.state, "run_prediction", run_prediction)
    monkeypatch.setattr(win, "_on_prediction_progress", lambda *_a: None)
    win._start_prediction_worker()
    assert entered.wait(5)
    return release


def _drain():
    assert QThreadPool.globalInstance().waitForDone(5000)
    QCoreApplication.processEvents()


def test_session_cannot_be_replaced_while_alignment_runs(window, prompts, monkeypatch, tmp_path):
    release = _start_blocked_alignment(window, monkeypatch, tmp_path)
    original = window.state
    finished = []
    monkeypatch.setattr(window, "_on_prediction_error", finished.append)
    _pick_open(monkeypatch, _other_session(tmp_path))
    prompts.answers = ["Close", "Close"]
    try:
        window.new_session_btn.click()
        window.load_session_action.trigger()
        assert window.state is original
        assert window.state.predictions is None
        assert [seen[0] for seen in prompts.seen] == ["Session Is Busy"] * 2
    finally:
        window.cancel_alignment_btn.click()
        release.set()
        _drain()


def test_closing_during_alignment_asks_then_stops_the_run(window, prompts, monkeypatch, tmp_path):
    release = _start_blocked_alignment(window, monkeypatch, tmp_path)
    try:
        prompts.answers = ["Keep Running"]
        assert window.close() is False
        assert not window._prediction_cancel_event.is_set()

        prompts.answers = ["Stop and Exit"]
        assert window.close() is True
        assert window._prediction_cancel_event.is_set()
        _drain()
        # The cancelled worker must not open an error dialog on a closed window.
        assert len(prompts.seen) == 2
    finally:
        release.set()
        _drain()
