"""Headless tests for the first-time-user guidance added to the main window."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from DeepSlice.gui.main_window import DeepSliceMainWindow


@pytest.fixture()
def win():
    QApplication.instance() or QApplication([])
    w = DeepSliceMainWindow()
    yield w
    w.close()
    w.deleteLater()


def test_step_names_are_plain_language_and_numbered(win):
    assert win.STEP_LABELS[0].endswith("Add images")
    assert all(label[0].isdigit() for label in win.STEP_LABELS)
    assert len(win.STEP_GUIDE) == len(win.STEP_LABELS)


def test_banner_explains_first_step_and_locks_next(win):
    assert "Step 1 of 5" in win.guide_title_label.text()
    assert "Nothing loaded yet" in win.guide_text_label.text()
    assert not win.guide_next_button.isEnabled()
    assert "image" in win.guide_next_button.toolTip().lower()
    # Locked steps say why in their tooltip.
    assert win.step_list.item(3).toolTip().startswith("Locked")


def test_banner_follows_step_and_next_button_unlocks(win, tmp_path):
    win.state.image_paths = [str(tmp_path / "a_s001.png")]
    win._refresh_step_states()
    assert win.guide_next_button.isEnabled()
    assert "Settings" in win.guide_next_button.text()
    assert "1 image loaded" in win.guide_text_label.text()
    win.guide_next_button.click()
    assert win.stack.currentIndex() == 1
    assert "Step 2 of 5" in win.guide_title_label.text()


def test_last_step_hides_next_button(win):
    win.stack.setCurrentIndex(4)
    assert win.guide_next_button.isHidden()


def test_advanced_options_hidden_until_toggled(win):
    assert win.advanced_options_container.isHidden()
    assert not win.advanced_options_toggle.isChecked()
    win.advanced_options_toggle.setChecked(True)
    assert not win.advanced_options_container.isHidden()
    assert win.advanced_options_toggle.text().startswith("v ")


def test_run_alignment_says_why_it_is_disabled(win):
    win._update_run_button_state()
    assert not win.run_alignment_button.isEnabled()
    assert not win.run_blocker_label.isHidden()
    assert "unavailable" in win.run_blocker_label.text()
    assert win.run_alignment_button.toolTip() == win.run_blocker_label.text()


def test_top_bar_utility_buttons_show_their_names(win):
    from PySide6.QtCore import Qt

    for btn in (win.shortcut_help_button, win.preferences_button, win.about_button):
        assert btn.toolButtonStyle() == Qt.ToolButtonTextBesideIcon
        assert btn.text()
    assert win.hardware_mode_label.text().startswith("Runs on:")


def _small_sections(tmp_path):
    from PIL import Image
    first = tmp_path / "set_a"
    second = tmp_path / "set_b"
    first.mkdir()
    second.mkdir()
    a = first / "brain_s001.png"
    b = second / "brain_s002.png"
    Image.new("RGB", (16, 16), "white").save(a)
    Image.new("RGB", (16, 16), "gray").save(b)
    return a, b


def test_preflight_blocks_duplicate_basenames_even_without_numbering(win, tmp_path, monkeypatch):
    from PIL import Image
    a, b = _small_sections(tmp_path)
    duplicate = b.with_name(a.name.upper())
    Image.new("RGB", (16, 16), "black").save(duplicate)
    win.state.set_images([str(a), str(duplicate)])
    win.enable_section_numbers_checkbox.setChecked(False)
    win._update_run_button_state()
    assert not win.run_alignment_button.isEnabled()
    assert "Duplicate image filename" in win.run_blocker_label.text()
    messages = []
    monkeypatch.setattr(win, "_actionable_warning", lambda **kw: messages.append(kw))
    monkeypatch.setattr(win, "_track_worker", lambda *_: pytest.fail("Started worker for duplicate filenames"))
    win._run_alignment()
    assert any("Duplicate image filename" in msg["message"] for msg in messages)


def test_deleted_after_validation_is_blocked_before_worker_start(win, tmp_path, monkeypatch):
    a, b = _small_sections(tmp_path)
    win.state.set_images([str(a), str(b)])
    win.enable_section_numbers_checkbox.setChecked(False)
    errors, _warnings = win._validate_before_prediction()
    assert not errors
    b.unlink()
    messages = []
    monkeypatch.setattr(win, "_actionable_warning", lambda **kw: messages.append(kw))
    monkeypatch.setattr(win, "_track_worker", lambda *_: pytest.fail("Started worker with missing input"))
    win._start_prediction_worker()
    assert any("missing or is not a file" in msg["message"] for msg in messages)
    assert not win.run_alignment_button.isEnabled()


def test_rat_ensemble_disabled_and_programmatic_mismatch_blocked(win, tmp_path):
    a, b = _small_sections(tmp_path)
    win.state.set_images([str(a), str(b)])
    assert win.select_species("rat")
    assert not win.ensemble_checkbox.isEnabled()
    assert not win.ensemble_checkbox.isChecked()
    win.ensemble_checkbox.setChecked(True)  # restored or otherwise inconsistent UI state
    errors, _warnings = win._validate_before_prediction()
    assert any("Ensemble prediction is not supported" in error for error in errors)
    assert not win.run_alignment_button.isEnabled()


def test_export_recovery_action_dispatches_full_preflight(win, monkeypatch):
    callbacks = []
    monkeypatch.setattr(win, "_run_alignment", lambda: callbacks.append("preflight"))
    monkeypatch.setattr(win, "_start_prediction_worker", lambda: pytest.fail("Bypassed preflight"))
    def warning(**kwargs):
        kwargs["actions"][0][1]()
    monkeypatch.setattr(win, "_actionable_warning", warning)
    win.state.predictions = None
    win._export_predictions()
    assert callbacks == ["preflight"]


def test_species_switch_preserves_existing_atlas_alignment(win, monkeypatch):
    import pandas as pd
    assert win.select_species("mouse")
    prediction = pd.DataFrame([{"Filenames": "brain_s001.png", "ox": 20.0}])
    win.state.predictions = prediction.copy(deep=True)
    win.state.is_dirty = True
    win._curation_modified = True
    win._baseline_predictions = prediction.copy(deep=True)
    messages = []
    monkeypatch.setattr(win, "_actionable_warning", lambda **kw: messages.append(kw))

    # User-facing radio click and programmatic helper must both preserve the
    # original geometry, atlas identity, and unsaved curation.
    win.rat_radio.click()
    assert win.mouse_radio.isChecked()
    assert not win.rat_radio.isChecked()
    assert win.state.species == "mouse"
    assert not win.select_species("rat")
    assert win.state.species == "mouse"
    pd.testing.assert_frame_equal(win.state.predictions, prediction)
    pd.testing.assert_frame_equal(win._baseline_predictions, prediction)
    assert win.state.is_dirty and win._curation_modified
    assert all("New Session" in message["message"] for message in messages)
    assert len(messages) == 2


def test_species_switch_preserves_partial_alignment_candidate(win, monkeypatch):
    import pandas as pd
    assert win.select_species("mouse")
    candidate = pd.DataFrame([{"Filenames": "brain_s001.png", "ox": 20.0}])
    win.state._partial_prediction_candidate = candidate.copy(deep=True)
    monkeypatch.setattr(win, "_actionable_warning", lambda **kw: None)

    assert not win.select_species("rat")
    assert win.mouse_radio.isChecked()
    assert win.state.species == "mouse"
    pd.testing.assert_frame_equal(win.state._partial_prediction_candidate, candidate)
