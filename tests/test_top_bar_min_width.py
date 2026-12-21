import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from DeepSlice.gui.main_window import DeepSliceMainWindow


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def window(app):
    w = DeepSliceMainWindow()
    yield w
    w.close()


def test_top_bar_minimum_width_does_not_sum_all_actions(window):
    bar = window.findChild(QtWidgets.QFrame, "TopBar")
    # Font metrics differ per platform, so compare against the bar's own
    # one-row preferred width rather than absolute pixels.
    assert bar.minimumSizeHint().width() < 0.75 * bar.sizeHint().width()
    assert window.minimumSizeHint().width() < window.sizeHint().width()


def test_top_bar_actions_stay_inside_bar_at_narrow_and_wide(window, app):
    bar = window.findChild(QtWidgets.QFrame, "TopBar")
    window.show()
    needed = 80 + sum(w.sizeHint().width() + 12 for w in window._top_action_widgets)
    needed += window.project_label.sizeHint().width() + window.session_status_label.sizeHint().width()
    needed += window.hardware_mode_label.sizeHint().width() + 24
    for width, expect_wide in ((min(800, needed - 100), False), (max(2200, needed + 100), True)):
        window.resize(width, 800)
        app.processEvents()
        window._update_top_bar_layout()
        app.processEvents()
        assert window._top_bar_wide is expect_wide
        for w in window._top_action_widgets:
            if w.isHidden():
                continue
            origin = w.mapTo(bar, w.rect().topLeft())
            assert origin.x() >= 0
            assert origin.x() + w.width() <= bar.width() + 1
            assert origin.y() + w.height() <= bar.height() + 1


def test_wrapped_actions_use_the_full_row(window, app):
    """Below one-row width the buttons must wrap, not stack in a single column."""
    bar = window.findChild(QtWidgets.QFrame, "TopBar")
    window.show()
    window.resize(1366, 768)
    for _ in range(5):
        app.processEvents()
    visible = [w for w in window._top_action_widgets if not w.isHidden()]
    rows = {w.mapTo(bar, w.rect().topLeft()).y() for w in visible}
    assert window._top_bar_wide is False
    assert len(rows) <= 3, f"{len(visible)} buttons use {len(rows)} rows"
    assert bar.height() < window.height() / 4


def test_saved_layout_cannot_hide_the_workspace(window, app):
    """A collapsed workspace used to be saved and restored as a blank page on every start."""
    window._settings.setValue("body_split_sizes", [998, 0])
    try:
        window._restore_window_preferences()
        window.resize(1024, 700)
        window.show()
        for _ in range(5):
            app.processEvents()
        assert window.body_split.sizes()[1] > 300
        window.body_split.moveSplitter(window.body_split.width(), 1)  # dragged to the edge
        app.processEvents()
        assert window.body_split.sizes()[1] > 300
    finally:
        window._settings.remove("body_split_sizes")
