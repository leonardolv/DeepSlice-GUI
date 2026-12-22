"""The Add images page: section numbers beside the right file, a preview after loading, no sideways scrolling."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea

from DeepSlice.gui.main_window import DeepSliceMainWindow


@pytest.fixture
def window(qtbot):
    win = DeepSliceMainWindow()
    qtbot.addWidget(win)
    win.show()
    win.resize(1280, 650)
    QApplication.processEvents()
    yield win
    win.state.is_dirty = False


@pytest.fixture
def images(tmp_path):
    paths = {}
    for number in (10, 2, 33, 7, 1, 21):
        path = tmp_path / f"m_s{number:03d}.png"
        Image.fromarray(np.full((20, 30, 3), number, np.uint8)).save(path)
        paths[number] = str(path)
    return paths


def _rows(win):
    table = win.index_table
    return [tuple(table.item(r, c).text() if table.item(r, c) else None for c in (0, 1)) for r in range(table.rowCount())]


def _click_header(win, column):
    header = win.index_table.horizontalHeader()
    QTest.mouseClick(header.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(header.sectionViewportPosition(column) + 15, 8))
    QApplication.processEvents()


def _expected(numbers):
    return [(f"m_s{n:03d}.png", str(n)) for n in numbers]


def test_section_number_stays_beside_its_file(window, images):
    window._handle_dropped_paths([images[n] for n in (10, 2, 33)])
    assert _rows(window) == _expected([2, 10, 33])

    _click_header(window, 1)  # now descending
    assert _rows(window) == _expected([33, 10, 2])

    # Loading more files refills the table while a sort order is active
    window._handle_dropped_paths([images[n] for n in (7, 1, 21)])
    assert _rows(window) == _expected([33, 21, 10, 7, 2, 1])

    _click_header(window, 0)
    assert sorted(_rows(window)) == sorted(_expected([1, 2, 7, 10, 21, 33]))


def test_preview_shows_an_image_after_loading_and_keeps_the_choice(window, images):
    window._handle_dropped_paths([images[n] for n in (10, 2)])
    selected = window.thumbnail_list.selectedItems()
    assert [i.text() for i in selected] == ["m_s002.png"]
    texts = [i.toPlainText() for i in window.ingestion_preview.scene().items() if hasattr(i, "toPlainText")]
    assert not any("No images" in t or "Select a" in t for t in texts)

    window.thumbnail_list.setCurrentRow(1)
    window._handle_dropped_paths([images[1]])
    assert [i.text() for i in window.thumbnail_list.selectedItems()] == ["m_s010.png"]

    window.clear_images_button.click()
    assert window.thumbnail_list.count() == 0


def test_page_fits_a_laptop_and_shows_the_table(window, images):
    window._handle_dropped_paths(list(images.values()))
    for _ in range(5):
        QApplication.processEvents()
    area = window.index_table
    while not isinstance(area, QScrollArea):
        area = area.parentWidget()
    assert area.horizontalScrollBar().maximum() == 0
    top = window.index_table.mapTo(area.viewport(), QPoint(0, 0)).y()
    assert top + 100 <= area.viewport().height(), "the table to check must be on screen without scrolling"


@pytest.mark.parametrize(
    "indices, total, expected",
    [
        ([], 0, ""),
        ([2, 3, 4, 5, 7], 5, "2-5, 7"),
        ([5, 3, 4], 3, "3-5"),
        ([1, 3, 5, 7, 9, 11, 13, 14], 8, "1, 3, 5, 7, 9, 11 and 2 more"),
        ([2, 3], 5000, "2-3 and 4998 more"),
    ],
)
def test_missing_sections_are_written_as_ranges(indices, total, expected):
    assert DeepSliceMainWindow._format_index_ranges(indices, total) == expected
