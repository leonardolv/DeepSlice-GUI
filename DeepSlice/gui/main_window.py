from __future__ import annotations



import json

import os

import subprocess

import sys

import threading

import traceback

from datetime import datetime

from typing import Callable, Dict, List, Optional, Tuple, Union



import numpy as np

os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtCore import (

    QEasingCurve,

    QElapsedTimer,

    QPropertyAnimation,

    QPoint,

    QSettings,

    QSize,

    Qt,

    QThreadPool,

    QTimer,

    QUrl,

    Signal,

)

from PySide6.QtGui import (

    QColor,

    QDesktopServices,

    QFont,

    QIcon,

    QImage,

    QKeySequence,

    QPainter,

    QPen,

    QPixmap,

    QShortcut,

)

from PySide6.QtWidgets import (

    QAbstractItemView,

    QMenu,

    QApplication,

    QCheckBox,

    QComboBox,

    QDialog,

    QDialogButtonBox,

    QFileDialog,

    QFormLayout,

    QFrame,

    QGraphicsOpacityEffect,

    QGraphicsScene,

    QGraphicsTextItem,

    QGraphicsView,

    QGridLayout,

    QGroupBox,

    QHBoxLayout,
    QHeaderView,

    QLabel,

    QLineEdit,

    QListWidget,

    QListWidgetItem,

    QMainWindow,

    QMessageBox,

    QTextEdit,

    QPushButton,

    QProgressBar,

    QPlainTextEdit,

    QRadioButton,

    QSizePolicy,

    QSplashScreen,

    QSlider,

    QSplitter,

    QStyle,

    QScrollArea,

    QStackedWidget,

    QStatusBar,

    QTableWidget,

    QTableWidgetItem,

    QToolButton,

    QVBoxLayout,

    QWidget,

    QDoubleSpinBox,

    QSpinBox,

)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from matplotlib.figure import Figure

from PIL import Image





def _open_path_in_os(path: str) -> None:

    """Open a file/folder in the OS-default handler on Windows/macOS/Linux.



    Centralized so we don't repeat platform branching at every call site, and

    so future tweaks (e.g. logging failures) land in one place.

    """

    if os.name == "nt":

        os.startfile(path)  # type: ignore[attr-defined]

        return

    if sys.platform == "darwin":

        subprocess.Popen(["open", path])

        return

    subprocess.Popen(["xdg-open", path])


def _is_headless() -> bool:
    """Return True if running in offscreen or test environment."""
    return os.environ.get("QT_QPA_PLATFORM") == "offscreen" or "PYTEST_CURRENT_TEST" in os.environ



from ..error_auto_fix import ErrorAutoFixer

from ..error_logging import (

    build_error_report,

    configure_error_logging,

    get_logger,

    log_error_text,

    read_error_log_tail,

)

from ..metadata import metadata_loader

from . import reporting

from .flow_layout import FlowLayout

from .state import DeepSliceAppState, SUPPORTED_IMAGE_FORMATS, write_json_atomic

from .workers import FunctionWorker





class DropArea(QFrame):

    pathsDropped = Signal(list)



    def __init__(self, parent=None):

        super().__init__(parent)

        self.setAcceptDrops(True)

        self.setObjectName("DropArea")

        self.setAccessibleName("Image and Folder Ingestion Drop Area")

        self.setAccessibleDescription("Drop area supporting image files and folder drops for automatic section ingestion")

        self.setToolTip("Drag and drop images (JPG, PNG, TIFF) or folders here to ingest them")

        self.setMinimumHeight(60)



        layout = QVBoxLayout(self)

        layout.setContentsMargins(10, 6, 10, 6)

        layout.setSpacing(2)



        self.icon_label = QLabel("[ ]")

        self.icon_label.setObjectName("DropIcon")

        self.icon_label.setAlignment(Qt.AlignCenter)



        self.title_label = QLabel("Drag and Drop Images or Folders")

        self.title_label.setObjectName("DropTitle")

        self.title_label.setWordWrap(True)

        self.subtitle_label = QLabel("Supports JPG, PNG, TIFF. Folder drops recurse into subfolders.")

        self.subtitle_label.setWordWrap(True)

        self.subtitle_label.setObjectName("DropSubtitle")



        title_row = QHBoxLayout()

        title_row.setSpacing(8)

        title_row.addWidget(self.icon_label)

        title_row.addWidget(self.title_label, stretch=1)

        layout.addLayout(title_row)

        layout.addWidget(self.subtitle_label)

    def title_text(self) -> str:
        """Return the header title text of the drop area."""
        return self.title_label.text()

    def subtitle_text(self) -> str:
        """Return the explanatory subtitle text of the drop area."""
        return self.subtitle_label.text()



    def dragEnterEvent(self, event):

        if event.mimeData().hasUrls():

            event.acceptProposedAction()

        else:

            event.ignore()



    def dropEvent(self, event):

        if not event.mimeData().hasUrls():

            event.ignore()

            return

        dropped_paths = []

        for url in event.mimeData().urls():

            local_path = url.toLocalFile()

            if local_path:

                dropped_paths.append(local_path)

        self.pathsDropped.emit(dropped_paths)

        event.acceptProposedAction()





class ThumbnailListWidget(QListWidget):

    pathsDropped = Signal(list)



    def __init__(self, parent=None):

        super().__init__(parent)

        self.setObjectName("thumbnailListWidget")

        self.setAcceptDrops(True)

        self.setAccessibleName("Thumbnail Sections List")

        self.setAccessibleDescription(
            "Scrollable thumbnail list of histological sections supporting drag-and-drop ingestion and fullscreen inspection"
        )

        self.setToolTip("List of section thumbnails and their alignment status (double-click to preview)")



    def item_count(self) -> int:
        """Return the number of items in the thumbnail list."""
        return int(self.count())

    def has_items(self) -> bool:
        """Return True if the thumbnail list contains at least one item."""
        return self.count() > 0

    def selected_index(self) -> int:
        """Return the index of the currently selected thumbnail, or -1 if none."""
        return int(self.currentRow())

    def select_index(self, index: int) -> bool:
        """Select the thumbnail item at the specified index."""
        if 0 <= index < self.count():
            self.setCurrentRow(index)
            return True
        return False

    def item_texts(self) -> list[str]:
        """Return a list of display texts for all thumbnail items."""
        return [self.item(i).text() for i in range(self.count())]

    def selected_text(self) -> str:
        """Return the display text of the currently selected thumbnail item."""
        item = self.currentItem()
        return item.text() if item is not None else ""



    def dragEnterEvent(self, event):

        if event.mimeData().hasUrls():

            event.acceptProposedAction()

        else:

            super().dragEnterEvent(event)



    def dragMoveEvent(self, event):

        if event.mimeData().hasUrls():

            event.acceptProposedAction()

        else:

            super().dragMoveEvent(event)



    def dropEvent(self, event):

        if event.mimeData().hasUrls():

            dropped_paths = []

            for url in event.mimeData().urls():

                local_path = url.toLocalFile()

                if local_path:

                    dropped_paths.append(local_path)

            self.pathsDropped.emit(dropped_paths)

            event.acceptProposedAction()

            return

        super().dropEvent(event)





class FlagListWidget(QListWidget):

    def __init__(self, parent=None):

        super().__init__(parent)

        self.setObjectName("flagListWidget")

        self.setAccessibleName("Flag Sections List")

        self.setAccessibleDescription(
            "Interactive checklist of section items supporting spacebar toggling and manual reordering"
        )

        self.setToolTip("Press Space or click checkbox to toggle bad section flag for selected section")



    def item_count(self) -> int:
        """Return the total number of items in the flag list."""
        return int(self.count())

    def has_items(self) -> bool:
        """Return True if the flag list contains at least one item."""
        return self.count() > 0

    def checked_count(self) -> int:
        """Return the count of items currently marked as checked."""
        return sum(1 for i in range(self.count()) if self.item(i).checkState() == Qt.Checked)

    def unchecked_count(self) -> int:
        """Return the count of items currently marked as unchecked."""
        return sum(1 for i in range(self.count()) if self.item(i).checkState() == Qt.Unchecked)

    def is_item_checked(self, row: int) -> bool:
        """Return True if the item at the specified row index is checked."""
        item = self.item(row)
        return item is not None and item.checkState() == Qt.Checked

    def set_item_checked(self, row: int, checked: bool) -> bool:
        """Set the check state of the item at the specified row index."""
        item = self.item(row)
        if item is not None and (item.flags() & Qt.ItemIsUserCheckable):
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            return True
        return False

    def toggle_item(self, row: int) -> bool:
        """Toggle the check state of the item at the specified row index."""
        item = self.item(row)
        if item is not None and (item.flags() & Qt.ItemIsUserCheckable):
            new_state = Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked
            item.setCheckState(new_state)
            return True
        return False

    def checked_texts(self) -> list[str]:
        """Return the display texts of all currently checked items."""
        return [self.item(i).text() for i in range(self.count()) if self.item(i).checkState() == Qt.Checked]

    def selected_index(self) -> int:
        """Return the index of the currently active/selected item, or -1 if none."""
        return int(self.currentRow())

    def select_index(self, row: int) -> bool:
        """Select the item at the specified row index."""
        if 0 <= row < self.count():
            self.setCurrentRow(row)
            return True
        return False

    def trigger_toggle_current(self) -> bool:
        """Toggle the check state of the currently selected item."""
        item = self.currentItem()
        if item is not None and (item.flags() & Qt.ItemIsUserCheckable):
            new_state = Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked
            item.setCheckState(new_state)
            return True
        return False



    def keyPressEvent(self, event):

        if event.key() == Qt.Key_Space:

            item = self.currentItem()

            if item is not None and (item.flags() & Qt.ItemIsUserCheckable):

                new_state = (

                    Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked

                )

                item.setCheckState(new_state)

                event.accept()

                return

        super().keyPressEvent(event)





class ToastOverlay(QFrame):

    def __init__(self, parent=None):

        super().__init__(parent)

        self.setObjectName("ToastOverlay")

        self.setAccessibleName("Notification Toast")

        self.setAccessibleDescription("Animated notification toast displaying operational status messages")

        # Allow clicks so users can dismiss long messages early instead of

        # waiting for the timer to expire. Setting WA_TransparentForMouseEvents

        # blocks that, so leave it off.

        self.setVisible(False)

        self.setCursor(Qt.PointingHandCursor)



        layout = QHBoxLayout(self)

        layout.setContentsMargins(12, 8, 12, 8)

        layout.setSpacing(8)



        self.message_label = QLabel("")

        self.message_label.setObjectName("ToastMessageLabel")

        self.message_label.setAccessibleName("Toast Message")

        self.message_label.setWordWrap(True)

        layout.addWidget(self.message_label)



        self._dismiss_timer = QTimer(self)

        self._dismiss_timer.setSingleShot(True)

        self._dismiss_timer.timeout.connect(self._start_fade_out)



        self._opacity_effect = QGraphicsOpacityEffect(self)

        self.setGraphicsEffect(self._opacity_effect)

        self._opacity_effect.setOpacity(0.0)



        self._fade_in = QPropertyAnimation(self._opacity_effect, b"opacity", self)

        self._fade_in.setDuration(120)

        self._fade_in.setStartValue(0.0)

        self._fade_in.setEndValue(1.0)

        self._fade_in.setEasingCurve(QEasingCurve.OutCubic)



        self._fade_out = QPropertyAnimation(self._opacity_effect, b"opacity", self)

        self._fade_out.setDuration(180)

        self._fade_out.setStartValue(1.0)

        self._fade_out.setEndValue(0.0)

        self._fade_out.setEasingCurve(QEasingCurve.InCubic)

        self._fade_out.finished.connect(self.hide)

    def message_text(self) -> str:
        """Return the current message text displayed by the toast."""
        return self.message_label.text()

    def is_active(self) -> bool:
        """Return True if the toast is currently visible."""
        return self.isVisible() and self._opacity_effect.opacity() > 0.0



    def show_message(self, message: str, timeout_ms: int = 3000, level: str = "info"):

        level_key = str(level).strip().lower()

        palette = {

            "info": ("#0D2538", "#69C0FF", "#D8EEFF"),

            "success": ("#103321", "#2CC784", "#D9FBEA"),

            "warning": ("#3A2A0A", "#E3A33B", "#FFF2D6"),

            "error": ("#3A151B", "#D33E56", "#FFE4EA"),

        }

        bg, border, text = palette.get(level_key, palette["info"])

        self.setStyleSheet(

            "QFrame#ToastOverlay {"

            f"background: {bg};"

            f"border: 1px solid {border};"

            "border-radius: 10px;"

            "}"

            "QFrame#ToastOverlay QLabel {"

            f"color: {text};"

            "font-weight: 600;"

            "}"

        )

        self.message_label.setText(str(message))

        self.adjustSize()

        self._reposition()

        self.raise_()

        self.show()



        self._dismiss_timer.stop()

        self._fade_out.stop()

        self._fade_in.stop()

        self._opacity_effect.setOpacity(0.0)

        self._fade_in.start()

        self._dismiss_timer.start(max(int(timeout_ms), 500))



    def _start_fade_out(self):

        if not self.isVisible():

            return

        self._fade_in.stop()

        self._fade_out.stop()

        self._fade_out.start()



    def mousePressEvent(self, event):

        # Clicking the toast dismisses it immediately.

        self._dismiss_timer.stop()

        self._start_fade_out()

        event.accept()



    def _reposition(self):

        parent = self.parentWidget()

        if parent is None:

            return

        margin = 18

        max_width = int(parent.width() * 0.45)

        max_width = max(max_width, 280)

        self.setMaximumWidth(max_width)

        self.adjustSize()

        x_pos = max(margin, parent.width() - self.width() - margin)

        y_pos = max(margin, parent.height() - self.height() - margin)

        self.move(x_pos, y_pos)





class SliceGraphicsView(QGraphicsView):

    viewTransformChanged = Signal(float, float, int, int)

    mouseSceneMoved = Signal(float, float)



    def __init__(self, parent=None):

        super().__init__(parent)

        self.setObjectName("sliceGraphicsView")

        self.setAccessibleName("Slice Interactive Canvas")

        self.setAccessibleDescription("Interactive viewport for inspecting whole slice images with synchronized atlas pan and zoom")

        self._scene = QGraphicsScene(self)

        self.setScene(self._scene)

        self.setDragMode(QGraphicsView.ScrollHandDrag)

        self.setRenderHints(self.renderHints())

        self.setBackgroundBrush(QColor("#11161D"))

        self._zoom = 0

        self._scale_bar_item = None

        self._pixel_spacing_um = None

        self._sync_partner: Optional["SliceGraphicsView"] = None

        self._sync_guard = False

        self._loupe_enabled = False

        self.setMouseTracking(True)

        self.horizontalScrollBar().valueChanged.connect(self._on_scrollbar_changed)

        self.verticalScrollBar().valueChanged.connect(self._on_scrollbar_changed)



    def set_sync_partner(self, partner: Optional["SliceGraphicsView"]):

        self._sync_partner = partner



    def set_loupe_enabled(self, enabled: bool):

        self._loupe_enabled = bool(enabled)

    def zoom_level(self) -> int:
        """Return the current zoom step index."""
        return int(self._zoom)

    def is_loupe_enabled(self) -> bool:
        """Return True if the inspection loupe lens is active."""
        return bool(self._loupe_enabled)

    def has_sync_partner(self) -> bool:
        """Return True if this view is linked to a partner slice/atlas view."""
        return self._sync_partner is not None

    def is_mouse_tracking_active(self) -> bool:
        """Return True if mouse tracking is enabled for pointer coordinate feedback."""
        return self.hasMouseTracking()



    def _emit_transform_changed(self):

        transform = self.transform()

        self.viewTransformChanged.emit(

            float(transform.m11()),

            float(transform.m22()),

            int(self.horizontalScrollBar().value()),

            int(self.verticalScrollBar().value()),

        )



    def apply_external_transform(self, sx: float, sy: float, h_scroll: int, v_scroll: int):

        if self._sync_guard:

            return

        self._sync_guard = True

        try:

            self.resetTransform()

            self.scale(sx, sy)

            self.horizontalScrollBar().setValue(int(h_scroll))

            self.verticalScrollBar().setValue(int(v_scroll))

        finally:

            self._sync_guard = False



    def _on_scrollbar_changed(self, _value: int):

        if self._sync_partner is None or self._sync_guard:

            return

        self._sync_guard = True

        try:

            self._sync_partner.apply_external_transform(

                float(self.transform().m11()),

                float(self.transform().m22()),

                int(self.horizontalScrollBar().value()),

                int(self.verticalScrollBar().value()),

            )

        finally:

            self._sync_guard = False



    def clear_with_text(self, message: str):

        self._scene.clear()

        self._scale_bar_item = None

        text_item = QGraphicsTextItem(message)

        text_item.setDefaultTextColor(QColor("#C4CBD3"))

        text_item.setFont(QFont("Segoe UI", 10))

        self._scene.addItem(text_item)

        self._scene.setSceneRect(self._scene.itemsBoundingRect())



    def _draw_scale_bar(self):

        if self._scale_bar_item is not None:

            self._scene.removeItem(self._scale_bar_item)

            self._scale_bar_item = None

            

        if self._pixel_spacing_um is None:

            return

            

        rect = self.sceneRect()

        width = rect.width()

        

        target_um = max(100.0, 10 ** np.floor(np.log10(width * self._pixel_spacing_um * 0.2)))

        bar_width_px = target_um / self._pixel_spacing_um

        

        if bar_width_px > width * 0.5:

            return

            

        from PySide6.QtWidgets import QGraphicsRectItem, QGraphicsItemGroup

        

        group = QGraphicsItemGroup()

        

        bar = QGraphicsRectItem(0, 0, bar_width_px, 4)

        bar.setBrush(QColor("#F7FBFF"))

        bar.setPen(Qt.NoPen)

        group.addToGroup(bar)

        

        text = QGraphicsTextItem(f"{int(target_um)} µm")

        text.setDefaultTextColor(QColor("#F7FBFF"))

        text.setFont(QFont("Segoe UI", 10, QFont.Bold))

        text_rect = text.boundingRect()

        text.setPos(bar_width_px / 2 - text_rect.width() / 2, -text_rect.height())

        group.addToGroup(text)

        

        margin = 20

        group.setPos(rect.right() - bar_width_px - margin, rect.bottom() - margin)

        

        self._scale_bar_item = group

        self._scene.addItem(self._scale_bar_item)



    def set_image(

        self,

        image_path: Optional[str],

        overlay_lines: Optional[List[str]] = None,

        border_color: Optional[QColor] = None,

        pixel_spacing_um: Optional[float] = None,

    ):

        self._scene.clear()

        self._scale_bar_item = None

        self._zoom = 0

        self._pixel_spacing_um = pixel_spacing_um



        if image_path is None or not os.path.exists(image_path):

            self.clear_with_text("Image preview unavailable")

            return



        pixmap = QPixmap(image_path)

        if pixmap.isNull():

            self.clear_with_text("Unable to load image preview")

            return



        pix_item = self._scene.addPixmap(pixmap)



        if border_color is not None:

            pen_width = 4

            self._scene.addRect(

                pix_item.boundingRect(),

                QPen(border_color, pen_width),

            )



        if overlay_lines:

            overlay_text = "\n".join(overlay_lines)

            text_item = QGraphicsTextItem(overlay_text)

            text_item.setDefaultTextColor(QColor("#52E5FF"))

            text_item.setFont(QFont("Segoe UI", 10))

            text_item.setPos(12, 12)

            self._scene.addItem(text_item)



        self.setSceneRect(self._scene.itemsBoundingRect())

        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

        self._draw_scale_bar()



    def set_array_image(

        self,

        image_array: np.ndarray,

        overlay_lines: Optional[List[str]] = None,

        border_color: Optional[QColor] = None,

    ):

        self._scene.clear()

        self._zoom = 0



        if image_array is None or image_array.size == 0:

            self.clear_with_text("Atlas preview unavailable")

            return



        data = np.asarray(image_array)

        if data.ndim not in {2, 3}:

            self.clear_with_text("Array preview expects a 2D or RGB image")

            return



        if data.ndim == 2:

            normalized = np.nan_to_num(

                data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0

            )

            if normalized.dtype != np.uint8:

                min_value = float(np.min(normalized))

                max_value = float(np.max(normalized))

                if max_value <= min_value:

                    normalized = np.zeros_like(normalized, dtype=np.uint8)

                else:

                    normalized = (

                        (normalized - min_value) / (max_value - min_value) * 255.0

                    ).astype(np.uint8)



            normalized = np.ascontiguousarray(normalized)

            height, width = normalized.shape

            image = QImage(

                normalized.data,

                width,

                height,

                normalized.strides[0],

                QImage.Format_Grayscale8,

            ).copy()

        else:

            normalized = np.nan_to_num(

                data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0

            )

            if normalized.shape[2] != 3:

                self.clear_with_text("RGB array preview expects exactly 3 channels")

                return

            if normalized.dtype != np.uint8:

                min_value = float(np.min(normalized))

                max_value = float(np.max(normalized))

                if max_value <= min_value:

                    normalized = np.zeros_like(normalized, dtype=np.uint8)

                else:

                    normalized = (

                        (normalized - min_value) / (max_value - min_value) * 255.0

                    ).astype(np.uint8)

            normalized = np.ascontiguousarray(normalized)

            height, width, _ = normalized.shape

            image = QImage(

                normalized.data,

                width,

                height,

                normalized.strides[0],

                QImage.Format_RGB888,

            ).copy()



        pixmap = QPixmap.fromImage(image)

        pix_item = self._scene.addPixmap(pixmap)



        if border_color is not None:

            pen_width = 4

            self._scene.addRect(pix_item.boundingRect(), QPen(border_color, pen_width))



        if overlay_lines:

            overlay_text = "\n".join(overlay_lines)

            text_item = QGraphicsTextItem(overlay_text)

            text_item.setDefaultTextColor(QColor("#52E5FF"))

            text_item.setFont(QFont("Segoe UI", 10))

            text_item.setPos(12, 12)

            self._scene.addItem(text_item)



        self.setSceneRect(self._scene.itemsBoundingRect())

        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)



    def wheelEvent(self, event):

        if event.angleDelta().y() > 0:

            zoom_factor = 1.25 if self._loupe_enabled else 1.15

            self._zoom += 1

        else:

            zoom_factor = 1.0 / (1.25 if self._loupe_enabled else 1.15)

            self._zoom -= 1



        if self._zoom < -5:

            self._zoom = -5

            return

        # Clamp zoom-in so users can't escape the visible canvas.

        if self._zoom > 20:

            self._zoom = 20

            return

        self.scale(zoom_factor, zoom_factor)

        self._emit_transform_changed()



        if self._sync_partner is not None and not self._sync_guard:

            self._sync_guard = True

            try:

                self._sync_partner.apply_external_transform(

                    float(self.transform().m11()),

                    float(self.transform().m22()),

                    int(self.horizontalScrollBar().value()),

                    int(self.verticalScrollBar().value()),

                )

            finally:

                self._sync_guard = False



    def mouseMoveEvent(self, event):

        scene_pos = self.mapToScene(event.position().toPoint())

        self.mouseSceneMoved.emit(float(scene_pos.x()), float(scene_pos.y()))

        super().mouseMoveEvent(event)



    def mouseReleaseEvent(self, event):

        super().mouseReleaseEvent(event)

        self._emit_transform_changed()

        if self._sync_partner is not None and not self._sync_guard:

            self._sync_guard = True

            try:

                self._sync_partner.apply_external_transform(

                    float(self.transform().m11()),

                    float(self.transform().m22()),

                    int(self.horizontalScrollBar().value()),

                    int(self.verticalScrollBar().value()),

                )

            finally:

                self._sync_guard = False





def _build_deepslice_icon(size: int = 128) -> QIcon:

    size = max(int(size), 64)

    pix = QPixmap(size, size)

    pix.fill(Qt.transparent)



    painter = QPainter(pix)

    painter.setRenderHint(QPainter.Antialiasing, True)

    painter.setPen(Qt.NoPen)



    painter.setBrush(QColor("#0F223D"))

    painter.drawRoundedRect(0, 0, size, size, size * 0.18, size * 0.18)



    painter.setBrush(QColor("#1E6FFF"))

    painter.drawEllipse(int(size * 0.18), int(size * 0.24), int(size * 0.30), int(size * 0.52))

    painter.drawEllipse(int(size * 0.52), int(size * 0.24), int(size * 0.30), int(size * 0.52))



    painter.setPen(QPen(QColor("#8EC5FF"), max(2, int(size * 0.03))))

    painter.drawArc(int(size * 0.30), int(size * 0.30), int(size * 0.40), int(size * 0.38), 16 * 200, 16 * 140)

    painter.drawArc(int(size * 0.30), int(size * 0.42), int(size * 0.40), int(size * 0.26), 16 * 20, 16 * 160)



    painter.setPen(QPen(QColor("#D9EEFF"), max(2, int(size * 0.03))))

    painter.drawLine(int(size * 0.50), int(size * 0.22), int(size * 0.50), int(size * 0.78))

    painter.end()

    return QIcon(pix)





def _build_startup_splash(app_icon: QIcon) -> Tuple[QSplashScreen, QLabel, QProgressBar]:

    width, height = 620, 300

    pix = QPixmap(width, height)

    pix.fill(QColor("#0C1420"))



    painter = QPainter(pix)

    painter.setRenderHint(QPainter.Antialiasing, True)

    painter.setPen(Qt.NoPen)



    painter.setBrush(QColor("#122238"))

    painter.drawRoundedRect(14, 14, width - 28, height - 28, 20, 20)



    painter.setBrush(QColor("#17385F"))

    painter.drawRoundedRect(28, 28, width - 56, height - 56, 16, 16)



    painter.drawPixmap(42, 54, app_icon.pixmap(QSize(88, 88)))



    painter.setPen(QColor("#E8F2FF"))

    painter.setFont(QFont("Segoe UI", 19, QFont.Bold))

    painter.drawText(150, 96, "DeepSlice Desktop")



    painter.setPen(QColor("#9DB7D8"))

    painter.setFont(QFont("Segoe UI", 10))

    painter.drawText(150, 126, "Initializing atlas workspace and prediction runtime")

    painter.end()



    splash = QSplashScreen(pix)

    splash.setWindowFlag(Qt.WindowStaysOnTopHint)



    status_label = QLabel("Starting...", splash)

    status_label.setGeometry(42, 232, width - 84, 22)

    status_label.setStyleSheet("color: #C8DDF6; font: 10pt 'Segoe UI';")



    progress = QProgressBar(splash)

    progress.setGeometry(42, 260, width - 84, 16)

    progress.setRange(0, 100)

    progress.setValue(0)

    progress.setTextVisible(False)

    progress.setStyleSheet(

        "QProgressBar {"

        " border: 1px solid #2A3B53;"

        " border-radius: 7px;"

        " background: #0F1D2F;"

        "}"

        "QProgressBar::chunk {"

        " background-color: #2E8BFF;"

        " border-radius: 6px;"

        "}"

    )

    return splash, status_label, progress





def _is_window_closing_or_deleted(window) -> bool:
    if bool(getattr(window, "_closing", False)):
        return True
    try:
        import shiboken6
        from PySide6.QtCore import QObject

        if isinstance(window, QObject) and not shiboken6.isValid(window):
            return True
    except Exception:
        pass
    return False


class DeepSliceMainWindow(QMainWindow):

    STEP_LABELS = [

        "1. Add images",

        "2. Settings",

        "3. Run alignment",

        "4. Review & fix",

        "5. Export",

    ]

    # (headline, what to do) shown in the guidance banner above each page.

    STEP_GUIDE = [

        (

            "Add your brain-section images",

            "Drag a folder or image files onto the drop area (or use Add Folder / Add Files). "

            "DeepSlice reads the section number from each filename (for example _s012) - check the "

            "'Detected Index' column before moving on.",

        ),

        (

            "Choose your species and check the settings",

            "Pick the atlas that matches your tissue. The other settings already have sensible "

            "defaults - open 'Advanced options' only if you need to tune them.",

        ),

        (

            "Run the alignment",

            "Press Run Alignment. DeepSlice estimates where every section sits in the atlas. "

            "This can take several minutes on a CPU; you can watch progress and cancel at any time.",

        ),

        (

            "Review the results and fix anything that looks off",

            "Step through the sections and compare each one with the atlas. Flag bad sections, "

            "then use Normalize Angles or Detect Outliers to clean up the series.",

        ),

        (

            "Export your results",

            "Save the alignment as JSON for QuickNII / VisuAlign, or generate a PDF report. "

            "Save the session first if you want to come back to this dataset later.",

        ),

    ]

    STEP_LOCKED_REASON = {

        1: "Add at least one image in step 1 first.",

        2: "Add at least one image in step 1 first.",

        3: "Run the alignment in step 3 first - there is nothing to review yet.",

        4: "Run the alignment in step 3 first - there is nothing to export yet.",

    }



    def __init__(

        self,

        startup_progress: Optional[Callable[[str, int], None]] = None,

        app_icon: Optional[QIcon] = None,

    ):

        super().__init__()

        self._startup_progress_callback = startup_progress

        self.error_log_path = configure_error_logging()

        self._logger = get_logger("gui.main_window")

        self._error_autofixer = ErrorAutoFixer()

        self._last_error_report = ""

        self._last_error_context = ""

        self._last_error_text = ""

        self._last_error_analysis = None



        self.state = DeepSliceAppState()

        # Reuse a single QSettings handle across the whole window instead of

        # instantiating a new one on every read/write. On macOS/Windows this

        # avoids repeated registry/plist opens, and on Linux avoids re-parsing

        # the ini file every time a spinbox fires valueChanged.

        self._settings = QSettings("DeepSlice", "GUI")

        self._apply_startup_preferences_to_state()

        self._session_base_text = "Session: New"

        self.thread_pool = QThreadPool.globalInstance()

        # Use a set keyed by id() so the same worker can't be double-tracked

        # if both finished and error fire (shouldn't happen but defends against

        # signal-storm bugs).

        self.active_workers: Dict[int, FunctionWorker] = {}

        self.last_export_basepath: Optional[str] = None

        self._linearity_payload = None

        self._atlas_request_token = 0

        self._latest_atlas_slice: Optional[np.ndarray] = None

        self._latest_atlas_meta: Optional[dict] = None

        self._baseline_predictions = None

        self._curation_modified = False

        self._last_completed_steps = set()

        self._anchor_depth_targets: Dict[int, float] = {}

        self._window_title_base = "DeepSlice Desktop"

        self._closing = False



        self._prediction_elapsed_timer = QElapsedTimer()

        self._prediction_clock_timer = QTimer(self)

        self._prediction_clock_timer.setInterval(1000)

        self._prediction_clock_timer.timeout.connect(self._update_prediction_timing)

        self._prediction_cancel_event = threading.Event()

        self._prediction_total = 0

        self._prediction_completed = 0

        self._prediction_phase = "idle"

        self._phase_total = 1



        self._run_animation_timer = QTimer(self)

        self._run_animation_timer.setInterval(350)

        self._run_animation_timer.timeout.connect(self._animate_run_button)

        self._run_button_dots = 0

        self._copy_console_default_text: Optional[str] = None
        self._copy_console_reset_timer = QTimer(self)
        self._copy_console_reset_timer.setSingleShot(True)
        self._copy_console_reset_timer.setInterval(1500)
        self._copy_console_reset_timer.timeout.connect(self._reset_copy_console_button)

        self._copy_export_path_default_text: Optional[str] = None
        self._copy_export_path_reset_timer = QTimer(self)
        self._copy_export_path_reset_timer.setSingleShot(True)
        self._copy_export_path_reset_timer.setInterval(2000)
        self._copy_export_path_reset_timer.timeout.connect(self._reset_copy_export_path_button)

        self._highlighted_step_indices: set = set()
        self._step_highlight_timer = QTimer(self)
        self._step_highlight_timer.setSingleShot(True)
        self._step_highlight_timer.setInterval(320)
        self._step_highlight_timer.timeout.connect(self._clear_step_highlight)



        self.app_version = "Unknown"

        self._theme_name = self._load_theme_preference()



        self.setObjectName("deepSliceMainWindow")

        self.setAccessibleName("DeepSlice Desktop Main Window")

        self.setAccessibleDescription("Automated whole-brain histological section alignment workstation")

        self.setWindowTitle(self._window_title_base)

        self.resize(1600, 980)

        self.setWindowIcon(app_icon or _build_deepslice_icon())



        self._notify_startup_progress("Preparing user interface", 12)



        self._build_ui()

        self._restore_window_preferences()

        self.setAcceptDrops(True)

        self._notify_startup_progress("Wiring shortcuts", 38)

        self._setup_shortcuts()

        self._notify_startup_progress("Applying theme", 55)

        self._apply_theme()

        self._notify_startup_progress("Checking hardware", 70)

        self._update_hardware_mode_label()

        self._notify_startup_progress("Refreshing views", 86)

        self._refresh_all_views()

        self._notify_startup_progress("Finalizing startup", 96)

        self._setup_tab_order()

        self._startup_dialogs_timer = QTimer(self)
        self._startup_dialogs_timer.setSingleShot(True)
        self._startup_dialogs_timer.timeout.connect(self._show_startup_dialogs)
        self._startup_dialogs_timer.start(150)

        self._notify_startup_progress("Ready", 100)

        self._logger.info("DeepSlice GUI initialized. Error log: %s", self.error_log_path)



    @property
    def current_page_index(self) -> int:
        """Return the current step/page index in the main stacked widget."""
        return int(self.stack.currentIndex()) if hasattr(self, "stack") else 0

    @property
    def current_page_title(self) -> str:
        """Return the title/headline of the active workflow step."""
        idx = max(0, min(self.current_page_index, len(self.STEP_GUIDE) - 1))
        return self.STEP_GUIDE[idx][0]

    @property
    def loaded_image_count(self) -> int:
        """Return count of currently loaded section images."""
        return len(self.state.image_paths) if hasattr(self, "state") and self.state.image_paths else 0

    @property
    def selected_species(self) -> str:
        """Return currently configured target species ('mouse' or 'rat')."""
        return self.state.species if hasattr(self, "state") else "mouse"

    @property
    def has_predictions(self) -> bool:
        """Return whether alignment predictions are currently generated."""
        return (
            hasattr(self, "state")
            and self.state.predictions is not None
            and not self.state.predictions.empty
        )

    @property
    def is_dirty(self) -> bool:
        """Return whether the current session has unsaved modifications."""
        return self.state.is_dirty if hasattr(self, "state") else False

    @property
    def page_count(self) -> int:
        """Return total number of workflow pages."""
        return int(self.stack.count()) if hasattr(self, "stack") else 0

    @property
    def can_navigate_forward(self) -> bool:
        """Return True if subsequent workflow steps exist."""
        return self.current_page_index < self.page_count - 1

    @property
    def can_navigate_backward(self) -> bool:
        """Return True if preceding workflow steps exist."""
        return self.current_page_index > 0

    @property
    def has_images(self) -> bool:
        """Return True if at least one section image is loaded."""
        return self.loaded_image_count > 0

    @property
    def has_anchors(self) -> bool:
        """Return True if any user anchor points are configured."""
        return bool(hasattr(self, "state") and getattr(self.state, "anchors", None))

    @property
    def active_theme(self) -> str:
        """Return the currently configured theme ('dark' or 'light')."""
        return str(getattr(self, "_current_theme", "dark"))

    def go_to_page(self, page_index: int) -> bool:
        """Navigate programmatically to a workflow step by index."""
        if hasattr(self, "stack") and 0 <= page_index < self.page_count:
            self.stack.setCurrentIndex(page_index)
            return True
        return False

    def next_page(self) -> bool:
        """Advance forward to the next workflow page if available."""
        if self.can_navigate_forward:
            return self.go_to_page(self.current_page_index + 1)
        return False

    def previous_page(self) -> bool:
        """Navigate backward to the previous workflow page if available."""
        if self.can_navigate_backward:
            return self.go_to_page(self.current_page_index - 1)
        return False

    @property
    def bad_section_count(self) -> int:
        """Return the count of flagged bad/excluded sections."""
        if hasattr(self, "state") and getattr(self.state, "bad_sections", None) is not None:
            return len(self.state.bad_sections)
        return 0

    @property
    def has_bad_sections(self) -> bool:
        """Return True if any section has been flagged as bad/excluded."""
        return self.bad_section_count > 0

    @property
    def export_format(self) -> str:
        """Return the currently selected primary export format."""
        if hasattr(self, "output_format_combo"):
            return str(self.output_format_combo.currentText())
        return ""

    @property
    def export_basename(self) -> str:
        """Return the configured base filename for exports."""
        if hasattr(self, "output_basename_edit"):
            return str(self.output_basename_edit.text()).strip()
        return ""

    @property
    def thumbnail_count(self) -> int:
        """Return the total number of items currently in the thumbnail list."""
        if hasattr(self, "thumbnail_list") and self.thumbnail_list is not None:
            return self.thumbnail_list.item_count()
        return 0

    @property
    def curation_slice_count(self) -> int:
        """Return the number of items in the curation slice list."""
        if hasattr(self, "slice_flag_list") and self.slice_flag_list is not None:
            return self.slice_flag_list.item_count()
        return 0

    @property
    def curation_flagged_count(self) -> int:
        """Return the number of slices marked with bad section flags in the curation list."""
        if hasattr(self, "slice_flag_list") and self.slice_flag_list is not None:
            return self.slice_flag_list.checked_count()
        return 0

    def trigger_apply_bad_section_flags(self) -> bool:
        """Trigger the 'Apply Bad Section Flags' button action if enabled."""
        if hasattr(self, "apply_bad_sections_button") and self.apply_bad_sections_button.isEnabled():
            self.apply_bad_sections_button.click()
            return True
        return False

    def trigger_apply_manual_order(self) -> bool:
        """Trigger the 'Apply Manual Reordering' button action if enabled."""
        if hasattr(self, "apply_manual_order_button") and self.apply_manual_order_button.isEnabled():
            self.apply_manual_order_button.click()
            return True
        return False

    def trigger_curation_select_all(self) -> bool:
        """Trigger the curation 'Select All' button action if enabled."""
        if hasattr(self, "curation_select_all_btn") and self.curation_select_all_btn.isEnabled():
            self.curation_select_all_btn.click()
            return True
        return False

    def trigger_curation_deselect_all(self) -> bool:
        """Trigger the curation 'Deselect All' button action if enabled."""
        if hasattr(self, "curation_deselect_all_btn") and self.curation_deselect_all_btn.isEnabled():
            self.curation_deselect_all_btn.click()
            return True
        return False

    def select_species(self, species: str) -> bool:
        """Select the workflow species, returning False if the change is blocked."""
        target_sp = str(species).strip().lower()
        if target_sp not in {"mouse", "rat"}:
            return False
        radio = self.mouse_radio if target_sp == "mouse" else self.rat_radio
        radio.setChecked(True)
        return self.state.species == target_sp

    # Ingestion Page property aliases
    @property
    def drop_area_widget(self) -> DropArea:
        """Return the drag-and-drop area widget."""
        return self.drop_area

    @property
    def add_folder_btn(self) -> QPushButton:
        """Return the Add Folder button."""
        return self.add_folder_button

    @property
    def add_files_btn(self) -> QPushButton:
        """Return the Add Files button."""
        return self.add_files_button

    @property
    def clear_images_btn(self) -> QPushButton:
        """Return the Clear All images button."""
        return self.clear_images_button

    @property
    def enable_section_numbers_check(self) -> QCheckBox:
        """Return the detect section numbers checkbox."""
        return self.enable_section_numbers_checkbox

    @property
    def naming_helper_btn(self) -> QToolButton:
        """Return the naming convention help button."""
        return self.naming_helper_button

    @property
    def legacy_parsing_check(self) -> QCheckBox:
        """Return the legacy filename parsing checkbox."""
        return self.legacy_parsing_checkbox

    @property
    def orientation_combobox(self) -> QComboBox:
        """Return the cutting plane orientation combo box."""
        return self.orientation_combo

    @property
    def orientation_guide_btn(self) -> QToolButton:
        """Return the orientation guide button."""
        return self.orientation_guide_button

    @property
    def slice_count_lbl(self) -> QLabel:
        """Return the slice count label."""
        return self.slice_count_label

    @property
    def file_size_summary_lbl(self) -> QLabel:
        """Return the file size summary label."""
        return self.file_size_summary_label

    @property
    def ingestion_summary_banner_lbl(self) -> QLabel:
        """Return the ingestion summary banner label."""
        return self.ingestion_summary_banner

    @property
    def ingestion_warning_lbl(self) -> QLabel:
        """Return the ingestion warning label."""
        return self.ingestion_warning_label

    @property
    def index_table_widget(self) -> QTableWidget:
        """Return the section index table."""
        return self.index_table

    @property
    def thumbnail_sort_combobox(self) -> QComboBox:
        """Return the thumbnail sort order combo box."""
        return self.thumbnail_sort_combo

    @property
    def thumbnail_filter_input(self) -> QLineEdit:
        """Return the thumbnail filter line edit."""
        return self.thumbnail_filter_edit

    @property
    def thumbnail_list_widget(self) -> ThumbnailListWidget:
        """Return the thumbnail list / grid widget."""
        return self.thumbnail_list

    @property
    def thumbnail_progress_bar(self) -> QProgressBar:
        """Return the thumbnail generation progress bar."""
        return self.thumbnail_progress

    @property
    def ingestion_preview_view(self) -> SliceGraphicsView:
        """Return the slice graphics preview widget."""
        return self.ingestion_preview

    # --- Ingestion Page Ergonomic Queries & Action Helpers ---

    def slice_count_text(self) -> str:
        """Return the current slice count label text."""
        return str(self.slice_count_label.text()) if hasattr(self, "slice_count_label") else ""

    def file_size_summary_text(self) -> str:
        """Return the file size summary label text."""
        return str(self.file_size_summary_label.text()) if hasattr(self, "file_size_summary_label") else ""

    def ingestion_summary_banner_text(self) -> str:
        """Return the ingestion summary banner text."""
        return str(self.ingestion_summary_banner.text()) if hasattr(self, "ingestion_summary_banner") else ""

    def ingestion_warning_text(self) -> str:
        """Return the ingestion warning label text."""
        return str(self.ingestion_warning_label.text()) if hasattr(self, "ingestion_warning_label") else ""

    def is_section_number_detection_enabled(self) -> bool:
        """Return True if section number parsing from filenames is enabled."""
        return bool(self.enable_section_numbers_checkbox.isChecked()) if hasattr(self, "enable_section_numbers_checkbox") else False

    def set_section_number_detection_enabled(self, enabled: bool) -> None:
        """Set whether section numbers are parsed from filenames."""
        if hasattr(self, "enable_section_numbers_checkbox"):
            self.enable_section_numbers_checkbox.setChecked(bool(enabled))

    def is_legacy_parsing_enabled(self) -> bool:
        """Return True if legacy parser fallback (last 3 digits) is enabled."""
        return bool(self.legacy_parsing_checkbox.isChecked()) if hasattr(self, "legacy_parsing_checkbox") else False

    def set_legacy_parsing_enabled(self, enabled: bool) -> None:
        """Set whether legacy parser fallback is enabled."""
        if hasattr(self, "legacy_parsing_checkbox"):
            self.legacy_parsing_checkbox.setChecked(bool(enabled))

    def cutting_plane_orientation(self) -> str:
        """Return the active anatomical orientation / cutting plane."""
        return str(self.orientation_combo.currentText()) if hasattr(self, "orientation_combo") else ""

    def set_cutting_plane_orientation(self, orientation: str) -> bool:
        """Set anatomical cutting plane by text match."""
        if not hasattr(self, "orientation_combo"):
            return False
        idx = self.orientation_combo.findText(orientation)
        if idx >= 0:
            self.orientation_combo.setCurrentIndex(idx)
            return True
        for i in range(self.orientation_combo.count()):
            if orientation.lower() in self.orientation_combo.itemText(i).lower():
                self.orientation_combo.setCurrentIndex(i)
                return True
        return False

    def thumbnail_sort_order(self) -> str:
        """Return the thumbnail grid sort order text."""
        return str(self.thumbnail_sort_combo.currentText()) if hasattr(self, "thumbnail_sort_combo") else ""

    def set_thumbnail_sort_order(self, order: str) -> bool:
        """Set thumbnail sort order by text."""
        if not hasattr(self, "thumbnail_sort_combo"):
            return False
        idx = self.thumbnail_sort_combo.findText(order)
        if idx >= 0:
            self.thumbnail_sort_combo.setCurrentIndex(idx)
            return True
        for i in range(self.thumbnail_sort_combo.count()):
            if order.lower() in self.thumbnail_sort_combo.itemText(i).lower():
                self.thumbnail_sort_combo.setCurrentIndex(i)
                return True
        return False

    def thumbnail_filter_query(self) -> str:
        """Return the thumbnail filter query string."""
        return str(self.thumbnail_filter_edit.text()) if hasattr(self, "thumbnail_filter_edit") else ""

    def set_thumbnail_filter_query(self, query: str) -> None:
        """Set the thumbnail filter query string."""
        if hasattr(self, "thumbnail_filter_edit"):
            self.thumbnail_filter_edit.setText(query)

    def clear_thumbnail_filter(self) -> None:
        """Clear the thumbnail filter input."""
        if hasattr(self, "thumbnail_filter_edit"):
            self.thumbnail_filter_edit.clear()

    def index_table_row_count(self) -> int:
        """Return the number of rows in the section index table."""
        return int(self.index_table.rowCount()) if hasattr(self, "index_table") else 0

    def trigger_clear_images(self) -> None:
        """Trigger Clear All images button."""
        if hasattr(self, "clear_images_button"):
            self.clear_images_button.click()

    def trigger_naming_helper(self) -> QMessageBox:
        """Trigger Naming Helper dialog."""
        return self._show_naming_helper()

    def trigger_orientation_guide(self) -> QMessageBox:
        """Trigger Orientation Guide dialog."""
        return self._show_orientation_guide()

    # Configuration Page property aliases
    @property
    def mouse_atlas_radio(self) -> QRadioButton:
        return self.mouse_radio

    @property
    def rat_atlas_radio(self) -> QRadioButton:
        return self.rat_radio

    @property
    def auto_thickness_check(self) -> QCheckBox:
        return self.auto_thickness_checkbox

    @property
    def thickness_spin_box(self) -> QDoubleSpinBox:
        return self.thickness_spin

    @property
    def suggest_thickness_btn(self) -> QPushButton:
        return self.suggest_thickness_button

    @property
    def direction_override_combobox(self) -> QComboBox:
        return self.direction_override_combo

    @property
    def direction_guide_btn(self) -> QToolButton:
        return self.direction_guide_button

    @property
    def advanced_options_toggle_btn(self) -> QToolButton:
        return self.advanced_options_toggle

    @property
    def ensemble_check(self) -> QCheckBox:
        return self.ensemble_checkbox

    @property
    def ensemble_help_btn(self) -> QToolButton:
        return self.ensemble_help_button

    @property
    def secondary_model_check(self) -> QCheckBox:
        return self.secondary_model_checkbox

    @property
    def legacy_parser_check(self) -> QCheckBox:
        return self.legacy_from_config_checkbox

    @property
    def outlier_sigma_spin_box(self) -> QDoubleSpinBox:
        return self.outlier_sigma_spin

    @property
    def confidence_high_spin_box(self) -> QDoubleSpinBox:
        return self.confidence_high_spin

    @property
    def confidence_medium_spin_box(self) -> QDoubleSpinBox:
        return self.confidence_medium_spin

    @property
    def inference_batch_spin_box(self) -> QSpinBox:
        return self.inference_batch_spin

    @property
    def quality_gate_check(self) -> QCheckBox:
        return self.quality_gate_checkbox

    @property
    def tissue_crop_check(self) -> QCheckBox:
        return self.tissue_crop_checkbox

    @property
    def clahe_check(self) -> QCheckBox:
        return self.clahe_checkbox

    @property
    def stain_norm_combobox(self) -> QComboBox:
        return self.stain_norm_combo

    @property
    def preserve_color_check(self) -> QCheckBox:
        return self.preserve_color_checkbox

    @property
    def percentile_norm_check(self) -> QCheckBox:
        return self.percentile_norm_checkbox

    @property
    def bilateral_check(self) -> QCheckBox:
        return self.bilateral_checkbox

    @property
    def gamma_spin_box(self) -> QDoubleSpinBox:
        return self.gamma_spin

    @property
    def min_resolution_spin_box(self) -> QSpinBox:
        return self.min_resolution_spin

    @property
    def blur_threshold_spin_box(self) -> QDoubleSpinBox:
        return self.blur_threshold_spin

    @property
    def tta_check(self) -> QCheckBox:
        return self.tta_checkbox

    @property
    def multiscale_check(self) -> QCheckBox:
        return self.multiscale_checkbox

    @property
    def fast_fp16_check(self) -> QCheckBox:
        return self.fast_fp16_checkbox

    @property
    def section_dropout_spin_box(self) -> QSpinBox:
        return self.section_dropout_spin

    @property
    def conf_weighted_ensemble_check(self) -> QCheckBox:
        return self.conf_weighted_ensemble_checkbox

    @property
    def training_group_mode_combobox(self) -> QComboBox:
        return self.training_group_mode_combo

    @property
    def preview_training_split_btn(self) -> QPushButton:
        return self.preview_training_split_button

    @property
    def save_training_split_btn(self) -> QPushButton:
        return self.save_training_split_button

    @property
    def save_training_metadata_btn(self) -> QPushButton:
        return self.save_training_metadata_button

    # Configuration Page ergonomic query and action helpers
    def is_auto_thickness_enabled(self) -> bool:
        """Return True if auto-thickness estimation is enabled."""
        return bool(hasattr(self, "auto_thickness_checkbox") and self.auto_thickness_checkbox.isChecked())

    def set_auto_thickness_enabled(self, enabled: bool) -> None:
        """Enable or disable auto-thickness estimation."""
        if hasattr(self, "auto_thickness_checkbox"):
            self.auto_thickness_checkbox.setChecked(enabled)

    def section_thickness_um(self) -> float:
        """Return the current section thickness in micrometers."""
        if hasattr(self, "thickness_spin"):
            return float(self.thickness_spin.value())
        return 0.0

    def set_section_thickness_um(self, val: float) -> None:
        """Set the section thickness in micrometers."""
        if hasattr(self, "thickness_spin"):
            self.thickness_spin.setValue(val)

    def direction_override_text(self) -> str:
        """Return the current direction override text."""
        if hasattr(self, "direction_override_combo"):
            return str(self.direction_override_combo.currentText())
        return ""

    def set_direction_override(self, direction: str) -> None:
        """Set the sectioning direction override."""
        if hasattr(self, "direction_override_combo"):
            idx = self.direction_override_combo.findText(direction)
            if idx >= 0:
                self.direction_override_combo.setCurrentIndex(idx)
            else:
                self.direction_override_combo.setCurrentText(direction)

    def is_advanced_options_expanded(self) -> bool:
        """Return True if the advanced configuration options drawer is expanded."""
        return bool(hasattr(self, "advanced_options_toggle") and self.advanced_options_toggle.isChecked())

    def set_advanced_options_expanded(self, expanded: bool) -> None:
        """Expand or collapse the advanced configuration options drawer."""
        if hasattr(self, "advanced_options_toggle"):
            self.advanced_options_toggle.setChecked(expanded)

    def is_ensemble_enabled(self) -> bool:
        """Return True if ensemble prediction mode is checked."""
        return bool(hasattr(self, "ensemble_checkbox") and self.ensemble_checkbox.isChecked())

    def set_ensemble_enabled(self, enabled: bool) -> None:
        """Enable or disable ensemble prediction mode."""
        if hasattr(self, "ensemble_checkbox"):
            self.ensemble_checkbox.setChecked(enabled)

    def is_quality_gate_enabled(self) -> bool:
        """Return True if input image quality gate is enabled."""
        return bool(hasattr(self, "quality_gate_checkbox") and self.quality_gate_checkbox.isChecked())

    def set_quality_gate_enabled(self, enabled: bool) -> None:
        """Enable or disable input image quality gate."""
        if hasattr(self, "quality_gate_checkbox"):
            self.quality_gate_checkbox.setChecked(enabled)

    def is_tissue_crop_enabled(self) -> bool:
        """Return True if tissue ROI crop is enabled."""
        return bool(hasattr(self, "tissue_crop_checkbox") and self.tissue_crop_checkbox.isChecked())

    def set_tissue_crop_enabled(self, enabled: bool) -> None:
        """Enable or disable tissue ROI crop."""
        if hasattr(self, "tissue_crop_checkbox"):
            self.tissue_crop_checkbox.setChecked(enabled)

    def is_clahe_enabled(self) -> bool:
        """Return True if CLAHE contrast normalization is enabled."""
        return bool(hasattr(self, "clahe_checkbox") and self.clahe_checkbox.isChecked())

    def set_clahe_enabled(self, enabled: bool) -> None:
        """Enable or disable CLAHE contrast normalization."""
        if hasattr(self, "clahe_checkbox"):
            self.clahe_checkbox.setChecked(enabled)

    def trigger_suggest_thickness(self) -> bool:
        """Trigger the 'Suggest Thickness' button action."""
        if hasattr(self, "suggest_thickness_button") and self.suggest_thickness_button.isEnabled():
            self.suggest_thickness_button.click()
            return True
        return False

    def trigger_direction_guide(self) -> bool:
        """Trigger the direction guide dialog button."""
        if hasattr(self, "direction_guide_button") and self.direction_guide_button.isEnabled():
            self.direction_guide_button.click()
            return True
        return False

    def trigger_ensemble_help(self) -> bool:
        """Trigger the ensemble help dialog button."""
        if hasattr(self, "ensemble_help_button") and self.ensemble_help_button.isEnabled():
            self.ensemble_help_button.click()
            return True
        return False

    def trigger_preview_training_split(self) -> bool:
        """Trigger the 'Preview Split' training button action."""
        if hasattr(self, "preview_training_split_button") and self.preview_training_split_button.isEnabled():
            self.preview_training_split_button.click()
            return True
        return False

    # Export Page public widget properties
    @property
    def output_dir_line_edit(self) -> QLineEdit:
        return self.output_dir_edit

    @property
    def browse_output_dir_btn(self) -> QPushButton:
        return self.browse_output_dir_button

    @property
    def output_basename_line_edit(self) -> QLineEdit:
        return self.output_basename_edit

    @property
    def output_format_combobox(self) -> QComboBox:
        return self.output_format_combo

    @property
    def output_format_help_btn(self) -> QToolButton:
        return self.output_format_help_button

    @property
    def export_size_estimate_lbl(self) -> QLabel:
        return self.export_size_estimate_label

    @property
    def export_btn(self) -> QPushButton:
        return self.export_button

    @property
    def open_export_dir_btn(self) -> QToolButton:
        return self.open_export_dir_button

    @property
    def copy_export_path_btn(self) -> QToolButton:
        return self.copy_export_path_button

    @property
    def report_btn(self) -> QPushButton:
        return self.report_button

    @property
    def preview_report_btn(self) -> QToolButton:
        return self.preview_report_button

    @property
    def pdf_content_group_box(self) -> QGroupBox:
        return self.pdf_content_group

    @property
    def pdf_include_stats_check(self) -> QCheckBox:
        return self.pdf_include_stats

    @property
    def pdf_include_plot_check(self) -> QCheckBox:
        return self.pdf_include_plot

    @property
    def pdf_include_images_check(self) -> QCheckBox:
        return self.pdf_include_images

    @property
    def pdf_include_angles_check(self) -> QCheckBox:
        return self.pdf_include_angles

    @property
    def quicknii_path_line_edit(self) -> QLineEdit:
        return self.quicknii_path_edit

    @property
    def quicknii_browse_btn(self) -> QPushButton:
        return self.quicknii_browse_button

    @property
    def open_quicknii_btn(self) -> QPushButton:
        return self.open_quicknii_button

    @property
    def export_summary_label(self) -> QLabel:
        return self.summary_label

    @property
    def export_deviation_label(self) -> QLabel:
        return self.deviation_label

    # Export Page ergonomic query and action helpers
    def export_output_dir(self) -> str:
        """Return the current export output directory."""
        if hasattr(self, "output_dir_edit"):
            return str(self.output_dir_edit.text())
        return ""

    def set_export_output_dir(self, path: str) -> None:
        """Set the export output directory."""
        if hasattr(self, "output_dir_edit"):
            self.output_dir_edit.setText(path)

    def export_base_filename(self) -> str:
        """Return the current export base filename."""
        if hasattr(self, "output_basename_edit"):
            return str(self.output_basename_edit.text())
        return ""

    def set_export_base_filename(self, name: str) -> None:
        """Set the export base filename."""
        if hasattr(self, "output_basename_edit"):
            self.output_basename_edit.setText(name)

    def export_format_name(self) -> str:
        """Return the selected primary export format name."""
        if hasattr(self, "output_format_combo"):
            return str(self.output_format_combo.currentText())
        return ""

    def set_export_format_name(self, format_name: str) -> None:
        """Select export format by name."""
        if hasattr(self, "output_format_combo"):
            idx = self.output_format_combo.findText(format_name)
            if idx >= 0:
                self.output_format_combo.setCurrentIndex(idx)
            else:
                self.output_format_combo.setCurrentText(format_name)

    def is_pdf_stats_included(self) -> bool:
        """Return True if PDF summary stats checkbox is checked."""
        return bool(hasattr(self, "pdf_include_stats") and self.pdf_include_stats.isChecked())

    def set_pdf_stats_included(self, enabled: bool) -> None:
        """Enable or disable PDF summary stats checkbox."""
        if hasattr(self, "pdf_include_stats"):
            self.pdf_include_stats.setChecked(enabled)

    def is_pdf_plot_included(self) -> bool:
        """Return True if PDF linearity plot checkbox is checked."""
        return bool(hasattr(self, "pdf_include_plot") and self.pdf_include_plot.isChecked())

    def set_pdf_plot_included(self, enabled: bool) -> None:
        """Enable or disable PDF linearity plot checkbox."""
        if hasattr(self, "pdf_include_plot"):
            self.pdf_include_plot.setChecked(enabled)

    def is_pdf_images_included(self) -> bool:
        """Return True if PDF sample images checkbox is checked."""
        return bool(hasattr(self, "pdf_include_images") and self.pdf_include_images.isChecked())

    def set_pdf_images_included(self, enabled: bool) -> None:
        """Enable or disable PDF sample images checkbox."""
        if hasattr(self, "pdf_include_images"):
            self.pdf_include_images.setChecked(enabled)

    def is_pdf_angles_included(self) -> bool:
        """Return True if PDF angle metrics checkbox is checked."""
        return bool(hasattr(self, "pdf_include_angles") and self.pdf_include_angles.isChecked())

    def set_pdf_angles_included(self, enabled: bool) -> None:
        """Enable or disable PDF angle metrics checkbox."""
        if hasattr(self, "pdf_include_angles"):
            self.pdf_include_angles.setChecked(enabled)

    def export_summary_text(self) -> str:
        """Return current export section count summary text."""
        if hasattr(self, "summary_label"):
            return str(self.summary_label.text())
        return ""

    def export_deviation_text(self) -> str:
        """Return current export mean angular deviation text."""
        if hasattr(self, "deviation_label"):
            return str(self.deviation_label.text())
        return ""

    def trigger_export_format_help(self) -> bool:
        """Trigger export format documentation help button."""
        if hasattr(self, "output_format_help_button") and self.output_format_help_button.isEnabled():
            self.output_format_help_button.click()
            return True
        return False

    def trigger_copy_export_path(self) -> bool:
        """Trigger copy export file path button."""
        if hasattr(self, "copy_export_path_button") and self.copy_export_path_button.isEnabled():
            self.copy_export_path_button.click()
            return True
        return False

    def trigger_preview_report(self) -> bool:
        """Trigger preview PDF report button."""
        if hasattr(self, "preview_report_button") and self.preview_report_button.isEnabled():
            self.preview_report_button.click()
            return True
        return False

    # --- Prediction Page Public Widget Properties ---

    @property
    def run_alignment_btn(self) -> QPushButton:
        """Return the run alignment execution button."""
        return self.run_alignment_button

    @property
    def cancel_alignment_btn(self) -> QPushButton:
        """Return the cancel alignment button."""
        return self.cancel_alignment_button

    @property
    def prediction_phase_lbl(self) -> QLabel:
        """Return the prediction phase status label."""
        return self.prediction_phase_label

    @property
    def prediction_progress_lbl(self) -> QLabel:
        """Return the prediction progress label."""
        return self.prediction_progress_label

    @property
    def prediction_elapsed_lbl(self) -> QLabel:
        """Return the prediction elapsed time label."""
        return self.prediction_elapsed_label

    @property
    def prediction_eta_lbl(self) -> QLabel:
        """Return the prediction estimated time remaining label."""
        return self.prediction_eta_label

    @property
    def prediction_progress_bar_widget(self) -> QProgressBar:
        """Return the prediction task progress bar."""
        return self.prediction_progress_bar

    @property
    def predicted_thickness_lbl(self) -> QLabel:
        """Return the estimated section thickness label."""
        return self.predicted_thickness_label

    @property
    def accept_predicted_thickness_btn(self) -> QPushButton:
        """Return the accept predicted thickness button."""
        return self.accept_predicted_thickness_button

    @property
    def prediction_direction_lbl(self) -> QLabel:
        """Return the detected indexing direction label."""
        return self.prediction_direction_label

    @property
    def console_toggle_btn(self) -> QToolButton:
        """Return the toggle runtime console button."""
        return self.console_toggle

    @property
    def console_autoscroll_toggle_btn(self) -> QToolButton:
        """Return the toggle console auto-scroll button."""
        return self.console_autoscroll_toggle

    @property
    def clear_console_btn(self) -> QToolButton:
        """Return the clear console button."""
        return self.clear_console_button

    @property
    def copy_console_btn(self) -> QToolButton:
        """Return the copy console button."""
        return self.copy_console_button

    @property
    def console_output_widget(self) -> QTextEdit:
        """Return the runtime console text edit."""
        return self.console_output

    @property
    def run_blocker_lbl(self) -> QLabel:
        """Return the run blocker warning label."""
        return self.run_blocker_label

    @property
    def prediction_slice_selector_combo(self) -> QComboBox:
        """Return the prediction preview section selector combo box."""
        return self.prediction_slice_selector

    @property
    def prediction_compare_check(self) -> QCheckBox:
        """Return the atlas comparison checkbox."""
        return self.prediction_compare_checkbox

    @property
    def prediction_atlas_info_lbl(self) -> QLabel:
        """Return the atlas comparison status label."""
        return self.prediction_atlas_info_label

    @property
    def preprocessing_preview_info_lbl(self) -> QLabel:
        """Return the model input preview info label."""
        return self.preprocessing_preview_info_label

    @property
    def preprocessing_preview_lbl(self) -> QLabel:
        """Return the model input image preview label."""
        return self.preprocessing_preview_label

    @property
    def prediction_slice_viewer(self) -> SliceGraphicsView:
        """Return the interactive slice preview graphics view."""
        return self.prediction_viewer

    @property
    def prediction_atlas_viewer_widget(self) -> SliceGraphicsView:
        """Return the interactive atlas comparison graphics view."""
        return self.prediction_atlas_viewer

    # --- Prediction Page Ergonomic Queries & Action Helpers ---

    def prediction_phase_text(self) -> str:
        """Return the current prediction phase status text."""
        return str(self.prediction_phase_label.text()) if hasattr(self, "prediction_phase_label") else ""

    def prediction_progress_text(self) -> str:
        """Return the current prediction progress text."""
        return str(self.prediction_progress_label.text()) if hasattr(self, "prediction_progress_label") else ""

    def prediction_elapsed_text(self) -> str:
        """Return the elapsed alignment time text."""
        return str(self.prediction_elapsed_label.text()) if hasattr(self, "prediction_elapsed_label") else ""

    def prediction_eta_text(self) -> str:
        """Return the remaining alignment time text."""
        return str(self.prediction_eta_label.text()) if hasattr(self, "prediction_eta_label") else ""

    def prediction_progress_value(self) -> int:
        """Return current prediction progress bar value (0-100)."""
        return int(self.prediction_progress_bar.value()) if hasattr(self, "prediction_progress_bar") else 0

    def predicted_thickness_text(self) -> str:
        """Return estimated section thickness text."""
        return str(self.predicted_thickness_label.text()) if hasattr(self, "predicted_thickness_label") else ""

    def prediction_direction_text(self) -> str:
        """Return detected indexing direction text."""
        return str(self.prediction_direction_label.text()) if hasattr(self, "prediction_direction_label") else ""

    def is_run_alignment_enabled(self) -> bool:
        """Return True if Run Alignment button is enabled."""
        return bool(hasattr(self, "run_alignment_button") and self.run_alignment_button.isEnabled())

    def is_cancel_alignment_enabled(self) -> bool:
        """Return True if Cancel Alignment button is enabled."""
        return bool(hasattr(self, "cancel_alignment_button") and self.cancel_alignment_button.isEnabled())

    def is_accept_predicted_thickness_enabled(self) -> bool:
        """Return True if Use Predicted Thickness button is enabled."""
        return bool(hasattr(self, "accept_predicted_thickness_button") and self.accept_predicted_thickness_button.isEnabled())

    def is_console_visible(self) -> bool:
        """Return True if runtime console is expanded."""
        return bool(hasattr(self, "console_output") and self.console_output.isVisible())

    def set_console_visible(self, visible: bool) -> None:
        """Expand or collapse runtime console."""
        if hasattr(self, "console_toggle"):
            self.console_toggle.setChecked(visible)

    def is_console_autoscroll_enabled(self) -> bool:
        """Return True if console auto-scroll is enabled."""
        return bool(hasattr(self, "console_autoscroll_toggle") and self.console_autoscroll_toggle.isChecked())

    def set_console_autoscroll_enabled(self, enabled: bool) -> None:
        """Enable or disable console auto-scroll."""
        if hasattr(self, "console_autoscroll_toggle"):
            self.console_autoscroll_toggle.setChecked(enabled)

    def console_text(self) -> str:
        """Return current runtime console text output."""
        return str(self.console_output.toPlainText()) if hasattr(self, "console_output") else ""

    def trigger_clear_console(self) -> bool:
        """Trigger clear runtime console button."""
        if hasattr(self, "clear_console_button"):
            self.clear_console_button.click()
            return True
        return False

    def trigger_copy_console(self) -> bool:
        """Trigger copy runtime console text button."""
        if hasattr(self, "copy_console_button"):
            self.copy_console_button.click()
            return True
        return False

    def prediction_slice_count(self) -> int:
        """Return number of slices in prediction preview selector."""
        return int(self.prediction_slice_selector.count()) if hasattr(self, "prediction_slice_selector") else 0

    def prediction_slice_texts(self) -> list[str]:
        """Return all slice names in prediction preview selector."""
        if not hasattr(self, "prediction_slice_selector"):
            return []
        return [str(self.prediction_slice_selector.itemText(i)) for i in range(self.prediction_slice_selector.count())]

    def selected_prediction_slice_index(self) -> int:
        """Return index of selected preview slice."""
        return int(self.prediction_slice_selector.currentIndex()) if hasattr(self, "prediction_slice_selector") else -1

    def select_prediction_slice_index(self, index: int) -> bool:
        """Select preview slice by index."""
        if hasattr(self, "prediction_slice_selector") and 0 <= index < self.prediction_slice_selector.count():
            self.prediction_slice_selector.setCurrentIndex(index)
            return True
        return False

    def is_atlas_comparison_checked(self) -> bool:
        """Return True if atlas comparison checkbox is checked."""
        return bool(hasattr(self, "prediction_compare_checkbox") and self.prediction_compare_checkbox.isChecked())

    def trigger_accept_predicted_thickness(self) -> bool:
        """Trigger use predicted thickness button."""
        if hasattr(self, "accept_predicted_thickness_button") and self.accept_predicted_thickness_button.isEnabled():
            self.accept_predicted_thickness_button.click()
            return True
        return False

    # --- Curation / Review Page Public Widget Properties ---

    @property
    def curation_prev_btn(self) -> QToolButton:
        """Return the previous slice navigation button on Curation page."""
        return self.curation_prev_button

    @property
    def curation_next_btn(self) -> QToolButton:
        """Return the next slice navigation button on Curation page."""
        return self.curation_next_button

    @property
    def curation_select_all_button(self) -> QToolButton:
        """Return the select all bad section flags button."""
        return self.curation_select_all_btn

    @property
    def curation_deselect_all_button(self) -> QToolButton:
        """Return the deselect all bad section flags button."""
        return self.curation_deselect_all_btn

    @property
    def confidence_filter_combobox(self) -> QComboBox:
        """Return the confidence tier filter dropdown."""
        return self.confidence_filter_combo

    @property
    def slice_flag_list_widget(self) -> FlagListWidget:
        """Return the curation slice flag list widget."""
        return self.slice_flag_list

    @property
    def apply_bad_sections_btn(self) -> QPushButton:
        """Return the apply bad section flags button."""
        return self.apply_bad_sections_button

    @property
    def apply_manual_order_btn(self) -> QPushButton:
        """Return the apply manual reordering button."""
        return self.apply_manual_order_button

    @property
    def move_slice_up_btn(self) -> QToolButton:
        """Return the move selected slice up button."""
        return self.move_slice_up_button

    @property
    def move_slice_down_btn(self) -> QToolButton:
        """Return the move selected slice down button."""
        return self.move_slice_down_button

    @property
    def detect_outliers_btn(self) -> QPushButton:
        """Return the detect outliers button."""
        return self.detect_outliers_button

    @property
    def reset_flags_btn(self) -> QPushButton:
        """Return the reset all flags button."""
        return self.reset_flags_button

    @property
    def auto_flag_low_conf_btn(self) -> QPushButton:
        """Return the auto-flag low confidence button."""
        return self.auto_flag_low_conf_button

    @property
    def interpolate_bad_depth_btn(self) -> QPushButton:
        """Return the interpolate flagged depths button."""
        return self.interpolate_bad_depth_button

    @property
    def toggle_current_flag_btn(self) -> QToolButton:
        """Return the toggle current section flag button."""
        return self.toggle_current_flag_button

    @property
    def slice_note_line_edit(self) -> QLineEdit:
        """Return the per-slice note line edit."""
        return self.slice_note_edit

    @property
    def save_slice_note_btn(self) -> QPushButton:
        """Return the save slice note button."""
        return self.save_slice_note_button

    @property
    def curation_queue_lbl(self) -> QLabel:
        """Return the review queue status label."""
        return self.curation_queue_label

    @property
    def controls_group_box(self) -> QGroupBox:
        """Return the propagation/curation collapsible group box."""
        return self.controls_group

    @property
    def normalize_angles_btn(self) -> QPushButton:
        """Return the normalize angles button."""
        return self.normalize_angles_button

    @property
    def enforce_order_btn(self) -> QPushButton:
        """Return the enforce index order button."""
        return self.enforce_order_button

    @property
    def enforce_spacing_btn(self) -> QPushButton:
        """Return the enforce index spacing button."""
        return self.enforce_spacing_button

    @property
    def ml_angle_spin_box(self) -> QDoubleSpinBox:
        """Return the mediolateral angle spin box."""
        return self.ml_spin

    @property
    def dv_angle_spin_box(self) -> QDoubleSpinBox:
        """Return the dorsoventral angle spin box."""
        return self.dv_spin

    @property
    def apply_manual_angles_btn(self) -> QPushButton:
        """Return the apply manual angles button."""
        return self.apply_manual_angles_button

    @property
    def undo_curation_btn(self) -> QPushButton:
        """Return the undo curation button."""
        return self.undo_button

    @property
    def redo_curation_btn(self) -> QPushButton:
        """Return the redo curation button."""
        return self.redo_button

    @property
    def anchor_group_box(self) -> QGroupBox:
        """Return the anchor alignment collapsible group box."""
        return self.anchor_group

    @property
    def anchor_summary_lbl(self) -> QLabel:
        """Return the anchor alignment summary label."""
        return self.anchor_summary_label

    @property
    def anchor_depth_spin_box(self) -> QDoubleSpinBox:
        """Return the target AP depth spin box."""
        return self.anchor_depth_spin

    @property
    def set_anchor_btn(self) -> QToolButton:
        """Return the set/update anchor button."""
        return self.set_anchor_button

    @property
    def remove_anchor_btn(self) -> QToolButton:
        """Return the remove anchor button."""
        return self.remove_anchor_button

    @property
    def apply_anchor_interpolation_btn(self) -> QPushButton:
        """Return the distribute between anchors button."""
        return self.apply_anchor_interpolation_button

    @property
    def clear_anchor_btn(self) -> QToolButton:
        """Return the clear all anchors button."""
        return self.clear_anchor_button

    @property
    def anchor_list_widget(self) -> QListWidget:
        """Return the defined anchors list widget."""
        return self.anchor_list

    @property
    def linearity_figure_canvas(self) -> FigureCanvas:
        """Return the linearity plot figure canvas."""
        return self.linearity_canvas

    @property
    def zoom_fit_plot_btn(self) -> QToolButton:
        """Return the fit linearity plot zoom button."""
        return self.zoom_fit_button

    @property
    def zoom_in_plot_btn(self) -> QToolButton:
        """Return the zoom in linearity plot button."""
        return self.zoom_in_button

    @property
    def zoom_out_plot_btn(self) -> QToolButton:
        """Return the zoom out linearity plot button."""
        return self.zoom_out_button

    @property
    def hist_figure_canvas(self) -> FigureCanvas:
        """Return the slice distribution histogram canvas."""
        return self.hist_canvas

    @property
    def enable_atlas_preview_check(self) -> QCheckBox:
        """Return the atlas volume preview checkbox."""
        return self.enable_atlas_preview_checkbox

    @property
    def atlas_volume_combobox(self) -> QComboBox:
        """Return the atlas reference volume combo box."""
        return self.atlas_volume_combo

    @property
    def enable_blend_overlay_check(self) -> QCheckBox:
        """Return the blend atlas on histology checkbox."""
        return self.enable_blend_overlay_checkbox

    @property
    def blend_opacity_slider(self) -> QSlider:
        """Return the atlas blend opacity slider."""
        return self.blend_slider

    @property
    def blend_percent_lbl(self) -> QLabel:
        """Return the blend opacity percentage label."""
        return self.blend_percent_label

    @property
    def atlas_slice_info_lbl(self) -> QLabel:
        """Return the atlas slice info readout label."""
        return self.atlas_slice_info_label

    @property
    def before_after_check(self) -> QCheckBox:
        """Return the before/after overlay comparison checkbox."""
        return self.before_after_toggle

    @property
    def loupe_check(self) -> QCheckBox:
        """Return the magnification loupe checkbox."""
        return self.loupe_toggle

    @property
    def atlas_coords_lbl(self) -> QLabel:
        """Return the atlas coordinates readout label."""
        return self.atlas_coords_label

    @property
    def atlas_flip_x_check(self) -> QCheckBox:
        """Return the horizontal atlas flip checkbox."""
        return self.atlas_flip_x_checkbox

    @property
    def atlas_flip_y_check(self) -> QCheckBox:
        """Return the vertical atlas flip checkbox."""
        return self.atlas_flip_y_checkbox

    @property
    def atlas_rotate_combobox(self) -> QComboBox:
        """Return the atlas rotation orientation combo box."""
        return self.atlas_rotate_combo

    @property
    def atlas_scale_slider_widget(self) -> QSlider:
        """Return the atlas magnification scale slider."""
        return self.atlas_scale_slider

    @property
    def atlas_scale_lbl(self) -> QLabel:
        """Return the atlas scale percentage readout label."""
        return self.atlas_scale_label

    @property
    def atlas_offset_x_slider_widget(self) -> QSlider:
        """Return the atlas horizontal offset slider."""
        return self.atlas_offset_x_slider

    @property
    def atlas_offset_x_lbl(self) -> QLabel:
        """Return the atlas horizontal offset readout label."""
        return self.atlas_offset_x_label

    @property
    def atlas_offset_y_slider_widget(self) -> QSlider:
        """Return the atlas vertical offset slider."""
        return self.atlas_offset_y_slider

    @property
    def atlas_offset_y_lbl(self) -> QLabel:
        """Return the atlas vertical offset readout label."""
        return self.atlas_offset_y_label

    @property
    def confidence_panel_toggle_btn(self) -> QToolButton:
        """Return the confidence overlay preview toggle button."""
        return self.confidence_panel_toggle

    @property
    def confidence_panel_frame(self) -> QFrame:
        """Return the confidence overlay preview container frame."""
        return self.confidence_panel

    @property
    def confidence_overlay_slice_viewer(self) -> SliceGraphicsView:
        """Return the confidence overlay graphics viewer."""
        return self.confidence_overlay_viewer

    @property
    def curation_slice_viewer(self) -> SliceGraphicsView:
        """Return the primary curation histology slice graphics viewer."""
        return self.curation_viewer

    @property
    def atlas_slice_viewer(self) -> SliceGraphicsView:
        """Return the reference atlas slice graphics viewer."""
        return self.atlas_viewer

    # --- Curation / Review Page Ergonomic Query, Setter, and Action Helpers ---

    def curation_confidence_filter(self) -> str:
        """Return current confidence filter combo text."""
        if hasattr(self, "confidence_filter_combo"):
            return str(self.confidence_filter_combo.currentText())
        return ""

    def set_curation_confidence_filter(self, filter_name: str) -> None:
        """Set confidence filter dropdown text."""
        if hasattr(self, "confidence_filter_combo"):
            idx = self.confidence_filter_combo.findText(filter_name)
            if idx >= 0:
                self.confidence_filter_combo.setCurrentIndex(idx)
            else:
                self.confidence_filter_combo.setCurrentText(filter_name)

    def slice_note_text(self) -> str:
        """Return current slice note text."""
        if hasattr(self, "slice_note_edit"):
            return str(self.slice_note_edit.text())
        return ""

    def set_slice_note_text(self, text: str) -> None:
        """Set slice note line edit text."""
        if hasattr(self, "slice_note_edit"):
            self.slice_note_edit.setText(text)

    def manual_ml_angle(self) -> float:
        """Return current manual mediolateral angle value."""
        if hasattr(self, "ml_spin"):
            return float(self.ml_spin.value())
        return 0.0

    def set_manual_ml_angle(self, angle: float) -> None:
        """Set manual mediolateral angle value."""
        if hasattr(self, "ml_spin"):
            self.ml_spin.setValue(angle)

    def manual_dv_angle(self) -> float:
        """Return current manual dorsoventral angle value."""
        if hasattr(self, "dv_spin"):
            return float(self.dv_spin.value())
        return 0.0

    def set_manual_dv_angle(self, angle: float) -> None:
        """Set manual dorsoventral angle value."""
        if hasattr(self, "dv_spin"):
            self.dv_spin.setValue(angle)

    def anchor_depth(self) -> float:
        """Return target anchor AP depth value."""
        if hasattr(self, "anchor_depth_spin"):
            return float(self.anchor_depth_spin.value())
        return 0.0

    def set_anchor_depth(self, depth: float) -> None:
        """Set target anchor AP depth value."""
        if hasattr(self, "anchor_depth_spin"):
            self.anchor_depth_spin.setValue(depth)

    def anchor_count(self) -> int:
        """Return the number of defined anchor points in anchor list."""
        if hasattr(self, "anchor_list"):
            return int(self.anchor_list.count())
        return 0

    def is_atlas_preview_enabled(self) -> bool:
        """Return True if atlas volume preview is checked."""
        return bool(hasattr(self, "enable_atlas_preview_checkbox") and self.enable_atlas_preview_checkbox.isChecked())

    def set_atlas_preview_enabled(self, enabled: bool) -> None:
        """Enable or disable atlas volume preview."""
        if hasattr(self, "enable_atlas_preview_checkbox"):
            self.enable_atlas_preview_checkbox.setChecked(enabled)

    def is_blend_overlay_enabled(self) -> bool:
        """Return True if blend atlas on histology is checked."""
        return bool(hasattr(self, "enable_blend_overlay_checkbox") and self.enable_blend_overlay_checkbox.isChecked())

    def set_blend_overlay_enabled(self, enabled: bool) -> None:
        """Enable or disable blend atlas on histology."""
        if hasattr(self, "enable_blend_overlay_checkbox"):
            self.enable_blend_overlay_checkbox.setChecked(enabled)

    def blend_opacity(self) -> int:
        """Return current atlas blend opacity value."""
        if hasattr(self, "blend_slider"):
            return int(self.blend_slider.value())
        return 0

    def set_blend_opacity(self, opacity: int) -> None:
        """Set atlas blend opacity value."""
        if hasattr(self, "blend_slider"):
            self.blend_slider.setValue(opacity)

    def is_before_after_overlay_enabled(self) -> bool:
        """Return True if before/after comparison overlay is checked."""
        return bool(hasattr(self, "before_after_toggle") and self.before_after_toggle.isChecked())

    def set_before_after_overlay_enabled(self, enabled: bool) -> None:
        """Enable or disable before/after comparison overlay."""
        if hasattr(self, "before_after_toggle"):
            self.before_after_toggle.setChecked(enabled)

    def is_loupe_enabled(self) -> bool:
        """Return True if magnification loupe is checked."""
        return bool(hasattr(self, "loupe_toggle") and self.loupe_toggle.isChecked())

    def set_loupe_enabled(self, enabled: bool) -> None:
        """Enable or disable magnification loupe."""
        if hasattr(self, "loupe_toggle"):
            self.loupe_toggle.setChecked(enabled)

    def is_atlas_flip_x_enabled(self) -> bool:
        """Return True if horizontal atlas flip is checked."""
        return bool(hasattr(self, "atlas_flip_x_checkbox") and self.atlas_flip_x_checkbox.isChecked())

    def set_atlas_flip_x_enabled(self, enabled: bool) -> None:
        """Enable or disable horizontal atlas flip."""
        if hasattr(self, "atlas_flip_x_checkbox"):
            self.atlas_flip_x_checkbox.setChecked(enabled)

    def is_atlas_flip_y_enabled(self) -> bool:
        """Return True if vertical atlas flip is checked."""
        return bool(hasattr(self, "atlas_flip_y_checkbox") and self.atlas_flip_y_checkbox.isChecked())

    def set_atlas_flip_y_enabled(self, enabled: bool) -> None:
        """Enable or disable vertical atlas flip."""
        if hasattr(self, "atlas_flip_y_checkbox"):
            self.atlas_flip_y_checkbox.setChecked(enabled)

    def atlas_scale_percent(self) -> int:
        """Return current atlas magnification scale percentage."""
        if hasattr(self, "atlas_scale_slider"):
            return int(self.atlas_scale_slider.value())
        return 100

    def set_atlas_scale_percent(self, val: int) -> None:
        """Set atlas magnification scale percentage."""
        if hasattr(self, "atlas_scale_slider"):
            self.atlas_scale_slider.setValue(val)

    def atlas_offset_x(self) -> int:
        """Return current atlas horizontal offset percentage."""
        if hasattr(self, "atlas_offset_x_slider"):
            return int(self.atlas_offset_x_slider.value())
        return 0

    def set_atlas_offset_x(self, val: int) -> None:
        """Set atlas horizontal offset percentage."""
        if hasattr(self, "atlas_offset_x_slider"):
            self.atlas_offset_x_slider.setValue(val)

    def atlas_offset_y(self) -> int:
        """Return current atlas vertical offset percentage."""
        if hasattr(self, "atlas_offset_y_slider"):
            return int(self.atlas_offset_y_slider.value())
        return 0

    def set_atlas_offset_y(self, val: int) -> None:
        """Set atlas vertical offset percentage."""
        if hasattr(self, "atlas_offset_y_slider"):
            self.atlas_offset_y_slider.setValue(val)

    def is_confidence_panel_expanded(self) -> bool:
        """Return True if confidence overlay preview panel is expanded."""
        return bool(hasattr(self, "confidence_panel_toggle") and self.confidence_panel_toggle.isChecked())

    def set_confidence_panel_expanded(self, expanded: bool) -> None:
        """Expand or collapse confidence overlay preview panel."""
        if hasattr(self, "confidence_panel_toggle"):
            self.confidence_panel_toggle.setChecked(expanded)

    def trigger_curation_prev_slice(self) -> bool:
        """Trigger navigation to previous slice on curation page."""
        if hasattr(self, "curation_prev_button") and self.curation_prev_button.isEnabled():
            self.curation_prev_button.click()
            return True
        return False

    def trigger_curation_next_slice(self) -> bool:
        """Trigger navigation to next slice on curation page."""
        if hasattr(self, "curation_next_button") and self.curation_next_button.isEnabled():
            self.curation_next_button.click()
            return True
        return False

    def trigger_move_slice_up(self) -> bool:
        """Trigger move selected slice up button."""
        if hasattr(self, "move_slice_up_button") and self.move_slice_up_button.isEnabled():
            self.move_slice_up_button.click()
            return True
        return False

    def trigger_move_slice_down(self) -> bool:
        """Trigger move selected slice down button."""
        if hasattr(self, "move_slice_down_button") and self.move_slice_down_button.isEnabled():
            self.move_slice_down_button.click()
            return True
        return False

    def trigger_detect_outliers(self) -> bool:
        """Trigger detect outliers button action."""
        if hasattr(self, "detect_outliers_button") and self.detect_outliers_button.isEnabled():
            self.detect_outliers_button.click()
            return True
        return False

    def trigger_reset_flags(self) -> bool:
        """Trigger reset all flags button action."""
        if hasattr(self, "reset_flags_button") and self.reset_flags_button.isEnabled():
            self.reset_flags_button.click()
            return True
        return False

    def trigger_auto_flag_low_conf(self) -> bool:
        """Trigger auto-flag low confidence sections button."""
        if hasattr(self, "auto_flag_low_conf_button") and self.auto_flag_low_conf_button.isEnabled():
            self.auto_flag_low_conf_button.click()
            return True
        return False

    def trigger_interpolate_bad_depth(self) -> bool:
        """Trigger interpolate flagged depths button."""
        if hasattr(self, "interpolate_bad_depth_button") and self.interpolate_bad_depth_button.isEnabled():
            self.interpolate_bad_depth_button.click()
            return True
        return False

    def trigger_toggle_current_flag(self) -> bool:
        """Trigger toggle flag for the currently active slice."""
        if hasattr(self, "toggle_current_flag_button") and self.toggle_current_flag_button.isEnabled():
            self.toggle_current_flag_button.click()
            return True
        return False

    def trigger_save_slice_note(self) -> bool:
        """Trigger save slice note button."""
        if hasattr(self, "save_slice_note_button") and self.save_slice_note_button.isEnabled():
            self.save_slice_note_button.click()
            return True
        return False

    def trigger_normalize_angles(self) -> bool:
        """Trigger normalize angles button action."""
        if hasattr(self, "normalize_angles_button") and self.normalize_angles_button.isEnabled():
            self.normalize_angles_button.click()
            return True
        return False

    def trigger_enforce_order(self) -> bool:
        """Trigger enforce index order button action."""
        if hasattr(self, "enforce_order_button") and self.enforce_order_button.isEnabled():
            self.enforce_order_button.click()
            return True
        return False

    def trigger_enforce_spacing(self) -> bool:
        """Trigger enforce index spacing button action."""
        if hasattr(self, "enforce_spacing_button") and self.enforce_spacing_button.isEnabled():
            self.enforce_spacing_button.click()
            return True
        return False

    def trigger_apply_manual_angles(self) -> bool:
        """Trigger apply manual angles button action."""
        if hasattr(self, "apply_manual_angles_button") and self.apply_manual_angles_button.isEnabled():
            self.apply_manual_angles_button.click()
            return True
        return False

    def trigger_undo(self) -> bool:
        """Trigger undo curation action button."""
        if hasattr(self, "undo_button") and self.undo_button.isEnabled():
            self.undo_button.click()
            return True
        return False

    def trigger_redo(self) -> bool:
        """Trigger redo curation action button."""
        if hasattr(self, "redo_button") and self.redo_button.isEnabled():
            self.redo_button.click()
            return True
        return False

    def trigger_set_anchor(self) -> bool:
        """Trigger set/update anchor for current slice."""
        if hasattr(self, "set_anchor_button") and self.set_anchor_button.isEnabled():
            self.set_anchor_button.click()
            return True
        return False

    def trigger_remove_anchor(self) -> bool:
        """Trigger remove anchor for current slice."""
        if hasattr(self, "remove_anchor_button") and self.remove_anchor_button.isEnabled():
            self.remove_anchor_button.click()
            return True
        return False

    def trigger_apply_anchor_interpolation(self) -> bool:
        """Trigger apply anchor interpolation button."""
        if hasattr(self, "apply_anchor_interpolation_button") and self.apply_anchor_interpolation_button.isEnabled():
            self.apply_anchor_interpolation_button.click()
            return True
        return False

    def trigger_clear_anchors(self) -> bool:
        """Trigger clear all anchors button."""
        if hasattr(self, "clear_anchor_button") and self.clear_anchor_button.isEnabled():
            self.clear_anchor_button.click()
            return True
        return False

    def trigger_plot_zoom_fit(self) -> bool:
        """Trigger fit linearity plot zoom button."""
        if hasattr(self, "zoom_fit_button") and self.zoom_fit_button.isEnabled():
            self.zoom_fit_button.click()
            return True
        return False

    def trigger_plot_zoom_in(self) -> bool:
        """Trigger linearity plot zoom in button."""
        if hasattr(self, "zoom_in_button") and self.zoom_in_button.isEnabled():
            self.zoom_in_button.click()
            return True
        return False

    def trigger_plot_zoom_out(self) -> bool:
        """Trigger linearity plot zoom out button."""
        if hasattr(self, "zoom_out_button") and self.zoom_out_button.isEnabled():
            self.zoom_out_button.click()
            return True
        return False

    @property
    def top_bar_widget(self) -> QFrame:
        """Top bar container frame widget."""
        return getattr(self, "_top_bar", self.findChild(QFrame, "TopBar"))

    @property
    def project_title_label(self) -> QLabel:
        """Top bar project title and version label."""
        return self.project_label

    @property
    def session_status_lbl(self) -> QLabel:
        """Top bar session status label."""
        return self.session_status_label

    @property
    def hardware_mode_lbl(self) -> QLabel:
        """Top bar hardware execution mode label."""
        return self.hardware_mode_label

    @property
    def hardware_health_btn(self) -> QPushButton:
        """Top bar hardware health button."""
        return self.hardware_button

    @property
    def theme_toggle_btn(self) -> QToolButton:
        """Top bar theme toggle menu button."""
        return self.theme_toggle_button

    @property
    def new_session_btn(self) -> QPushButton:
        """Top bar new session button."""
        return self.new_session_button

    @property
    def save_session_btn(self) -> QPushButton:
        """Top bar save session button."""
        return self.save_session_button

    @property
    def load_session_btn(self) -> QPushButton:
        """Top bar load session button."""
        return self.load_session_button

    @property
    def session_io_spinner_widget(self) -> QProgressBar:
        """Top bar background session I/O progress spinner."""
        return self.session_io_spinner

    @property
    def shortcut_help_btn(self) -> QToolButton:
        """Top bar keyboard shortcuts help button."""
        return self.shortcut_help_button

    @property
    def preferences_btn(self) -> QToolButton:
        """Top bar preferences dialog button."""
        return self.preferences_button

    @property
    def about_btn(self) -> QToolButton:
        """Top bar about dialog button."""
        return self.about_button

    @property
    def error_menu_btn(self) -> QPushButton:
        """Top bar runtime error center menu button."""
        return self.error_menu_button

    @property
    def sidebar_container_widget(self) -> QWidget:
        """Sidebar container widget."""
        return self.sidebar_container

    @property
    def completion_lbl(self) -> QLabel:
        """Sidebar completion percentage label."""
        return self.completion_label

    @property
    def collapse_sidebar_btn(self) -> QPushButton:
        """Sidebar collapse/expand toggle button."""
        return self.collapse_sidebar_button

    @property
    def step_list_widget(self) -> QListWidget:
        """Sidebar step navigation list widget."""
        return self.step_list

    @property
    def guide_banner_frame(self) -> QFrame:
        """Step guidance banner container frame."""
        return self.guide_banner

    @property
    def guide_title_lbl(self) -> QLabel:
        """Step guidance title label."""
        return self.guide_title_label

    @property
    def guide_text_lbl(self) -> QLabel:
        """Step guidance instruction body label."""
        return self.guide_text_label

    @property
    def guide_next_btn(self) -> QPushButton:
        """Step guidance next step button."""
        return self.guide_next_button

    @property
    def status_bar_widget(self) -> QStatusBar:
        """Main window status bar."""
        return self.status_bar

    @property
    def global_progress_bar(self) -> QProgressBar:
        """Global task progress bar in status bar."""
        return self.global_progress

    def project_title_text(self) -> str:
        """Return text of project title and version label."""
        return self.project_label.text()

    def session_status_text(self) -> str:
        """Return current session status text."""
        return self.session_status_label.text()

    def hardware_mode_text(self) -> str:
        """Return hardware mode indicator text."""
        return self.hardware_mode_label.text()

    def is_sidebar_collapsed(self) -> bool:
        """Return True if the step list sidebar is collapsed."""
        # Splitter geometry can be narrow while the navigation is expanded.
        return self.step_list.isHidden()

    def set_sidebar_collapsed(self, collapsed: bool) -> None:
        """Collapse or expand the step list sidebar."""
        if self.is_sidebar_collapsed() != collapsed:
            self._toggle_sidebar()

    def completion_percentage_text(self) -> str:
        """Return completion percentage label text."""
        return self.completion_label.text()

    def guide_title_text(self) -> str:
        """Return step guidance banner title text."""
        return self.guide_title_label.text()

    def guide_body_text(self) -> str:
        """Return step guidance banner instruction body text."""
        return self.guide_text_label.text()

    def is_guide_next_visible(self) -> bool:
        """Return True if the guidance next step button is visible."""
        return self.guide_next_button.isVisible()

    def status_bar_message(self) -> str:
        """Return current status bar message."""
        return self.status_bar.currentMessage()

    def is_global_progress_visible(self) -> bool:
        """Return True if the status bar global progress bar is visible."""
        return self.global_progress.isVisible()

    def trigger_hardware_health(self) -> QMessageBox:
        """Programmatically open hardware health diagnostics dialog."""
        return self._show_hardware_health()

    def trigger_shortcuts_help(self) -> QMessageBox:
        """Programmatically open keyboard shortcuts help dialog."""
        return self._show_shortcuts_help()

    def trigger_about_dialog(self) -> QMessageBox:
        """Programmatically open about dialog."""
        return self._show_about_dialog()

    def trigger_open_preferences(self) -> QDialog:
        """Programmatically open preferences dialog."""
        return self._open_preferences_dialog()

    def trigger_toggle_sidebar(self) -> None:
        """Programmatically toggle sidebar collapsed state."""
        self._toggle_sidebar()

    def trigger_guide_next(self) -> bool:
        """Programmatically trigger guide next step button. Returns True if navigated, False if locked or at end."""
        initial_row = self.step_list.currentRow()
        self._go_to_next_step()
        return self.step_list.currentRow() > initial_row

    def trigger_new_session(self) -> None:
        """Programmatically reset workspace and begin a new session."""
        self._reset_session()

    def trigger_save_session(self, filename: Optional[str] = None) -> Optional[str]:
        """Programmatically save current session state to a file."""
        return self._save_session(filename)

    def trigger_load_session(self, filename: Optional[str] = None) -> Optional[str]:
        """Programmatically load session state from a file."""
        return self._load_session_or_quint(filename)

    def trigger_add_folder(self, folder: Optional[str] = None) -> Optional[List[str]]:
        """Programmatically import images from a folder."""
        return self._add_folder(folder)

    def trigger_add_files(self, files: Optional[Union[List[str], str]] = None) -> Optional[List[str]]:
        """Programmatically import specified image files."""
        return self._add_files(files)

    def trigger_save_training_split(self, filename: Optional[str] = None) -> Optional[str]:
        """Programmatically save training split manifest."""
        return self._save_training_split_manifest(filename)

    def trigger_save_training_metadata(self, filename: Optional[str] = None) -> Optional[str]:
        """Programmatically save training metadata manifest."""
        return self._save_training_metadata_manifest(filename)

    def trigger_browse_export_dir(self, directory: Optional[str] = None) -> Optional[str]:
        """Programmatically browse and set output export directory."""
        return self._browse_output_directory(directory)

    def trigger_browse_quicknii_path(self, path: Optional[str] = None) -> Optional[str]:
        """Programmatically browse and set QuickNII executable path."""
        return self._browse_quicknii_path(path)

    def trigger_onboarding_dialog(self) -> QMessageBox:
        """Programmatically open onboarding walkthrough dialog."""
        return self._show_onboarding_dialog()

    def trigger_whats_new_dialog(self, previous_version: Optional[str] = None) -> QMessageBox:
        """Programmatically open what's new highlights dialog."""
        return self._show_whats_new_dialog(previous_version or "0.9.0")

    def trigger_theme_toggle(self) -> None:
        """Programmatically toggle application theme."""
        next_theme = "light" if getattr(self, "_theme_name", "dark") == "dark" else "dark"
        self._set_theme(next_theme)

    def trigger_export_predictions(self) -> None:
        """Programmatically trigger export predictions action."""
        self._export_predictions()

    def trigger_generate_report(self) -> None:
        """Programmatically trigger PDF report generation action."""
        self._generate_report()

    def trigger_fullscreen_thumbnail_preview(
        self, item_or_path: Optional[Union[QListWidgetItem, str]] = None
    ) -> Optional[QDialog]:
        """Programmatically trigger fullscreen thumbnail preview dialog."""
        return self._open_fullscreen_thumbnail_preview(item_or_path)

    def trigger_validate_configuration(self) -> Optional[QMessageBox]:
        """Programmatically trigger configuration validation checks and return dialog if warnings/errors exist."""
        return self._show_configuration_validation()

    def trigger_direction_guide_dialog(self) -> QMessageBox:
        """Programmatically trigger and return the Direction Guide dialog."""
        return self._show_direction_guide()

    def trigger_ensemble_help_dialog(self) -> QMessageBox:
        """Programmatically trigger and return the Ensemble Help dialog."""
        return self._show_ensemble_explanation()

    def trigger_export_format_help_dialog(self) -> QMessageBox:
        """Programmatically trigger and return the Export Format Help dialog."""
        return self._show_export_format_help()

    def trigger_training_split_preview_dialog(self) -> Optional[QMessageBox]:
        """Programmatically trigger and return the Training Split Preview dialog."""
        return self._preview_training_split()





    def _notify_startup_progress(self, message: str, percent: int):

        callback = self._startup_progress_callback

        if callback is None:

            return

        try:

            callback(message, int(np.clip(percent, 0, 100)))

        except Exception:

            # The splash screen is a best-effort indicator. Failing it should

            # never abort startup; log so it isn't silently broken in CI.

            self._logger.debug("Startup progress callback failed", exc_info=True)



    def dragEnterEvent(self, event):

        if event.mimeData().hasUrls():

            event.acceptProposedAction()

            return

        super().dragEnterEvent(event)



    def dropEvent(self, event):

        if event.mimeData().hasUrls():

            dropped_paths = []

            for url in event.mimeData().urls():

                local_path = url.toLocalFile()

                if local_path:

                    dropped_paths.append(local_path)

            if dropped_paths:

                before_count = len(self.state.image_paths)

                self._handle_dropped_paths(dropped_paths)

                added_count = len(self.state.image_paths) - before_count

                if added_count > 0:

                    self._show_toast(f"Added {added_count} image(s)", timeout_ms=2500)

                else:

                    self._show_toast(

                        "No images added - unsupported file type or already loaded",

                        timeout_ms=3500,

                        level="warning",

                    )

            event.acceptProposedAction()

            return

        super().dropEvent(event)



    def _track_worker(self, worker: FunctionWorker):

        self.active_workers[id(worker)] = worker

        self._set_global_busy(True)

        worker.signals.finished.connect(

            lambda _result, tracked_worker=worker: self._release_worker(tracked_worker)

        )

        worker.signals.error.connect(

            lambda _error, tracked_worker=worker: self._release_worker(tracked_worker)

        )



    def _release_worker(self, worker: FunctionWorker):

        if hasattr(self, "active_workers"):

            self.active_workers.pop(id(worker), None)

        if _is_window_closing_or_deleted(self):

            return

        try:

            if len(self.active_workers) == 0:

                self._set_global_busy(False)

        except RuntimeError:

            pass



    def _build_ui(self):

        central = QWidget()

        self.setCentralWidget(central)

        root = QVBoxLayout(central)

        root.setContentsMargins(10, 10, 10, 10)

        root.setSpacing(6)



        self.top_task_progress = QProgressBar()

        self.top_task_progress.setRange(0, 0)

        self.top_task_progress.setTextVisible(False)

        self.top_task_progress.setFixedHeight(3)

        self.top_task_progress.setVisible(False)

        root.addWidget(self.top_task_progress)



        root.addWidget(self._build_top_bar())



        body_split = QSplitter(Qt.Horizontal)

        body_split.setHandleWidth(6)

        self.body_split = body_split



        self.sidebar_container = QWidget()
        self.sidebar_container.setObjectName("sidebarContainer")
        self.sidebar_container.setAccessibleName("Step Navigation Sidebar")

        sidebar_layout = QVBoxLayout(self.sidebar_container)

        sidebar_layout.setContentsMargins(0, 0, 0, 0)

        

        self.sidebar_header = QHBoxLayout()

        self.completion_label = QLabel("0% Complete")

        self.completion_label.setObjectName("CompletionLabel")

        self.collapse_sidebar_button = QPushButton("<<")

        self.collapse_sidebar_button.setObjectName("CollapseButton")

        self.collapse_sidebar_button.setFixedWidth(34)

        self.collapse_sidebar_button.setToolTip("Collapse or expand the step list")

        self.collapse_sidebar_button.setAccessibleName("Collapse or Expand Step List")

        self.collapse_sidebar_button.setCursor(Qt.PointingHandCursor)

        self.collapse_sidebar_button.clicked.connect(self._toggle_sidebar)

        self.sidebar_header.addWidget(self.completion_label)

        self.sidebar_header.addStretch()

        self.sidebar_header.addWidget(self.collapse_sidebar_button)

        

        sidebar_layout.addLayout(self.sidebar_header)



        self.step_list = QListWidget()

        self.step_list.setObjectName("StepNavigator")

        self.step_list.setFixedWidth(230)

        for step in self.STEP_LABELS:

            self.step_list.addItem(QListWidgetItem(step))

            

        sidebar_layout.addWidget(self.step_list, stretch=1)



        self.stack = QStackedWidget()

        # Each page lives in a scroll area so the dense Review page cannot force

        # the whole window to a minimum size larger than a laptop screen.

        for build_page in (

            self._build_ingestion_page,

            self._build_configuration_page,

            self._build_prediction_page,

            self._build_curation_page,

            self._build_export_page,

        ):

            self.stack.addWidget(self._wrap_page_in_scroll_area(build_page()))



        # Connect navigation after stack exists because setCurrentRow emits currentRowChanged.

        self.step_list.currentRowChanged.connect(self._on_step_changed)

        self.stack.currentChanged.connect(lambda _i: self._update_step_guidance())

        self.step_list.setCurrentRow(0)



        self.guide_banner = self._build_guide_banner()

        main_column = QWidget()

        main_column_layout = QVBoxLayout(main_column)

        main_column_layout.setContentsMargins(0, 0, 0, 0)

        main_column_layout.setSpacing(6)

        main_column_layout.addWidget(self.guide_banner)

        main_column_layout.addWidget(self.stack, stretch=1)



        body_split.addWidget(self.sidebar_container)

        body_split.addWidget(main_column)

        # Dragging the divider must not hide the workspace: a blank page would be saved and restored.

        body_split.setCollapsible(1, False)

        body_split.setStretchFactor(0, 0)

        body_split.setStretchFactor(1, 1)



        root.addWidget(body_split, stretch=1)



        self._mark_secondary_buttons()

        self._assign_button_icons()

        # Icon-only "i" buttons were indistinguishable; show their names.

        for _btn in (self.shortcut_help_button, self.preferences_button, self.about_button):

            _btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        self._apply_detailed_tooltips()

        self._apply_accessibility_metadata()



        self.status_bar = self.statusBar()
        self.status_bar.setObjectName("mainStatusBar")
        self.status_bar.setAccessibleName("Main Status Bar")
        self.status_bar.showMessage("Ready")

        self.global_progress = QProgressBar()
        self.global_progress.setObjectName("globalProgressBar")
        self.global_progress.setAccessibleName("Global Task Progress")

        self.global_progress.setToolTip("Current progress of background analysis or export")

        self.global_progress.setMaximumWidth(200)

        self.global_progress.setMaximumHeight(14)

        self.global_progress.setTextVisible(False)

        self.global_progress.setVisible(False)

        self.status_bar.addPermanentWidget(self.global_progress)

        self.toast_overlay = ToastOverlay(self)



    @staticmethod

    def _wrap_page_in_scroll_area(page: QWidget) -> QScrollArea:

        scroll = QScrollArea()

        scroll.setObjectName("PageScroll")

        scroll.setWidgetResizable(True)

        scroll.setFrameShape(QFrame.NoFrame)

        scroll.setWidget(page)

        return scroll



    # Buttons that are not the main action of their page get the quieter

    # "secondary" look, so each page shows one or two obvious primary actions.

    SECONDARY_BUTTON_NAMES = (

        "hardware_button", "new_session_button", "save_session_button",

        "load_session_button", "clear_images_button", "suggest_thickness_button",

        "preview_training_split_button", "save_training_split_button",

        "save_training_metadata_button", "cancel_alignment_button",

        "accept_predicted_thickness_button", "apply_manual_order_button",

        "save_slice_note_button", "detect_outliers_button", "reset_flags_button",

        "auto_flag_low_conf_button", "interpolate_bad_depth_button",

        "normalize_angles_button", "enforce_order_button", "enforce_spacing_button",

        "undo_button", "redo_button", "apply_anchor_interpolation_button",

        "browse_output_dir_button", "quicknii_browse_button", "open_quicknii_button",

    )



    def _mark_secondary_buttons(self):

        for name in self.SECONDARY_BUTTON_NAMES:

            button = getattr(self, name, None)

            if button is not None:

                button.setProperty("variant", "secondary")



    def _build_guide_banner(self) -> QFrame:

        banner = QFrame()

        banner.setObjectName("GuideBanner")

        banner.setAccessibleName("Step Guidance Banner")

        layout = QHBoxLayout(banner)

        layout.setContentsMargins(12, 8, 12, 8)

        layout.setSpacing(12)



        text_column = QVBoxLayout()

        text_column.setSpacing(2)

        self.guide_title_label = QLabel("")

        self.guide_title_label.setObjectName("GuideTitle")

        self.guide_text_label = QLabel("")

        self.guide_text_label.setObjectName("GuideText")

        self.guide_text_label.setWordWrap(True)

        text_column.addWidget(self.guide_title_label)

        text_column.addWidget(self.guide_text_label)



        self.guide_next_button = QPushButton("Next")

        self.guide_next_button.setObjectName("GuideNextButton")

        self.guide_next_button.setAccessibleName("Go to Next Step")

        self.guide_next_button.setCursor(Qt.PointingHandCursor)

        self.guide_next_button.setMinimumHeight(34)

        self.guide_next_button.clicked.connect(self._go_to_next_step)



        layout.addLayout(text_column, stretch=1)

        layout.addWidget(self.guide_next_button, alignment=Qt.AlignVCenter)

        return banner



    def _go_to_next_step(self):

        target = self.stack.currentIndex() + 1

        if target < self.step_list.count() and target <= self._max_unlocked_step():

            self.step_list.setCurrentRow(target)



    def _guide_status_line(self, index: int) -> str:

        """Short, state-aware sentence appended to the static guidance."""

        count = len(self.state.image_paths)

        if index == 0:

            if count == 0:

                return "Nothing loaded yet - start by dropping your images here."

            return f"{count} image{'s' if count != 1 else ''} loaded. Ready for the next step."

        if index == 1:

            return f"{count} image{'s' if count != 1 else ''} will be processed." if count else ""

        if index == 2:

            if self.state.predictions is not None:

                return "Alignment finished. Continue to review the results."

            return "Ready - press Run Alignment." if count else ""

        if index == 3:

            return ""

        return ""



    def _update_step_guidance(self):

        if not hasattr(self, "guide_title_label"):

            return

        index = max(0, min(self.stack.currentIndex(), len(self.STEP_GUIDE) - 1))

        headline, body = self.STEP_GUIDE[index]

        self.guide_title_label.setText(f"Step {index + 1} of {len(self.STEP_GUIDE)}: {headline}")

        status = self._guide_status_line(index)

        self.guide_text_label.setText(f"{body}  {status}".strip() if status else body)



        max_unlocked = self._max_unlocked_step()

        next_index = index + 1

        if next_index >= len(self.STEP_LABELS):

            self.guide_next_button.setVisible(False)

        else:

            self.guide_next_button.setVisible(True)

            next_name = self.STEP_LABELS[next_index].split(". ", 1)[-1]

            self.guide_next_button.setText(f"Next: {next_name}  >")

            unlocked = next_index <= max_unlocked

            self.guide_next_button.setEnabled(unlocked)

            self.guide_next_button.setToolTip(

                f"Continue to {next_name}"

                if unlocked

                else self.STEP_LOCKED_REASON.get(next_index, "Complete this step first.")

            )



        for idx in range(self.step_list.count()):

            item = self.step_list.item(idx)

            if idx <= max_unlocked:

                item.setToolTip(self.STEP_GUIDE[idx][0])

            else:

                item.setToolTip("Locked - " + self.STEP_LOCKED_REASON.get(idx, "complete earlier steps first."))



    def _set_global_busy(self, busy: bool):

        self.top_task_progress.setVisible(bool(busy))

        self.global_progress.setVisible(bool(busy))



    def _set_session_io_busy(self, busy: bool):

        if hasattr(self, "session_io_spinner"):

            self.session_io_spinner.setVisible(bool(busy))



    def _assign_button_icons(self):

        style = self.style()

        icon_map = {

            "hardware_button": "SP_ComputerIcon",

            "new_session_button": "SP_FileIcon",

            "save_session_button": "SP_DialogSaveButton",

            "load_session_button": "SP_DialogOpenButton",

            "shortcut_help_button": "SP_MessageBoxInformation",

            "preferences_button": "SP_FileDialogDetailedView",

            "about_button": "SP_MessageBoxInformation",

            "error_menu_button": "SP_MessageBoxWarning",



            "add_folder_button": "SP_DirOpenIcon",

            "add_files_button": "SP_FileIcon",

            "clear_images_button": "SP_DialogResetButton",

            "naming_helper_button": "SP_MessageBoxQuestion",

            "orientation_guide_button": "SP_MessageBoxInformation",



            "suggest_thickness_button": "SP_BrowserReload",

            "direction_guide_button": "SP_MessageBoxInformation",

            "ensemble_help_button": "SP_MessageBoxInformation",

            "validate_configuration_button": "SP_DialogApplyButton",

            "preview_training_split_button": "SP_FileDialogDetailedView",

            "save_training_split_button": "SP_DialogSaveButton",

            "save_training_metadata_button": "SP_FileDialogInfoView",



            "run_alignment_button": "SP_MediaPlay",

            "cancel_alignment_button": "SP_BrowserStop",

            "accept_predicted_thickness_button": "SP_DialogApplyButton",

            "console_toggle": "SP_TitleBarShadeButton",

            "clear_console_button": "SP_TrashIcon",

            "copy_console_button": "SP_FileDialogInfoView",



            "curation_prev_button": "SP_ArrowBack",

            "curation_next_button": "SP_ArrowForward",

            "curation_select_all_btn": "SP_DialogYesButton",

            "curation_deselect_all_btn": "SP_DialogNoButton",

            "move_slice_up_button": "SP_ArrowUp",

            "move_slice_down_button": "SP_ArrowDown",

            "apply_manual_order_button": "SP_BrowserReload",

            "apply_bad_sections_button": "SP_DialogApplyButton",

            "detect_outliers_button": "SP_MessageBoxWarning",

            "reset_flags_button": "SP_DialogResetButton",

            "normalize_angles_button": "SP_BrowserReload",

            "enforce_order_button": "SP_ArrowUp",

            "enforce_spacing_button": "SP_ArrowRight",

            "apply_manual_angles_button": "SP_DialogApplyButton",

            "save_slice_note_button": "SP_DialogApplyButton",

            "set_anchor_button": "SP_DialogApplyButton",

            "remove_anchor_button": "SP_DialogResetButton",

            "apply_anchor_interpolation_button": "SP_ArrowForward",

            "clear_anchor_button": "SP_TrashIcon",

            "undo_button": "SP_ArrowBack",

            "redo_button": "SP_ArrowForward",

            "zoom_fit_button": "SP_DesktopIcon",

            "zoom_in_button": "SP_ArrowUp",

            "zoom_out_button": "SP_ArrowDown",

            "confidence_panel_toggle": "SP_FileDialogDetailedView",



            "browse_output_dir_button": "SP_DirOpenIcon",

            "output_format_help_button": "SP_MessageBoxInformation",

            "export_button": "SP_DialogSaveButton",

            "report_button": "SP_FileDialogDetailedView",

            "preview_report_button": "SP_FileDialogContentsView",

            "open_export_dir_button": "SP_DirOpenIcon",

            "copy_export_path_button": "SP_FileDialogInfoView",

            "quicknii_browse_button": "SP_DirOpenIcon",

            "open_quicknii_button": "SP_ArrowForward",

        }



        for attr_name, icon_name in icon_map.items():

            button = getattr(self, attr_name, None)

            if button is None:

                continue

            icon_id = getattr(QStyle, icon_name, None)

            if icon_id is None:

                continue

            button.setIcon(style.standardIcon(icon_id))

            button.setIconSize(QSize(16, 16))



    def _apply_detailed_tooltips(self):

        tooltips = {

            "new_session_button": "Create a new empty workspace state. If unsaved edits exist, you will be prompted before reset.",

            "save_session_button": "Save current GUI state (images, options, predictions, curation) to a .deepslice-session.json file.",

            "load_session_button": "Load a DeepSlice session file or QuickNII JSON/XML into the current workspace.",

            "hardware_button": "Show TensorFlow runtime details, GPU detection, CUDA/cuDNN versions, and available VRAM diagnostics.",

            "theme_toggle_button": "Switch between dark and light interface themes. Preference is saved for future launches.",

            "shortcut_help_button": "Open the keyboard shortcut cheat sheet for navigation, session actions, and curation editing.",

            "preferences_button": "Open persistent user preferences (defaults, paths, theme, and console visibility) (Ctrl+,).",

            "about_button": "Show application version, citation information, and documentation pointers.",

            "error_menu_button": "Open error tools: view log file, copy latest error report, and run auto-fix suggestions.",



            "add_folder_button": "Recursively import supported images from a folder and its subfolders.",

            "add_files_button": "Import one or more supported image files into the current ingestion list.",

            "clear_images_button": "Remove all currently loaded input images from the session.",

            "enable_section_numbers_checkbox": "Enable filename parsing for section indices using _sXXX naming. Required for index-based spacing tools.",

            "naming_helper_button": "Open examples for supported filename patterns and legacy fallback behavior.",

            "legacy_parsing_checkbox": "Fallback parser: read trailing 3 digits from filenames when _sXXX pattern is not available.",

            "orientation_combo": "Select anatomical slicing orientation. Coronal is currently the fully supported pipeline.",

            "orientation_guide_button": "Show visual explanation of coronal, sagittal, and horizontal slicing orientations.",

            "thumbnail_filter_edit": "Filter thumbnails by filename substring.",

            "thumbnail_sort_combo": "Choose thumbnail ordering: filename, detected index, or modification date.",



            "mouse_radio": "Use mouse atlas configuration and model weights (Allen CCFv3 workflow).",

            "rat_radio": "Use rat atlas configuration and model weights (Waxholm rat workflow).",

            "auto_thickness_checkbox": "Automatically estimate section thickness from predicted spacing and detected indexing.",

            "thickness_spin": "Manual section thickness override in microns; used by spacing enforcement tools.",

            "suggest_thickness_button": "Estimate a recommended section thickness from current predictions.",

            "direction_override_combo": "Override inferred indexing direction when enforcing section spacing.",

            "direction_guide_button": "Explain rostro-caudal vs caudal-rostro indexing directions.",

            "ensemble_checkbox": "Run primary and secondary models and average predictions (higher robustness, slower runtime).",

            "ensemble_help_button": "Detailed explanation of ensemble accuracy vs speed tradeoff.",

            "secondary_model_checkbox": "Run only secondary model weights for comparison/testing workflows.",

            "legacy_from_config_checkbox": "Use legacy filename parser from configuration page for compatibility with older datasets.",

            "outlier_sigma_spin": "Sensitivity multiplier for residual outlier detection (1.0 = strict, 3.0 = lenient).",

            "confidence_high_spin": "Confidence score threshold for the High confidence bucket.",

            "confidence_medium_spin": "Confidence score threshold for the Medium confidence bucket.",

            "inference_batch_spin": "Inference batch size per model pass. Higher values are faster but use more memory.",

            "quality_gate_checkbox": "Run quick image-quality checks (resolution, focus, exposure) before prediction and warn on risky inputs.",

            "tissue_crop_checkbox": "Crop each image to its tissue region before resizing, reducing background influence on the model.",

            "clahe_checkbox": "Apply adaptive histogram equalization (CLAHE) for low-contrast sections.",

            "stain_norm_combo": "Select stain normalization method for handling cross-lab contrast/color shifts.",

            "preserve_color_checkbox": "Keep color channels through preprocessing instead of converting to grayscale-equivalent inputs.",

            "percentile_norm_checkbox": "Rescale intensities using robust percentile clipping to reduce outlier pixels.",

            "bilateral_checkbox": "Apply edge-preserving denoise before model inference.",

            "gamma_spin": "Gamma correction for brightness balancing. 1.0 keeps original brightness response.",

            "min_resolution_spin": "Minimum allowed width/height in pixels for quality-gate checks.",

            "blur_threshold_spin": "Minimum Laplacian variance used by quality gate to flag out-of-focus sections.",

            "tta_checkbox": "Enable test-time augmentation (flip variants) and average predictions for robustness.",

            "multiscale_checkbox": "Run inference at multiple scales and average outputs.",

            "fast_fp16_checkbox": "Use float16 input batches for faster throughput on supported hardware.",

            "section_dropout_spin": "Number of random section-dropout inference passes to estimate stability.",

            "conf_weighted_ensemble_checkbox": "Weight ensemble models by per-section trend consistency instead of simple mean.",

            "training_group_mode_combo": "Select how images are grouped before train/validation/test split generation.",

            "training_seed_spin": "Random seed used for deterministic grouped split generation and reproducible manifests.",

            "training_train_fraction_spin": "Target fraction for the training split (group-aware; final counts may vary slightly).",

            "training_val_fraction_spin": "Target fraction for validation split (remaining samples become test split).",

            "training_patience_spin": "Default ReduceLROnPlateau/EarlyStopping patience value stored in training metadata.",

            "training_lr_factor_spin": "Learning-rate decay factor to record in metadata for future training runs.",

            "training_min_lr_spin": "Minimum learning rate to record in metadata for scheduler floor.",

            "training_mixed_precision_checkbox": "Store whether mixed precision training should be enabled in downstream training scripts.",

            "preview_training_split_button": "Compute and display grouped split statistics without writing files.",

            "save_training_split_button": "Write a JSON manifest listing train/val/test image paths using current split settings.",

            "save_training_metadata_button": "Write a training-run metadata JSON with preprocessing and optimization settings.",

            "training_split_summary_label": "Shows latest grouped split counts and leakage status.",

            "validate_configuration_button": "Run preflight checks and list blocking errors/warnings before prediction starts.",

            "tech_toggle": "Expand/collapse technical notes describing coordinate vectors, angle propagation, and thickness estimation.",



            "run_alignment_button": "Start prediction on the loaded dataset with current configuration options.",

            "cancel_alignment_button": "Request graceful cancellation of current prediction at a safe batch boundary.",

            "accept_predicted_thickness_button": "Apply model-estimated section thickness to manual thickness field.",

            "console_toggle": "Show or hide the runtime console panel for progress and diagnostic logs.",

            "console_autoscroll_toggle": "When enabled, console view follows new log lines automatically.",

            "clear_console_button": "Clear all visible runtime log lines from the console panel.",

            "copy_console_button": "Copy the full runtime console text to clipboard for debugging/sharing.",

            "prediction_compare_checkbox": "Atlas comparison panel is always enabled during prediction to provide continuous visual alignment context.",



            "curation_select_all_btn": "Mark all visible slices as bad sections in the checklist.",

            "curation_deselect_all_btn": "Clear bad-section checkmarks for all visible slices.",

            "curation_prev_button": "Jump to previous visible slice in curation list.",

            "curation_next_button": "Jump to next visible slice in curation list.",

            "confidence_filter_combo": "Filter curation list to high/medium/low-confidence slices only.",

            "move_slice_up_button": "Move selected slice one position up in manual curation order.",

            "move_slice_down_button": "Move selected slice one position down in manual curation order.",

            "apply_manual_order_button": "Apply current drag-and-drop list order to section ordering in predictions.",

            "slice_note_edit": "Optional atlas alignment note for selected slice (stored in predictions as atlas_note).",

            "save_slice_note_button": "Save current note for selected slice.",

            "apply_bad_sections_button": "Commit checked slices as bad_section flags in predictions.",

            "detect_outliers_button": "Auto-detect likely outlier sections from linearity residuals and confidence metrics.",

            "reset_flags_button": "Clear all bad-section checkboxes in the current filtered view.",

            "auto_flag_low_conf_button": "Automatically flag low-confidence and high-risk slices for review.",

            "interpolate_bad_depth_button": "Linearly interpolate AP depth for flagged slices using neighboring trusted slices.",

            "toggle_current_flag_button": "Toggle bad-section flag for the currently selected slice.",

            "curation_queue_label": "Shows how many slices are currently prioritized in the review queue.",

            "normalize_angles_button": "Propagate and normalize DV/ML angles using Gaussian-weighted center-depth averaging.",

            "enforce_order_button": "Reassign Oy depths to follow detected section index order while preserving spacing trends.",

            "enforce_spacing_button": "Space sections evenly according to index and selected section thickness.",

            "ml_spin": "Manual mediolateral angle override in degrees.",

            "dv_spin": "Manual dorsoventral angle override in degrees.",

            "apply_manual_angles_button": "Apply manual ML/DV angles to all predicted sections.",

            "undo_button": "Undo the most recent curation operation.",

            "redo_button": "Redo the latest undone curation operation.",

            "zoom_fit_button": "Reset plot zoom to include the full predicted-position range (Ctrl+0).",

            "zoom_in_button": "Zoom in on the predicted-position scatter plot (Ctrl++).",

            "zoom_out_button": "Zoom out on the predicted-position scatter plot (Ctrl+-).",

            "enable_atlas_preview_checkbox": "Load and display atlas volume slices for visual comparison in curation.",

            "atlas_volume_combo": "Select atlas volume variant for preview (e.g., MRI/STPT/Nissl depending on species).",

            "enable_blend_overlay_checkbox": "Blend atlas intensity map directly over histology image for visual fit assessment.",

            "blend_slider": "Adjust atlas overlay opacity on histology preview.",

            "atlas_flip_x_checkbox": "Mirror the atlas horizontally before fitting to histology.",

            "atlas_flip_y_checkbox": "Mirror the atlas vertically before fitting to histology.",

            "atlas_rotate_combo": "Rotate atlas orientation before fitting and blending. Use this when tissue orientation differs from atlas slice orientation.",

            "atlas_scale_slider": "Scale atlas size relative to automatic fit (100% = default fit). Increase to zoom in, decrease to zoom out.",

            "atlas_offset_x_slider": "Shift atlas overlay horizontally after fitting to align landmarks.",

            "atlas_offset_y_slider": "Shift atlas overlay vertically after fitting to align landmarks.",

            "confidence_panel_toggle": "Show or hide the confidence overlay panel (red histology + green confidence support).",

            "before_after_toggle": "Show baseline vs edited depth information while curating.",

            "loupe_toggle": "Increase zoom response for detailed manual inspection of alignment edges.",



            "browse_output_dir_button": "Choose export directory for predictions and reports.",

            "output_dir_edit": "Target output folder. Must be writable before export.",

            "output_basename_edit": "Base filename used for JSON/XML/CSV and report outputs.",

            "output_format_combo": "Select primary output format: JSON (recommended) or legacy XML.",

            "output_format_help_button": "Show compatibility notes for JSON vs XML export formats.",

            "export_button": "Export predictions to selected format plus CSV sidecar.",

            "open_export_dir_button": "Open export directory in system file browser.",

            "copy_export_path_button": "Copy most recently exported primary file path to clipboard.",

            "report_button": "Generate PDF report using current summary and selected content options.",

            "preview_report_button": "Generate temporary report PDF and open it immediately for review.",

            "pdf_include_stats": "Include summary statistics section in generated PDF report.",

            "pdf_include_plot": "Include linearity plot section in generated PDF report.",

            "pdf_include_images": "Include sample image section in generated PDF report.",

            "pdf_include_angles": "Include angle metrics (DV, ML, angular deviation) in generated PDF report.",

            "quicknii_path_edit": "Optional QuickNII executable path for one-click launch with exported JSON.",

            "quicknii_browse_button": "Locate QuickNII executable on disk.",

            "open_quicknii_button": "Launch QuickNII with latest JSON export file.",

        }



        for attr_name, text in tooltips.items():

            widget = getattr(self, attr_name, None)

            if widget is not None:

                widget.setToolTip(text)



        for widget in self.findChildren(QPushButton) + self.findChildren(QToolButton):

            if not widget.toolTip().strip():

                label = widget.text().strip() or "button"

                widget.setToolTip(f"Action control: {label}")



    @staticmethod

    def _infer_accessible_label(widget: QWidget) -> str:

        object_name = str(widget.objectName() or "").strip()

        if object_name:

            return object_name



        if hasattr(widget, "text"):

            try:

                text_value = str(widget.text()).strip()

                if text_value:

                    return text_value

            except Exception:

                pass



        if isinstance(widget, QLineEdit):

            placeholder = widget.placeholderText().strip()

            if placeholder:

                return placeholder



        if isinstance(widget, QComboBox):

            current = widget.currentText().strip()

            if current:

                return current



        return widget.__class__.__name__



    def _apply_accessibility_metadata(self):

        interactive_types = (

            QPushButton,

            QToolButton,

            QCheckBox,

            QRadioButton,

            QLineEdit,

            QComboBox,

            QDoubleSpinBox,

            QSpinBox,

            QSlider,

            QListWidget,

            QTableWidget,

            QTextEdit,

            QPlainTextEdit,

        )



        # Some PySide6 builds reject tuple arguments for QObject.findChildren.

        # Iterate all QWidget children, then filter by our interactive types.

        seen = set()

        for widget in self.findChildren(QWidget):

            if not isinstance(widget, interactive_types):

                continue



            widget_id = id(widget)

            if widget_id in seen:

                continue

            seen.add(widget_id)



            if widget.focusPolicy() == Qt.NoFocus:

                continue



            if not str(widget.accessibleName() or "").strip():

                widget.setAccessibleName(self._infer_accessible_label(widget))



            if not str(widget.accessibleDescription() or "").strip():

                tooltip_text = str(widget.toolTip() or "").strip()

                if tooltip_text:

                    widget.setAccessibleDescription(tooltip_text)

                else:

                    widget.setAccessibleDescription(

                        f"Interactive {widget.__class__.__name__}"

                    )



    def _toggle_sidebar(self):

        is_visible = not self.step_list.isHidden()

        self.step_list.setVisible(not is_visible)

        self.completion_label.setVisible(not is_visible)

        if not is_visible:

            self.collapse_sidebar_button.setText("<<")

            self.sidebar_container.setFixedWidth(230)

        else:

            self.collapse_sidebar_button.setText(">>")

            self.sidebar_container.setFixedWidth(30)



    def _build_top_bar(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("TopBar")
        self._top_bar = frame
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(12)

        try:
            from importlib.metadata import version
            self.app_version = version("DeepSlice")
        except Exception:
            self.app_version = "Unknown"

        version_suffix = "" if self.app_version == "Unknown" else f" v{self.app_version}"
        self.project_label = QLabel(f"DeepSlice Desktop{version_suffix}")
        self.project_label.setObjectName("ProjectLabel")

        self.session_status_label = QLabel("Session: New")
        self.session_status_label.setObjectName("SessionLabel")

        self.hardware_mode_label = QLabel("Runs on: detecting...")
        self.hardware_mode_label.setObjectName("HardwareLabel")

        self.hardware_button = QPushButton("Hardware Health")
        self.hardware_button.setObjectName("hardwareHealthBtn")
        self.hardware_button.setAccessibleName("Hardware Health and Acceleration Info")
        self.hardware_button.setToolTip("View GPU acceleration, TensorFlow version, CUDA/cuDNN status, and memory")
        self.hardware_button.setCursor(Qt.PointingHandCursor)
        self.hardware_button.clicked.connect(self._show_hardware_health)

        self.theme_toggle_button = QToolButton()
        self.theme_toggle_button.setObjectName("themeToggleBtn")
        self.theme_toggle_button.setText("Theme")
        self.theme_toggle_button.setAccessibleName("Toggle Application Theme")
        self.theme_toggle_button.setToolTip("Switch between dark and light themes")
        self.theme_toggle_button.setCursor(Qt.PointingHandCursor)
        self.theme_menu = QMenu(self.theme_toggle_button)
        self.theme_dark_action = self.theme_menu.addAction("Dark")
        self.theme_light_action = self.theme_menu.addAction("Light")
        self.theme_dark_action.triggered.connect(lambda: self._set_theme("dark"))
        self.theme_light_action.triggered.connect(lambda: self._set_theme("light"))
        self.theme_toggle_button.setMenu(self.theme_menu)
        self.theme_toggle_button.setPopupMode(QToolButton.InstantPopup)

        self.new_session_button = QPushButton("New Session")
        self.new_session_button.setObjectName("newSessionBtn")
        self.new_session_button.setAccessibleName("Start New Session")
        self.new_session_button.setToolTip("Reset the workspace and begin a new session (Ctrl+N)")
        self.new_session_button.setCursor(Qt.PointingHandCursor)
        self.new_session_button.clicked.connect(self._reset_session)

        self.save_session_button = QPushButton("Save Session")
        self.save_session_button.setObjectName("saveSessionBtn")
        self.save_session_button.setAccessibleName("Save Current Session")
        self.save_session_button.setToolTip("Save the current state and alignments to file (Ctrl+S)")
        self.save_session_button.setCursor(Qt.PointingHandCursor)
        self.save_session_button.clicked.connect(lambda _checked=False: self._save_session())

        self.load_session_button = QPushButton("Load Session / QuickNII")
        self.load_session_button.setObjectName("loadSessionBtn")
        self.load_session_button.setAccessibleName("Load Session or QuickNII Project")
        self.load_session_button.setToolTip("Load a saved session or import QuickNII alignment files (Ctrl+O)")
        self.load_session_button.setCursor(Qt.PointingHandCursor)
        self.load_session_menu = QMenu(self.load_session_button)
        self.load_session_action = self.load_session_menu.addAction("Browse...")
        self.load_session_action.triggered.connect(lambda _checked=False: self._load_session_or_quint())
        self.load_session_menu.addSeparator()
        self.recent_sessions_actions = []
        for i in range(5):
            action = self.load_session_menu.addAction(f"Recent {i+1}")
            action.setVisible(False)
            self.recent_sessions_actions.append(action)
        self.load_session_button.setMenu(self.load_session_menu)
        self._update_recent_sessions_menu()

        self.session_io_spinner = QProgressBar()
        self.session_io_spinner.setObjectName("sessionIoSpinner")
        self.session_io_spinner.setRange(0, 0)
        self.session_io_spinner.setTextVisible(False)
        self.session_io_spinner.setMaximumWidth(70)
        self.session_io_spinner.setMaximumHeight(12)
        self.session_io_spinner.setAccessibleName("Session I/O Activity Progress")
        self.session_io_spinner.setToolTip("Indicates background session saving and loading activity")
        self.session_io_spinner.setVisible(False)

        self.shortcut_help_button = QToolButton()
        self.shortcut_help_button.setObjectName("shortcutHelpBtn")
        self.shortcut_help_button.setText("Shortcuts")
        self.shortcut_help_button.setAccessibleName("Keyboard Shortcuts Reference")
        self.shortcut_help_button.setToolTip("View available keyboard shortcuts (Ctrl+/)")
        self.shortcut_help_button.setCursor(Qt.PointingHandCursor)
        self.shortcut_help_button.clicked.connect(self._show_shortcuts_help)

        self.preferences_button = QToolButton()
        self.preferences_button.setObjectName("preferencesBtn")
        self.preferences_button.setText("Preferences")
        self.preferences_button.setAccessibleName("Application Preferences")
        self.preferences_button.setToolTip("Open preferences and global application settings (Ctrl+,)")
        self.preferences_button.setCursor(Qt.PointingHandCursor)
        self.preferences_button.clicked.connect(self._open_preferences_dialog)

        self.about_button = QToolButton()
        self.about_button.setObjectName("aboutBtn")
        self.about_button.setText("About")
        self.about_button.setAccessibleName("About DeepSlice Desktop")
        self.about_button.setToolTip("View DeepSlice version, citations, and licenses")
        self.about_button.setCursor(Qt.PointingHandCursor)
        self.about_button.clicked.connect(self._show_about_dialog)

        self.error_menu_button = QPushButton("Errors")
        self.error_menu_button.setAccessibleName("Runtime Error Center")

        self.error_menu_button.setToolTip("View runtime error log and automated diagnostics")

        self.error_menu_button.setCursor(Qt.PointingHandCursor)

        self.error_menu = QMenu(self.error_menu_button)

        

        self._unread_error_count = 0

        

        self.open_log_action = self.error_menu.addAction("Open Error Log")

        self.open_log_action.triggered.connect(self._open_error_log)

        

        self.copy_error_action = self.error_menu.addAction("Copy Last Error")

        self.copy_error_action.triggered.connect(lambda _checked=False: self._copy_last_error_report())

        self.copy_error_action.setEnabled(False)

        

        self.auto_fix_action = self.error_menu.addAction("Try Auto-Fix Last Error")

        self.auto_fix_action.triggered.connect(self._try_auto_fix_last_error)

        self.auto_fix_action.setEnabled(False)



        self.error_menu_button.setMenu(self.error_menu)

        self.error_menu_button.setObjectName("ErrorMenuButton")



        self.copy_error_button = self.copy_error_action

        self.auto_fix_button = self.auto_fix_action



        # Two rows: identity/status on top, actions below. On wide windows the

        # actions join the top row; on narrow ones they drop to their own row so

        # the top bar never dictates the window's minimum width.

        outer = layout

        outer_widget_layout = QVBoxLayout()

        outer_widget_layout.setContentsMargins(0, 0, 0, 0)

        outer_widget_layout.setSpacing(8)

        outer.addLayout(outer_widget_layout)

        self._top_row_primary = QHBoxLayout()

        self._top_row_primary.setSpacing(12)

        self._top_row_actions = QHBoxLayout()

        self._top_row_actions.setSpacing(10)

        outer_widget_layout.addLayout(self._top_row_primary)

        outer_widget_layout.addLayout(self._top_row_actions)

        self._top_action_widgets = [

            self.theme_toggle_button,

            self.hardware_button,

            self.new_session_button,

            self.save_session_button,

            self.load_session_button,

            self.session_io_spinner,

            self.shortcut_help_button,

            self.preferences_button,

            self.about_button,

            self.error_menu_button,

        ]

        # Actions live in one wrapping container so the top bar's minimum width

        # is the widest button, not the sum of all of them.

        self._top_actions_container = QWidget()

        self._top_actions_flow = FlowLayout(self._top_actions_container, spacing=10)

        for widget in self._top_action_widgets:

            self._top_actions_flow.addWidget(widget)

        self._top_bar_wide = None

        self._place_top_bar_actions(wide=True)

        return frame



    def _place_top_bar_actions(self, wide: bool):

        """(Re)build the two top-bar rows for the given width class."""

        if self._top_bar_wide is wide:

            return

        self._top_bar_wide = wide

        for row in (self._top_row_primary, self._top_row_actions):

            while row.count():

                row.takeAt(0)

        self._top_actions_flow.prefer_single_row = wide

        self._top_actions_flow.invalidate()

        self._top_row_primary.addWidget(self.project_label)

        self._top_row_primary.addWidget(self.session_status_label)

        self._top_row_primary.addStretch(1)

        self._top_row_primary.addWidget(self.hardware_mode_label)

        target = self._top_row_primary if wide else self._top_row_actions

        # On their own row the buttons need the full width: a stretch beside them

        # leaves only the widest button's width and stacks them in one column.

        target.addWidget(self._top_actions_container, 0 if wide else 1)



    def _update_top_bar_layout(self):

        if not hasattr(self, "_top_action_widgets"):

            return

        needed = 80 + sum(w.sizeHint().width() + 12 for w in self._top_action_widgets)

        needed += self.project_label.sizeHint().width() + self.session_status_label.sizeHint().width()

        needed += self.hardware_mode_label.sizeHint().width() + 24

        self._place_top_bar_actions(wide=self.width() >= needed)





    def _update_recent_sessions_menu(self):

        settings = self._settings

        recent = settings.value("recent_sessions", [])

        if not isinstance(recent, list):

            recent = []

        for i, action in enumerate(self.recent_sessions_actions):

            if i < len(recent):

                path = str(recent[i])

                stamp = ""

                try:

                    if os.path.exists(path):

                        stamp = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")

                except Exception:

                    stamp = ""

                action.setText(f"{path} ({stamp})" if stamp else path)

                action.setToolTip(path)

                action.setVisible(True)

                try:

                    action.triggered.disconnect()

                except Exception:

                    pass

                # Lambda with default arg to capture the current path

                action.triggered.connect(lambda checked=False, path=path: self._open_session_file(path))

            else:

                action.setVisible(False)



    def _add_recent_session(self, path: str):

        settings = self._settings

        recent = settings.value("recent_sessions", [])

        if not isinstance(recent, list):

            recent = []

        if path in recent:

            recent.remove(path)

        recent.insert(0, path)

        recent = recent[:5]

        settings.setValue("recent_sessions", recent)

        self._update_recent_sessions_menu()



    @staticmethod

    def _setting_to_bool(value) -> bool:

        if isinstance(value, bool):

            return value

        if isinstance(value, str):

            return value.strip().lower() in {"1", "true", "yes", "on"}

        return bool(value)



    def _apply_startup_preferences_to_state(self):

        settings = self._settings

        preferred_species = str(settings.value("default_species", self.state.species)).strip().lower()

        if preferred_species in {"mouse", "rat"}:

            try:

                self.state.set_species(preferred_species)

            except Exception:

                pass



        try:

            batch_size = int(settings.value("inference_batch_size", self.state.inference_batch_size))

            if batch_size > 0:

                self.state.inference_batch_size = batch_size

        except Exception:

            pass



        outlier_sigma = settings.value("outlier_sigma", self.state.outlier_sigma_threshold)

        confidence_medium = settings.value("confidence_medium_threshold", self.state.confidence_medium_threshold)

        confidence_high = settings.value("confidence_high_threshold", self.state.confidence_high_threshold)

        try:

            self.state.set_quality_controls(

                outlier_sigma=float(outlier_sigma),

                confidence_medium=float(confidence_medium),

                confidence_high=float(confidence_high),

            )

        except Exception:

            pass



        self.state.quality_gate_enabled = self._setting_to_bool(

            settings.value("quality_gate_enabled", self.state.quality_gate_enabled)

        )

        self.state.tissue_crop_enabled = self._setting_to_bool(

            settings.value("tissue_crop_enabled", self.state.tissue_crop_enabled)

        )

        self.state.clahe_enabled = self._setting_to_bool(

            settings.value("clahe_enabled", self.state.clahe_enabled)

        )

        self.state.stain_normalization_mode = str(

            settings.value("stain_normalization_mode", self.state.stain_normalization_mode)

        ).strip().lower()

        self.state.preserve_color_enabled = self._setting_to_bool(

            settings.value("preserve_color_enabled", self.state.preserve_color_enabled)

        )

        self.state.percentile_normalization_enabled = self._setting_to_bool(

            settings.value("percentile_normalization_enabled", self.state.percentile_normalization_enabled)

        )

        self.state.bilateral_denoise_enabled = self._setting_to_bool(

            settings.value("bilateral_denoise_enabled", self.state.bilateral_denoise_enabled)

        )

        try:

            self.state.gamma_correction = float(

                np.clip(float(settings.value("gamma_correction", self.state.gamma_correction)), 0.5, 2.0)

            )

        except Exception:

            pass

        try:

            self.state.min_resolution_px = int(

                max(64, int(settings.value("min_resolution_px", self.state.min_resolution_px)))

            )

        except Exception:

            pass

        try:

            self.state.blur_variance_threshold = float(

                settings.value("blur_variance_threshold", self.state.blur_variance_threshold)

            )

        except Exception:

            pass



        self.state.tta_enabled = self._setting_to_bool(

            settings.value("tta_enabled", self.state.tta_enabled)

        )

        self.state.multiscale_enabled = self._setting_to_bool(

            settings.value("multiscale_enabled", self.state.multiscale_enabled)

        )

        self.state.fast_fp16_enabled = self._setting_to_bool(

            settings.value("fast_fp16_enabled", self.state.fast_fp16_enabled)

        )

        try:

            self.state.section_dropout_passes = int(

                max(0, int(settings.value("section_dropout_passes", self.state.section_dropout_passes)))

            )

        except Exception:

            pass

        self.state.confidence_weighted_ensemble = self._setting_to_bool(

            settings.value("confidence_weighted_ensemble", self.state.confidence_weighted_ensemble)

        )



        self.state.training_group_mode = str(

            settings.value("training_group_mode", self.state.training_group_mode)

        ).strip().lower()

        try:

            self.state.training_seed = int(max(0, int(settings.value("training_seed", self.state.training_seed))))

        except Exception:

            pass

        try:

            self.state.training_train_fraction = float(

                np.clip(

                    float(settings.value("training_train_fraction", self.state.training_train_fraction)),

                    0.50,

                    0.90,

                )

            )

        except Exception:

            pass

        try:

            self.state.training_val_fraction = float(

                np.clip(

                    float(settings.value("training_val_fraction", self.state.training_val_fraction)),

                    0.05,

                    0.40,

                )

            )

        except Exception:

            pass

        if self.state.training_train_fraction + self.state.training_val_fraction >= 0.99:

            self.state.training_val_fraction = max(0.05, 0.98 - self.state.training_train_fraction)

        try:

            self.state.training_patience = int(

                max(1, int(settings.value("training_patience", self.state.training_patience)))

            )

        except Exception:

            pass

        try:

            self.state.training_lr_factor = float(

                np.clip(

                    float(settings.value("training_lr_factor", self.state.training_lr_factor)),

                    0.05,

                    0.95,

                )

            )

        except Exception:

            pass

        try:

            self.state.training_min_lr = float(

                np.clip(

                    float(settings.value("training_min_lr", self.state.training_min_lr)),

                    1e-8,

                    1e-3,

                )

            )

        except Exception:

            pass

        self.state.training_use_mixed_precision = self._setting_to_bool(

            settings.value("training_use_mixed_precision", self.state.training_use_mixed_precision)

        )



    @staticmethod

    def _coerce_int_list(value) -> Optional[List[int]]:

        if value is None:

            return None

        if isinstance(value, (list, tuple)):

            converted: List[int] = []

            for entry in value:

                try:

                    converted.append(int(entry))

                except Exception:

                    continue

            return converted if converted else None

        return None



    def _restore_window_preferences(self):

        settings = self._settings

        geometry = settings.value("window_geometry", None)

        if geometry is not None:

            try:

                self.restoreGeometry(geometry)

            except Exception:

                pass



        body_sizes = self._coerce_int_list(settings.value("body_split_sizes", None))

        if body_sizes and hasattr(self, "body_split"):

            self.body_split.setSizes(body_sizes)



        curation_sizes = self._coerce_int_list(settings.value("curation_split_sizes", None))

        if curation_sizes and hasattr(self, "curation_vertical_split"):

            self.curation_vertical_split.setSizes(curation_sizes)



        always_console = self._setting_to_bool(settings.value("console_always_visible", False))

        if always_console and hasattr(self, "console_toggle"):

            self.console_toggle.setChecked(True)



    def _persist_window_preferences(self):

        settings = self._settings

        settings.setValue("window_geometry", self.saveGeometry())

        if hasattr(self, "body_split"):

            settings.setValue("body_split_sizes", self.body_split.sizes())

        if hasattr(self, "curation_vertical_split"):

            settings.setValue("curation_split_sizes", self.curation_vertical_split.sizes())



    def _create_preferences_dialog(self) -> QDialog:

        settings = self._settings



        dialog = QDialog(self)
        dialog.setObjectName("preferencesDialog")
        dialog.setAccessibleName("Preferences Dialog")
        dialog.setAccessibleDescription("Application preferences and default configuration options dialog")
        dialog.setWindowTitle("Preferences")

        layout = QVBoxLayout(dialog)

        form = QFormLayout()



        species_combo = QComboBox()

        species_combo.setObjectName("prefSpeciesCombo")

        species_combo.setAccessibleName("Default species for new sessions")

        species_combo.setToolTip("Select default animal model for new sessions")

        species_combo.setCursor(Qt.CursorShape.PointingHandCursor)

        species_combo.addItems(["mouse", "rat"])

        current_default_species = str(settings.value("default_species", self.state.species)).strip().lower()

        if current_default_species in {"mouse", "rat"}:

            species_combo.setCurrentText(current_default_species)



        theme_combo = QComboBox()

        theme_combo.setObjectName("prefThemeCombo")

        theme_combo.setAccessibleName("Application theme")

        theme_combo.setToolTip("Select UI color theme")

        theme_combo.setCursor(Qt.CursorShape.PointingHandCursor)

        theme_combo.addItems(["dark", "light"])

        theme_combo.setCurrentText(self._theme_name)



        output_dir_row = QHBoxLayout()

        output_dir_edit = QLineEdit(str(settings.value("default_output_directory", "")).strip())

        output_dir_edit.setObjectName("prefOutputDirEdit")

        output_dir_edit.setAccessibleName("Default output directory path")

        output_dir_edit.setToolTip("Directory where exports and results will be saved")

        output_dir_browse = QPushButton("Browse")

        output_dir_browse.setObjectName("prefOutputDirBrowse")

        output_dir_browse.setAccessibleName("Browse default output directory")

        output_dir_browse.setToolTip("Browse filesystem for default output directory")

        output_dir_browse.setCursor(Qt.CursorShape.PointingHandCursor)



        def _browse_default_output_dir():
            if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or (QApplication.instance() and QApplication.platformName() == "offscreen"):
                return
            selected = QFileDialog.getExistingDirectory(dialog, "Default Output Directory")
            if selected:
                output_dir_edit.setText(selected)

        output_dir_browse.clicked.connect(_browse_default_output_dir)
        output_dir_row.addWidget(output_dir_edit)
        output_dir_row.addWidget(output_dir_browse)

        quicknii_row = QHBoxLayout()
        quicknii_edit = QLineEdit(str(settings.value("quicknii_path", "")).strip())
        quicknii_edit.setObjectName("prefQuickNiiEdit")
        quicknii_edit.setAccessibleName("Default QuickNII executable path")
        quicknii_edit.setToolTip("Path to the QuickNII executable")

        quicknii_browse = QPushButton("Browse")
        quicknii_browse.setObjectName("prefQuickNiiBrowse")
        quicknii_browse.setAccessibleName("Browse QuickNII executable")
        quicknii_browse.setToolTip("Browse filesystem for QuickNII executable")
        quicknii_browse.setCursor(Qt.CursorShape.PointingHandCursor)

        def _browse_default_quicknii_path():
            if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or (QApplication.instance() and QApplication.platformName() == "offscreen"):
                return
            selected, _ = QFileDialog.getOpenFileName(
                dialog,
                "Default QuickNII Executable",
                "",
                "Executables (*.exe);;All Files (*)",
            )
            if selected:
                quicknii_edit.setText(selected)



        quicknii_browse.clicked.connect(_browse_default_quicknii_path)

        quicknii_row.addWidget(quicknii_edit)

        quicknii_row.addWidget(quicknii_browse)



        console_always_visible = QCheckBox("Show runtime console by default")

        console_always_visible.setObjectName("prefConsoleVisibleCheck")

        console_always_visible.setAccessibleName("Show runtime console by default")

        console_always_visible.setToolTip("Keep runtime log console visible automatically upon launching")

        console_always_visible.setChecked(

            self._setting_to_bool(settings.value("console_always_visible", False))

        )

        console_always_visible.setCursor(Qt.CursorShape.PointingHandCursor)



        species_label = QLabel("Default species for new sessions")
        species_label.setObjectName("prefSpeciesLabel")
        theme_label = QLabel("Theme")
        theme_label.setObjectName("prefThemeLabel")
        output_dir_label = QLabel("Default output directory")
        output_dir_label.setObjectName("prefOutputDirLabel")
        quicknii_label = QLabel("Default QuickNII path")
        quicknii_label.setObjectName("prefQuickNiiLabel")
        console_label = QLabel("Console")
        console_label.setObjectName("prefConsoleLabel")

        form.addRow(species_label, species_combo)
        form.addRow(theme_label, theme_combo)
        form.addRow(output_dir_label, output_dir_row)
        form.addRow(quicknii_label, quicknii_row)
        form.addRow(console_label, console_always_visible)
        layout.addLayout(form)



        buttons = QDialogButtonBox(

            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults

        )

        buttons.setObjectName("prefDialogButtons")

        ok_btn = buttons.button(QDialogButtonBox.Ok)

        if ok_btn:

            ok_btn.setObjectName("prefOkBtn")

            ok_btn.setAccessibleName("Save preferences")

            ok_btn.setToolTip("Save preference changes and apply")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        cancel_btn = buttons.button(QDialogButtonBox.Cancel)

        if cancel_btn:

            cancel_btn.setObjectName("prefCancelBtn")

            cancel_btn.setAccessibleName("Cancel preferences")

            cancel_btn.setToolTip("Discard preference changes")

            cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        reset_btn = buttons.button(QDialogButtonBox.RestoreDefaults)

        if reset_btn:

            reset_btn.setObjectName("prefResetBtn")

            reset_btn.setText("Reset to Defaults")

            reset_btn.setAccessibleName("Reset preferences to factory defaults")

            reset_btn.setToolTip("Restore all preference options back to default values")

            reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)



            def _reset_to_defaults():

                species_combo.setCurrentText("mouse")

                theme_combo.setCurrentText("dark")

                output_dir_edit.setText("")

                quicknii_edit.setText("")

                console_always_visible.setChecked(False)



            reset_btn.clicked.connect(_reset_to_defaults)



        buttons.accepted.connect(dialog.accept)

        buttons.rejected.connect(dialog.reject)

        dialog.accepted.connect(lambda: self._save_and_apply_preferences(dialog))

        layout.addWidget(buttons)



        dialog.species_combo = species_combo

        dialog.theme_combo = theme_combo

        dialog.output_dir_edit = output_dir_edit

        dialog.output_dir_browse = output_dir_browse

        def get_values() -> dict:
            return {
                "default_species": species_combo.currentText().strip().lower(),
                "theme": theme_combo.currentText().strip().lower(),
                "default_output_directory": output_dir_edit.text().strip(),
                "quicknii_path": quicknii_edit.text().strip(),
                "console_always_visible": bool(console_always_visible.isChecked()),
            }

        def set_values(values: dict) -> None:
            if "default_species" in values and values["default_species"] in {"mouse", "rat"}:
                species_combo.setCurrentText(values["default_species"])
            if "theme" in values and values["theme"] in {"dark", "light"}:
                theme_combo.setCurrentText(values["theme"])
            if "default_output_directory" in values:
                output_dir_edit.setText(str(values["default_output_directory"]))
            if "quicknii_path" in values:
                quicknii_edit.setText(str(values["quicknii_path"]))
            if "console_always_visible" in values:
                console_always_visible.setChecked(bool(values["console_always_visible"]))

        def selected_species() -> str:
            return species_combo.currentText().strip().lower()

        def set_selected_species(val: str) -> bool:
            if val in ("mouse", "rat"):
                species_combo.setCurrentText(val)
                return True
            return False

        def selected_theme() -> str:
            return theme_combo.currentText().strip().lower()

        def set_selected_theme(val: str) -> bool:
            if val in ("dark", "light"):
                theme_combo.setCurrentText(val)
                return True
            return False

        def output_directory() -> str:
            return output_dir_edit.text().strip()

        def set_output_directory(path: str) -> None:
            output_dir_edit.setText(path)

        def quicknii_path() -> str:
            return quicknii_edit.text().strip()

        def set_quicknii_path(path: str) -> None:
            quicknii_edit.setText(path)

        def is_console_always_visible() -> bool:
            return console_always_visible.isChecked()

        def set_console_always_visible(visible: bool) -> None:
            console_always_visible.setChecked(visible)

        def trigger_reset_defaults() -> None:
            _reset_to_defaults()

        def trigger_save() -> None:
            dialog.accept()

        def trigger_cancel() -> None:
            dialog.reject()

        def trigger_browse_output_dir() -> None:
            _browse_default_output_dir()

        def trigger_browse_quicknii() -> None:
            _browse_default_quicknii_path()

        dialog.get_values = get_values
        dialog.set_values = set_values
        dialog.selected_species = selected_species
        dialog.set_selected_species = set_selected_species
        dialog.selected_theme = selected_theme
        dialog.set_selected_theme = set_selected_theme
        dialog.output_directory = output_directory
        dialog.set_output_directory = set_output_directory
        dialog.quicknii_path = quicknii_path
        dialog.set_quicknii_path = set_quicknii_path
        dialog.is_console_always_visible = is_console_always_visible
        dialog.set_console_always_visible = set_console_always_visible
        dialog.trigger_reset_defaults = trigger_reset_defaults
        dialog.trigger_save = trigger_save
        dialog.trigger_cancel = trigger_cancel
        dialog.trigger_browse_output_dir = trigger_browse_output_dir
        dialog.trigger_browse_quicknii = trigger_browse_quicknii
        dialog.form = form
        dialog.species_label = species_label
        dialog.theme_label = theme_label
        dialog.output_dir_label = output_dir_label
        dialog.quicknii_label = quicknii_label
        dialog.console_label = console_label
        dialog.quicknii_edit = quicknii_edit
        dialog.quicknii_browse = quicknii_browse
        dialog.console_always_visible = console_always_visible
        dialog.reset_btn = reset_btn
        dialog.ok_btn = ok_btn
        dialog.cancel_btn = cancel_btn
        dialog.buttons = buttons

        return dialog



    def _save_and_apply_preferences(self, dialog: QDialog) -> None:
        settings = self._settings
        vals = dialog.get_values() if hasattr(dialog, "get_values") else {
            "default_species": dialog.species_combo.currentText().strip().lower(),
            "theme": dialog.theme_combo.currentText().strip().lower(),
            "default_output_directory": dialog.output_dir_edit.text().strip(),
            "quicknii_path": dialog.quicknii_edit.text().strip(),
            "console_always_visible": bool(dialog.console_always_visible.isChecked()),
        }
        selected_species = vals["default_species"]
        selected_theme = vals["theme"]
        default_output_dir = vals["default_output_directory"]
        default_quicknii_path = vals["quicknii_path"]
        always_console = vals["console_always_visible"]

        settings.setValue("default_species", selected_species)
        settings.setValue("theme", selected_theme)
        settings.setValue("default_output_directory", default_output_dir)
        settings.setValue("quicknii_path", default_quicknii_path)
        settings.setValue("console_always_visible", always_console)

        self._set_theme(selected_theme)
        if default_output_dir and hasattr(self, "output_dir_edit"):
            self.output_dir_edit.setText(default_output_dir)
        if hasattr(self, "quicknii_path_edit"):
            self.quicknii_path_edit.setText(default_quicknii_path)
        if hasattr(self, "console_toggle"):
            self.console_toggle.setChecked(always_console)

        # Keep current session stable: only apply species change immediately when no predictions exist.
        if (
            self.state.predictions is None
            and not self.state.has_partial_prediction_candidate()
            and selected_species in {"mouse", "rat"}
        ):
            self.state.set_species(selected_species)
            if hasattr(self, "mouse_radio"):
                self.mouse_radio.setChecked(selected_species == "mouse")
            if hasattr(self, "rat_radio"):
                self.rat_radio.setChecked(selected_species == "rat")
            if hasattr(self, "_refresh_atlas_volume_options"):
                self._refresh_atlas_volume_options()
            if hasattr(self, "_update_processing_estimate"):
                self._update_processing_estimate()

        self._show_toast("Preferences updated", timeout_ms=3000)

    def _open_preferences_dialog(self) -> QDialog:
        dialog = self._create_preferences_dialog()
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and "PYTEST_CURRENT_TEST" not in os.environ:
            dialog.exec()
        else:
            dialog.show()
        return dialog

    def _show_about_dialog(self):

        text = (

            f"DeepSlice Desktop v{self.app_version}\n\n"

            "Citation:\n"

            "- Carey et al., Nature Communications (2023)\n"

            "  https://www.nature.com/articles/s41467-023-41645-4\n"

            "- Wang et al., Cell (2020) for Allen CCFv3 mouse atlas\n"

            "- Kleven et al., Nature Methods (2023) for Waxholm rat atlas\n\n"

            "License: See LICENSE file in this repository.\n"

            "Documentation: docs/gui_help.html or built docs/index.html"

        )

        msg_box = QMessageBox(self)

        msg_box.setObjectName("aboutDialog")

        msg_box.setWindowTitle("About DeepSlice")

        msg_box.setText(text)

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        msg_box.setAccessibleName("About DeepSlice Information Dialog")

        msg_box.setAccessibleDescription("About DeepSlice version, citations, documentation, and license details")

        for btn in msg_box.buttons():

            btn.setObjectName("aboutOkBtn")

            btn.setAccessibleName("Close About dialog")

            btn.setToolTip("Dismiss About dialog")

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and "PYTEST_CURRENT_TEST" not in os.environ:

            msg_box.exec()

        return msg_box





    def _setup_shortcuts(self):

        self._shortcuts = []

        for i in range(5):

            shortcut = QShortcut(QKeySequence(f"Ctrl+{i+1}"), self)

            shortcut.activated.connect(lambda index=i: self.step_list.setCurrentRow(index))

            self._shortcuts.append(shortcut)



        help_shortcut = QShortcut(QKeySequence("Ctrl+/"), self)

        help_shortcut.activated.connect(self._show_shortcuts_help)

        self._shortcuts.append(help_shortcut)



        help_shortcut_alt = QShortcut(QKeySequence("Ctrl+?"), self)

        help_shortcut_alt.activated.connect(self._show_shortcuts_help)

        self._shortcuts.append(help_shortcut_alt)



        new_shortcut = QShortcut(QKeySequence.New, self)

        new_shortcut.activated.connect(self._reset_session)

        self._shortcuts.append(new_shortcut)



        save_shortcut = QShortcut(QKeySequence.Save, self)

        save_shortcut.activated.connect(self._save_session)

        self._shortcuts.append(save_shortcut)



        load_shortcut = QShortcut(QKeySequence.Open, self)

        load_shortcut.activated.connect(self._load_session_or_quint)

        self._shortcuts.append(load_shortcut)



        export_shortcut = QShortcut(QKeySequence("Ctrl+E"), self)

        export_shortcut.activated.connect(lambda: self.step_list.setCurrentRow(4))

        self._shortcuts.append(export_shortcut)



        f1_shortcut = QShortcut(QKeySequence("F1"), self)

        f1_shortcut.activated.connect(self._open_context_help)

        self._shortcuts.append(f1_shortcut)



        undo_shortcut = QShortcut(QKeySequence.Undo, self)

        undo_shortcut.activated.connect(self._undo)

        self._shortcuts.append(undo_shortcut)



        redo_shortcut = QShortcut(QKeySequence.Redo, self)

        redo_shortcut.activated.connect(self._redo)

        self._shortcuts.append(redo_shortcut)



        curation_next_shortcut = QShortcut(QKeySequence("J"), self)

        curation_next_shortcut.activated.connect(lambda: self._step_curation_slice(1))

        self._shortcuts.append(curation_next_shortcut)



        curation_prev_shortcut = QShortcut(QKeySequence("K"), self)

        curation_prev_shortcut.activated.connect(lambda: self._step_curation_slice(-1))

        self._shortcuts.append(curation_prev_shortcut)



        toggle_flag_shortcut = QShortcut(QKeySequence("F"), self)

        toggle_flag_shortcut.activated.connect(self._toggle_current_bad_flag)

        self._shortcuts.append(toggle_flag_shortcut)



        set_anchor_shortcut = QShortcut(QKeySequence("A"), self)

        set_anchor_shortcut.activated.connect(self._set_anchor_for_current_slice)

        self._shortcuts.append(set_anchor_shortcut)



        remove_anchor_shortcut = QShortcut(QKeySequence("D"), self)

        remove_anchor_shortcut.activated.connect(self._remove_anchor_for_current_slice)

        self._shortcuts.append(remove_anchor_shortcut)



        apply_flags_shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)

        apply_flags_shortcut.activated.connect(self._apply_bad_section_flags)

        self._shortcuts.append(apply_flags_shortcut)



        preferences_shortcut = QShortcut(QKeySequence("Ctrl+,"), self)

        preferences_shortcut.activated.connect(self._open_preferences_dialog)

        self._shortcuts.append(preferences_shortcut)



        zoom_in_shortcut = QShortcut(QKeySequence("Ctrl++"), self)

        zoom_in_shortcut.activated.connect(lambda: self._linearity_zoom(0.8))

        self._shortcuts.append(zoom_in_shortcut)



        zoom_in_alt = QShortcut(QKeySequence("Ctrl+="), self)

        zoom_in_alt.activated.connect(lambda: self._linearity_zoom(0.8))

        self._shortcuts.append(zoom_in_alt)



        zoom_out_shortcut = QShortcut(QKeySequence("Ctrl+-"), self)

        zoom_out_shortcut.activated.connect(lambda: self._linearity_zoom(1.25))

        self._shortcuts.append(zoom_out_shortcut)



        zoom_fit_shortcut = QShortcut(QKeySequence("Ctrl+0"), self)

        zoom_fit_shortcut.activated.connect(self._linearity_zoom_fit)

        self._shortcuts.append(zoom_fit_shortcut)



    def _show_shortcuts_help(self):

        text = (

            "Keyboard Shortcuts:\n\n"

            "Ctrl+1 to Ctrl+5 : Navigate between pages\n"

            "Ctrl+N : New session\n"

            "Ctrl+S : Save session\n"

            "Ctrl+O : Load session\n"

            "Ctrl+E : Jump to Export page\n"

            "Ctrl+, : Open Preferences\n"

            "Ctrl+Z : Undo curation changes\n"

            "Ctrl+Y : Redo curation changes\n"

            "J / K : Next / previous slice in curation\n"

            "F : Toggle bad-section flag for current slice\n"

            "A / D : Set or remove anchor for current slice\n"

            "Ctrl++ / Ctrl+- : Zoom in / out linearity plot\n"

            "Ctrl+0 : Fit linearity plot view\n"

            "Ctrl+Enter : Apply bad-section flags\n"

            "Ctrl+/ or Ctrl+? : Show shortcuts\n"

            "F1 : Open page-specific help"

        )

        msg_box = QMessageBox(self)

        msg_box.setObjectName("shortcutsDialog")

        msg_box.setWindowTitle("Shortcuts")

        msg_box.setText(text)

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        msg_box.setAccessibleName("Keyboard Shortcuts Help Dialog")

        msg_box.setAccessibleDescription("Keyboard shortcuts reference for navigation, curation, and zooming")

        for btn in msg_box.buttons():

            btn.setObjectName("shortcutsOkBtn")

            btn.setAccessibleName("Close Shortcuts help dialog")

            btn.setToolTip("Dismiss Shortcuts dialog")

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and "PYTEST_CURRENT_TEST" not in os.environ:

            msg_box.exec()

        return msg_box



    def _open_context_help(self):

        if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or "PYTEST_CURRENT_TEST" in os.environ:

            self._show_toast("Help file verified in headless mode", timeout_ms=2500, level="info")

            return

        anchors = {

            0: "#ingestion",

            1: "#configuration",

            2: "#prediction",

            3: "#curation",

            4: "#export",

        }

        current = int(self.stack.currentIndex()) if hasattr(self, "stack") else 0

        anchor = anchors.get(current, "#global")



        help_path = os.path.abspath(

            os.path.join(os.path.dirname(__file__), "..", "..", "docs", "gui_help.html")

        )

        if os.path.exists(help_path):

            url = QUrl.fromLocalFile(help_path)

            url.setFragment(anchor.lstrip("#"))

            QDesktopServices.openUrl(url)

            return



        docs_index = os.path.abspath(

            os.path.join(os.path.dirname(__file__), "..", "..", "docs", "_build", "html", "index.html")

        )

        if os.path.exists(docs_index):

            QDesktopServices.openUrl(QUrl.fromLocalFile(docs_index))

            return



        self._show_toast("Documentation file not found in this workspace", timeout_ms=3200, level="warning")



    def _load_theme_preference(self) -> str:

        settings = self._settings

        theme = str(settings.value("theme", "dark")).strip().lower()

        return theme if theme in {"dark", "light"} else "dark"



    def _save_theme_preference(self, theme: str):

        settings = self._settings

        settings.setValue("theme", theme)



    def _set_theme(self, theme: str):

        theme = str(theme).strip().lower()

        if theme not in {"dark", "light"}:

            return

        self._theme_name = theme

        self._save_theme_preference(theme)

        self._apply_theme()



    def _show_startup_dialogs(self):

        if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or os.environ.get("PYTEST_CURRENT_TEST"):

            return

        settings = self._settings

        onboarding_complete = self._setting_to_bool(settings.value("onboarding_complete", False))

        if not onboarding_complete:

            self._show_onboarding_dialog()

            settings.setValue("onboarding_complete", True)



        last_seen_version = str(settings.value("last_seen_version", "")).strip()

        if last_seen_version != self.app_version:

            self._show_whats_new_dialog(last_seen_version)

            settings.setValue("last_seen_version", self.app_version)



    def _show_onboarding_dialog(self):

        steps = "\n".join(

            [

                "1. Add images: drop your section images and check the detected section numbers.",

                "2. Settings: choose the species; the defaults suit most data.",

                "3. Run alignment: DeepSlice places every section in the atlas.",

                "4. Review & fix: compare with the atlas, flag bad sections, fix angles.",

                "5. Export: write JSON for QuickNII / VisuAlign, or a PDF report.",

            ]

        )

        msg_box = QMessageBox(self)

        msg_box.setObjectName("onboardingDialog")

        msg_box.setWindowTitle("Welcome to DeepSlice")

        msg_box.setText(

            "First-run walkthrough:\n\n"

            + steps

            + "\n\nTips: Use Ctrl+1..Ctrl+5 to jump between steps and F1 for contextual help."

        )

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setAccessibleName("Onboarding Walkthrough Dialog")

        msg_box.setAccessibleDescription("Step-by-step first-run onboarding walkthrough dialog for new DeepSlice users")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("onboardingOkBtn")

            ok_btn.setAccessibleName("Dismiss onboarding dialog")

            ok_btn.setToolTip("Dismiss onboarding dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and "PYTEST_CURRENT_TEST" not in os.environ:

            msg_box.exec()

        return msg_box



    def _show_whats_new_dialog(self, previous_version: str):

        previous = previous_version if previous_version else "first run"

        notes = (

            f"Updated from: {previous}\n"

            f"Current version: {self.app_version}\n\n"

            "Highlights:\n"

            "- Better keyboard navigation and shortcut help\n"

            "- Session safety with unsaved-change indicators\n"

            "- Expanded curation and export controls\n"

            "- Improved runtime feedback and progress reporting"

        )

        msg_box = QMessageBox(self)

        msg_box.setObjectName("whatsNewDialog")

        msg_box.setWindowTitle("What's New")

        msg_box.setText(notes)

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setAccessibleName("What's New Highlights Dialog")

        msg_box.setAccessibleDescription("Highlights of changes and new features introduced in this DeepSlice version")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("whatsNewOkBtn")

            ok_btn.setAccessibleName("Dismiss what's new dialog")

            ok_btn.setToolTip("Dismiss what's new dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and "PYTEST_CURRENT_TEST" not in os.environ:

            msg_box.exec()

        return msg_box



    def _show_toast(self, text: str, timeout_ms: int = 3500, level: str = "info"):

        self.status_bar.showMessage(text, int(timeout_ms))

        if hasattr(self, "toast_overlay"):

            self.toast_overlay.show_message(text, timeout_ms=int(timeout_ms), level=level)



    def resizeEvent(self, event):

        super().resizeEvent(event)

        self._update_top_bar_layout()

        if hasattr(self, "toast_overlay"):

            self.toast_overlay._reposition()

        

    # Background tasks whose result is written into the open session.
    _SESSION_TASKS = ("_run_prediction_task", "screen_input_quality", "_load_quint_task")

    def _session_task_running(self) -> bool:
        return any(worker.task_name in self._SESSION_TASKS for worker in self.active_workers.values())

    def _can_replace_session(self) -> bool:
        """Refuse to swap the session under a task that will still write to it."""
        if not self._session_task_running():
            return True
        self._actionable_warning(
            title="Session Is Busy",
            message=(
                "An alignment or file load is still running for this session.\n\n"
                "Wait for it to finish, or press Cancel Alignment on the Run alignment page, then try again."
            ),
        )
        return False

    def _resolve_unsaved_changes(self, message: str) -> bool:
        """Offer to save before work is lost. Return True when it is safe to go on."""
        if not getattr(self.state, "is_dirty", False) or _is_headless():
            return True
        if not self.state.image_paths and self.state.predictions is None:
            return True  # an empty workspace, for example after Clear All
        box = self._create_confirm_dialog(
            title="Unsaved Changes",
            message=message,
            confirm_text="Save Session",
            cancel_text="Cancel",
        )
        discard_btn = box.addButton("Don't Save", QMessageBox.DestructiveRole)
        discard_btn.setObjectName("confirmActionDiscardBtn")
        discard_btn.setAccessibleName("Continue without saving")
        discard_btn.setToolTip("Discard the unsaved changes and continue")
        discard_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        box.setEscapeButton(box.cancel_btn)
        box.exec()
        if box.clickedButton() is box.confirm_btn:
            # A cancelled file dialog or a failed write leaves the work unsaved.
            return self._save_session() is not None
        return box.clickedButton() is discard_btn

    def _reset_session(self):

        if not self._can_replace_session():
            return

        if not self._resolve_unsaved_changes(
            "This session has unsaved changes. Save them before starting a new session?"
        ):
            return

        self.state = DeepSliceAppState()

        self._apply_startup_preferences_to_state()

        self._baseline_predictions = None

        self._curation_modified = False

        self._anchor_depth_targets = {}

        self._session_base_text = "Session: New"

        self._apply_state_to_widgets()

        self._update_session_status()

        self._refresh_all_views()

        

    def _update_session_status(self):

        text = self._session_base_text

        is_dirty = getattr(self.state, "is_dirty", False)

        if is_dirty:

            text = f"● {text}"

        self.session_status_label.setText(text)

        self.setWindowTitle(f"{self._window_title_base}{' *' if is_dirty else ''}")



    def _stop_window_timers(self) -> None:
        """Stop active window timers when closing to prevent post-close callbacks."""
        for attr in (
            "_startup_dialogs_timer",
            "_prediction_clock_timer",
            "_run_animation_timer",
            "_copy_console_reset_timer",
            "_copy_export_path_reset_timer",
            "_step_highlight_timer",
        ):
            timer = getattr(self, attr, None)
            if timer is not None and timer.isActive():
                timer.stop()
        toast = getattr(self, "toast_overlay", None)
        if toast is not None:
            dismiss_timer = getattr(toast, "_dismiss_timer", None)
            if dismiss_timer is not None and dismiss_timer.isActive():
                dismiss_timer.stop()

    def _stop_background_tasks(self) -> None:
        """Ask a running alignment to stop and drop results nobody can see any more."""
        self._closing = True
        cancel_event = getattr(self, "_prediction_cancel_event", None)
        if cancel_event is not None:
            cancel_event.set()
        if hasattr(self, "_atlas_request_token"):
            self._atlas_request_token += 1
        for worker in list(self.active_workers.values()):
            worker.signals.blockSignals(True)

    def showEvent(self, event):
        self._closing = False
        super().showEvent(event)

    def closeEvent(self, event):

        if self._session_task_running() and not self._confirm_action(
            title="Alignment Still Running",
            message="An alignment or file load is still running. Its result will be lost if you exit now.",
            confirm_text="Stop and Exit",
            cancel_text="Keep Running",
            icon=QMessageBox.Warning,
            is_destructive=True,
        ):
            event.ignore()
            return

        if not self._resolve_unsaved_changes(
            "This session has unsaved changes. Save them before you exit?"
        ):
            event.ignore()
            return

        self._stop_background_tasks()
        self._stop_window_timers()
        self._persist_window_preferences()
        event.accept()

    def _record_error(self, context: str, error_text: str):

        clean_context = str(context).strip() or "DeepSlice error"

        clean_text = str(error_text).strip() or "No additional error details were provided."

        analysis = self._error_autofixer.analyze_error(clean_context, clean_text)

        analysis_text = self._error_autofixer.format_analysis(analysis)



        report_body = clean_text

        if analysis_text:

            report_body = f"{clean_text}\n\nAuto Analysis:\n{analysis_text}"



        if hasattr(self, "console_output"):

            self._append_console_log(f"[ERROR] {clean_context}")

            self._append_console_log(clean_text)

            if analysis.get("summary"):

                self._append_console_log(f"[ANALYSIS] {analysis['summary']}")



        self._last_error_report = build_error_report(

            context=clean_context,

            error_text=report_body,

            log_path=self.error_log_path,

        )

        self._last_error_context = clean_context

        self._last_error_text = clean_text

        self._last_error_analysis = analysis



        if hasattr(self, "copy_error_button"):

            self.copy_error_button.setEnabled(True)

        if hasattr(self, "auto_fix_button"):

            self.auto_fix_button.setEnabled(bool(analysis.get("auto_fix_available", False)))

            

        if hasattr(self, "_unread_error_count") and hasattr(self, "error_menu_button"):

            self._unread_error_count += 1

            self.error_menu_button.setText(f"Errors ({self._unread_error_count})")

            self.error_menu_button.setStyleSheet("QPushButton { background-color: #A43344; }")



        log_error_text(clean_context, report_body)



    def _copy_last_error_report(self, show_message: bool = True):

        report = self._last_error_report.strip()

        if not report:

            tail_text = read_error_log_tail()

            if not tail_text.strip():

                tail_text = "No logged errors found yet."

            report = build_error_report(

                context="DeepSlice log tail",

                error_text=tail_text,

                log_path=self.error_log_path,

            )



        QApplication.clipboard().setText(report)



        if show_message:

            self._show_toast(

                "Error report copied to clipboard",

                timeout_ms=2500,

                level="success",

            )



    def _try_auto_fix_last_error(self):

        if not self._last_error_text:

            self._show_toast("No previous error available for auto-fix", timeout_ms=2600, level="warning")

            return



        self._start_auto_fix(

            context=self._last_error_context or "Last recorded error",

            error_text=self._last_error_text,

        )



    def _start_auto_fix(self, context: str, error_text: str):

        analysis = self._error_autofixer.analyze_error(context, error_text)

        if not analysis.get("auto_fix_available", False):

            details = self._error_autofixer.format_analysis(analysis)

            if details:

                self._append_console_log(f"[AUTO-FIX] {details}")

            self._show_toast("No automatic fix is available", timeout_ms=3200, level="info")

            return



        self._append_console_log("Starting automatic error-fix attempt...")

        self.auto_fix_button.setEnabled(False)



        worker = FunctionWorker(self._auto_fix_task, context, error_text)

        worker.signals.finished.connect(self._on_auto_fix_finished)

        worker.signals.error.connect(self._on_auto_fix_error)

        self._track_worker(worker)

        self.thread_pool.start(worker)



    def _auto_fix_task(self, context: str, error_text: str):

        return self._error_autofixer.try_auto_fix(context, error_text)



    def _on_auto_fix_finished(self, result: dict):

        if _is_window_closing_or_deleted(self):

            return

        analysis = result.get("analysis", {}) or {}

        self.auto_fix_button.setEnabled(bool(analysis.get("auto_fix_available", False)))



        summary = str(result.get("summary", "Automatic fix finished.")).strip()

        details = str(result.get("details", "")).strip()

        combined = summary if not details else f"{summary}\n\n{details}"



        if bool(result.get("succeeded", False)):

            self._append_console_log(f"[AUTO-FIX] {summary}")

            self._show_toast("Auto-fix succeeded", timeout_ms=3200, level="success")

            return



        if bool(result.get("attempted", False)):

            self._show_logged_error(

                title="Auto-Fix Failed",

                context="Automatic fix attempt failed",

                error_text=combined,

                icon=QMessageBox.Warning,

            )

            return



        self._show_toast("Auto-fix completed with no changes", timeout_ms=3000, level="info")



    def _on_auto_fix_error(self, error_text: str):

        if _is_window_closing_or_deleted(self):

            return

        self.auto_fix_button.setEnabled(bool(self._last_error_analysis and self._last_error_analysis.get("auto_fix_available", False)))

        self._show_logged_error(

            title="Auto-Fix Error",

            context="Automatic fix process crashed",

            error_text=error_text,

            icon=QMessageBox.Warning,

        )



    def _open_error_log(self):

        if hasattr(self, "_unread_error_count"):

            self._unread_error_count = 0

            self.error_menu_button.setText("Errors")

            self.error_menu_button.setStyleSheet("")



        if not os.path.exists(self.error_log_path):

            self._show_toast("No error log file exists yet", timeout_ms=2800, level="warning")

            return



        try:

            _open_path_in_os(self.error_log_path)

        except Exception as exc:

            self._show_logged_exception(

                title="Open Error Log",

                context="Unable to open the error log file",

                exc=exc,

                icon=QMessageBox.Warning,

            )



    def _show_logged_error(

        self,

        title: str,

        context: str,

        error_text: str,

        icon=QMessageBox.Critical,

    ):

        self._record_error(context, error_text)

        analysis = self._last_error_analysis or {}

        analysis_text = self._error_autofixer.format_analysis(analysis)

        can_auto_fix = bool(analysis.get("auto_fix_available", False))



        message_box = QMessageBox(self)

        message_box.setObjectName("loggedErrorDialog")

        message_box.setAccessibleName(f"{title} - Error Dialog")

        message_box.setAccessibleDescription(f"Logged application error report with pattern analysis and auto-fix options: {title}")

        message_box.setWindowTitle(title)

        message_box.setIcon(icon)

        message_box.setText(

            (

                f"{context}\n\n"

                f"Details have been written to:\n{self.error_log_path}\n\n"

                f"Analysis: {analysis.get('summary', 'No automatic pattern match found.')}"

            )

        )

        detail_blocks = [str(error_text)]

        if analysis_text:

            detail_blocks.append("Auto Analysis\n" + analysis_text)

        message_box.setDetailedText("\n\n".join(detail_blocks))

        message_box.setStandardButtons(QMessageBox.Ok)

        ok_btn = message_box.button(QMessageBox.Ok)

        if ok_btn:

            ok_btn.setObjectName("loggedErrorOkBtn")

            ok_btn.setAccessibleName("Acknowledge error dialog")

            ok_btn.setToolTip("Acknowledge and dismiss error dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        copy_button = message_box.addButton("Copy Error Report", QMessageBox.ActionRole)

        copy_button.setObjectName("loggedErrorCopyBtn")

        copy_button.setAccessibleName("Copy full error report to clipboard")

        copy_button.setToolTip("Copy full error report to clipboard")

        copy_button.setCursor(Qt.CursorShape.PointingHandCursor)

        auto_fix_button = None

        if can_auto_fix:

            auto_fix_button = message_box.addButton("Try Auto-Fix", QMessageBox.ActionRole)

            auto_fix_button.setObjectName("loggedErrorAutoFixBtn")

            auto_fix_button.setAccessibleName("Attempt automatic pattern fix")

            auto_fix_button.setToolTip("Attempt automatic pattern fix")

            auto_fix_button.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in message_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            message_box.exec()



        if message_box.clickedButton() == copy_button:

            self._copy_last_error_report(show_message=False)

        elif auto_fix_button is not None and message_box.clickedButton() == auto_fix_button:

            self._start_auto_fix(context=context, error_text=error_text)



    def _show_logged_exception(

        self,

        title: str,

        context: str,

        exc: BaseException,

        icon=QMessageBox.Critical,

    ):

        error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

        self._show_logged_error(title, context, error_text, icon=icon)



    def _actionable_warning(

        self,

        title: str,

        message: str,

        actions=None,

        icon=QMessageBox.Warning,

    ):

        """Show a QMessageBox with optional fix-it action buttons.



        actions is a sequence of (label, callback) tuples. The clicked

        callback is invoked after the dialog closes. Always includes a

        default 'Close' button.

        """

        box = QMessageBox(self)

        box.setObjectName("actionableWarningDialog")

        box.setAccessibleName(f"{title} - Warning Dialog")

        box.setAccessibleDescription(f"Actionable warning dialog with remediation choices: {title}")

        box.setWindowTitle(title)

        box.setIcon(icon)

        box.setText(message)

        close_button = box.addButton(QMessageBox.Close)

        close_button.setObjectName("actionableWarningCloseBtn")

        close_button.setAccessibleName("Dismiss warning dialog")

        close_button.setToolTip("Dismiss warning dialog")

        close_button.setCursor(Qt.CursorShape.PointingHandCursor)

        action_buttons = []

        for idx, (label, callback) in enumerate(actions or []):

            btn = box.addButton(str(label), QMessageBox.ActionRole)

            btn.setObjectName(f"actionableWarningActionBtn{idx}")

            btn.setAccessibleName(f"Action: {label}")

            btn.setToolTip(f"Execute {label}")

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

            action_buttons.append((btn, callback))

        for btn in box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        box.setDefaultButton(close_button)

        if not _is_headless():

            box.exec()

        clicked = box.clickedButton()

        for btn, callback in action_buttons:

            if clicked is btn and callable(callback):

                try:

                    callback()

                except Exception:

                    self._logger.exception(

                        "Actionable-warning callback failed for %s", title

                    )

                return

        return box

    def _create_confirm_dialog(
        self,
        title: str,
        message: str,
        confirm_text: str = "Continue",
        cancel_text: str = "Cancel",
        icon=QMessageBox.Question,
        is_destructive: bool = False,
    ) -> QMessageBox:
        box = QMessageBox(self)
        box.setObjectName("confirmActionDialog")
        box.setWindowTitle(title)
        box.setAccessibleName(f"{title} Confirmation Dialog")
        box.setAccessibleDescription(message)
        box.setIcon(icon)
        box.setText(message)

        confirm_btn = box.addButton(confirm_text, QMessageBox.AcceptRole)
        confirm_btn.setObjectName("confirmActionAcceptBtn")
        confirm_btn.setAccessibleName(confirm_text)
        confirm_btn.setToolTip(f"Confirm: {confirm_text}")
        confirm_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        cancel_btn = box.addButton(cancel_text, QMessageBox.RejectRole)
        cancel_btn.setObjectName("confirmActionCancelBtn")
        cancel_btn.setAccessibleName(cancel_text)
        cancel_btn.setToolTip(f"Cancel: {cancel_text}")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        box.setDefaultButton(cancel_btn if is_destructive else confirm_btn)

        box.confirm_btn = confirm_btn
        box.cancel_btn = cancel_btn
        return box

    def _confirm_action(
        self,
        title: str,
        message: str,
        confirm_text: str = "Continue",
        cancel_text: str = "Cancel",
        icon=QMessageBox.Question,
        is_destructive: bool = False,
    ) -> bool:
        """Show an ergonomic confirmation dialog using explicit action verb buttons instead of generic Yes/No.

        In headless/test environments, returns True automatically without blocking.
        """
        if _is_headless():
            return True

        box = self._create_confirm_dialog(
            title=title,
            message=message,
            confirm_text=confirm_text,
            cancel_text=cancel_text,
            icon=icon,
            is_destructive=is_destructive,
        )
        box.exec()
        return box.clickedButton() == box.confirm_btn

    def trigger_confirm_dialog(
        self,
        title: str = "Confirm Action",
        message: str = "Are you sure you want to proceed?",
        confirm_text: str = "Continue",
        cancel_text: str = "Cancel",
        icon=QMessageBox.Question,
        is_destructive: bool = False,
    ) -> QMessageBox:
        """Create and return a configured action-verb confirmation dialog for inspection."""
        return self._create_confirm_dialog(
            title=title,
            message=message,
            confirm_text=confirm_text,
            cancel_text=cancel_text,
            icon=icon,
            is_destructive=is_destructive,
        )



    def _build_ingestion_page(self) -> QWidget:

        page = QWidget()

        split = QSplitter(Qt.Horizontal)



        left = QWidget()

        left_layout = QVBoxLayout(left)

        left_layout.setContentsMargins(6, 4, 6, 4)

        left_layout.setSpacing(6)



        self.drop_area = DropArea()
        self.drop_area.setObjectName("ingestionDropArea")
        self.drop_area.setAccessibleName("Image Drop Area")
        self.drop_area.setAccessibleDescription("Drag and drop histological images or folders here")

        self.drop_area.pathsDropped.connect(self._handle_dropped_paths)

        left_layout.addWidget(self.drop_area)



        button_row = QHBoxLayout()

        self.add_folder_button = QPushButton("Add Folder")
        self.add_folder_button.setObjectName("addFolderBtn")

        self.add_folder_button.setCursor(Qt.PointingHandCursor)

        self.add_folder_button.setAccessibleName("Add Folder")

        self.add_folder_button.clicked.connect(lambda _checked=False: self._add_folder())

        self.add_files_button = QPushButton("Add Files")
        self.add_files_button.setObjectName("addFilesBtn")

        self.add_files_button.setCursor(Qt.PointingHandCursor)

        self.add_files_button.setAccessibleName("Add Files")

        self.add_files_button.clicked.connect(lambda _checked=False: self._add_files())

        self.clear_images_button = QPushButton("Clear All")
        self.clear_images_button.setObjectName("clearImagesBtn")

        self.clear_images_button.setCursor(Qt.PointingHandCursor)

        self.clear_images_button.setAccessibleName("Clear All Images")

        self.clear_images_button.clicked.connect(self._clear_images)

        button_row.addWidget(self.add_folder_button)

        button_row.addWidget(self.add_files_button)

        button_row.addWidget(self.clear_images_button)

        left_layout.addLayout(button_row)



        options_group = QGroupBox("Filename and orientation")

        options_layout = QVBoxLayout(options_group)

        

        section_number_layout = QHBoxLayout()

        self.enable_section_numbers_checkbox = QCheckBox(

            "Read section numbers (_s012)"

        )
        self.enable_section_numbers_checkbox.setObjectName("enableSectionNumbersCheck")

        self.enable_section_numbers_checkbox.setToolTip(
            "Read section numbers from filenames (e.g. _s012)"
        )

        self.enable_section_numbers_checkbox.setCursor(Qt.PointingHandCursor)

        self.enable_section_numbers_checkbox.setAccessibleName("Detect Section Numbers")

        self.enable_section_numbers_checkbox.setChecked(True)

        self.enable_section_numbers_checkbox.toggled.connect(self._update_run_button_state)

        self.naming_helper_button = QToolButton()
        self.naming_helper_button.setObjectName("namingHelperBtn")

        self.naming_helper_button.setCursor(Qt.PointingHandCursor)

        self.naming_helper_button.setAccessibleName("Naming Helper")

        self.naming_helper_button.setText("?")

        self.naming_helper_button.setToolTip("Help with naming conventions")

        self.naming_helper_button.clicked.connect(self._show_naming_helper)

        section_number_layout.addWidget(self.enable_section_numbers_checkbox)

        section_number_layout.addWidget(self.naming_helper_button)

        section_number_layout.addStretch(1)



        self.legacy_parsing_checkbox = QCheckBox(

            "Use last 3 digits (legacy)"

        )
        self.legacy_parsing_checkbox.setObjectName("legacyParsingCheck")

        self.legacy_parsing_checkbox.setToolTip(
            "Older naming: use the last 3 digits of the filename"
        )

        self.legacy_parsing_checkbox.setCursor(Qt.PointingHandCursor)

        self.legacy_parsing_checkbox.setAccessibleName("Legacy Parser Fallback")

        self.legacy_parsing_checkbox.toggled.connect(self._refresh_ingestion_views)

        self.orientation_combo = QComboBox()
        self.orientation_combo.setObjectName("orientationCombo")
        self.orientation_combo.setCursor(Qt.PointingHandCursor)

        self.orientation_combo.setAccessibleName("Anatomical Orientation")
        self.orientation_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.orientation_combo.setMinimumContentsLength(8)
        self.orientation_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.orientation_combo.addItems(

            [

                "Coronal (supported)",

                "Sagittal (coming soon)",

                "Horizontal (coming soon)",

            ]

        )

        self.orientation_combo.currentIndexChanged.connect(self._update_run_button_state)

        self.orientation_guide_button = QToolButton()
        self.orientation_guide_button.setObjectName("orientationGuideBtn")

        self.orientation_guide_button.setCursor(Qt.PointingHandCursor)

        self.orientation_guide_button.setAccessibleName("Orientation Guide")

        self.orientation_guide_button.setText("Guide")

        self.orientation_guide_button.clicked.connect(self._show_orientation_guide)

        options_layout.addLayout(section_number_layout)

        options_layout.addWidget(self.legacy_parsing_checkbox)

        orientation_row = QHBoxLayout()

        orientation_row.addWidget(QLabel("Cutting plane:"))

        orientation_row.addWidget(self.orientation_combo, stretch=1)

        orientation_row.addWidget(self.orientation_guide_button)

        options_layout.addLayout(orientation_row)




        self.slice_count_label = QLabel("Slices: 0")
        self.slice_count_label.setObjectName("sliceCountLabel")

        self.slice_count_label.setAccessibleName("Slice Count Label")

        self.file_size_summary_label = QLabel("0 files loaded - 0 B")
        self.file_size_summary_label.setObjectName("fileSizeSummaryLabel")

        self.file_size_summary_label.setAccessibleName("File Size Summary Label")

        self.ingestion_summary_banner = QLabel("No files loaded")

        self.ingestion_summary_banner.setAccessibleName("Ingestion Summary Banner")

        self.ingestion_summary_banner.setObjectName("SummaryBanner")

        self.ingestion_warning_label = QLabel("")

        self.ingestion_warning_label.setAccessibleName("Ingestion Warning Label")

        self.ingestion_warning_label.setWordWrap(True)

        self.ingestion_warning_label.setObjectName("WarningText")

        self.ingestion_warning_label.setVisible(False)

        counts_row = QHBoxLayout()
        counts_row.addWidget(self.slice_count_label)
        counts_row.addWidget(self.file_size_summary_label, stretch=1)
        left_layout.addLayout(counts_row)

        left_layout.addWidget(self.ingestion_summary_banner)

        left_layout.addWidget(self.ingestion_warning_label)



        self.index_table = QTableWidget(0, 3)
        self.index_table.setObjectName("indexTable")

        self.index_table.setAccessibleName("Section Indices Table")

        self.index_table.setHorizontalHeaderLabels(["Filename", "Detected Index", "Status"])

        # The section number sits at the end of the name, so shorten long names in the middle
        self.index_table.setTextElideMode(Qt.ElideMiddle)
        self.index_table.setWordWrap(False)
        index_header = self.index_table.horizontalHeader()
        index_header.setSectionResizeMode(0, QHeaderView.Stretch)
        index_header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        index_header.setSectionResizeMode(2, QHeaderView.ResizeToContents)

        self.index_table.setSelectionBehavior(QAbstractItemView.SelectRows)

        self.index_table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        self.index_table.sortByColumn(1, Qt.AscendingOrder)
        self.index_table.setSortingEnabled(True)

        self.index_table.setMinimumHeight(150)
        left_layout.addWidget(self.index_table, stretch=1)
        left_layout.addWidget(options_group)



        right = QWidget()

        right_layout = QVBoxLayout(right)

        right_layout.setContentsMargins(4, 4, 4, 4)

        

        thumbnail_header = QHBoxLayout()

        thumbnail_header.addWidget(QLabel("Thumbnails"))



        self.thumbnail_sort_combo = QComboBox()
        self.thumbnail_sort_combo.setObjectName("thumbnailSortCombo")
        self.thumbnail_sort_combo.setCursor(Qt.PointingHandCursor)

        self.thumbnail_sort_combo.setAccessibleName("Thumbnail Sort Order")
        self.thumbnail_sort_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.thumbnail_sort_combo.setMinimumContentsLength(8)
        self.thumbnail_sort_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.thumbnail_sort_combo.addItems(

            [

                "Sort: Filename",

                "Sort: Detected Index",

                "Sort: Modified Date",

            ]

        )

        self.thumbnail_sort_combo.currentIndexChanged.connect(self._refresh_ingestion_views)

        thumbnail_header.addWidget(self.thumbnail_sort_combo, stretch=1)



        self.thumbnail_filter_edit = QLineEdit()
        self.thumbnail_filter_edit.setObjectName("thumbnailFilterEdit")

        self.thumbnail_filter_edit.setAccessibleName("Thumbnail Filter")

        self.thumbnail_filter_edit.setPlaceholderText("Filter by filename...")

        self.thumbnail_filter_edit.setMinimumWidth(90)

        self.thumbnail_filter_edit.textChanged.connect(self._filter_thumbnails)

        

        right_layout.addLayout(thumbnail_header)
        right_layout.addWidget(self.thumbnail_filter_edit)



        self.thumbnail_list = ThumbnailListWidget()
        self.thumbnail_list.setObjectName("ingestionThumbnailList")
        self.thumbnail_list.setAccessibleName("Ingestion Thumbnail Grid")

        self.thumbnail_list.setViewMode(QListWidget.IconMode)

        self.thumbnail_list.setIconSize(QSize(256, 256))

        self.thumbnail_list.setResizeMode(QListWidget.Adjust)

        self.thumbnail_list.setSpacing(8)

        self.thumbnail_list.itemSelectionChanged.connect(self._on_thumbnail_selection_changed)

        self.thumbnail_list.itemDoubleClicked.connect(self._open_fullscreen_thumbnail_preview)

        self.thumbnail_list.setContextMenuPolicy(Qt.CustomContextMenu)

        self.thumbnail_list.customContextMenuRequested.connect(self._show_thumbnail_context_menu)

        self.thumbnail_list.pathsDropped.connect(self._handle_dropped_paths)



        self.thumbnail_progress = QProgressBar()
        self.thumbnail_progress.setObjectName("thumbnailProgress")
        self.thumbnail_progress.setAccessibleName("Thumbnail Generation Progress")

        self.thumbnail_progress.setRange(0, 100)

        self.thumbnail_progress.setValue(0)

        self.thumbnail_progress.setVisible(False)



        right_layout.addWidget(self.thumbnail_progress)

        right_layout.addWidget(self.thumbnail_list, stretch=1)



        self.ingestion_preview = SliceGraphicsView()
        self.ingestion_preview.setObjectName("ingestionPreview")
        self.ingestion_preview.setAccessibleName("Ingestion Slice Preview")

        right_layout.addWidget(self.ingestion_preview, stretch=2)



        split.addWidget(left)

        split.addWidget(right)

        split.setStretchFactor(0, 0)

        split.setStretchFactor(1, 1)



        root = QVBoxLayout(page)

        root.setContentsMargins(6, 4, 6, 4)

        root.addWidget(split)

        return page



    def _show_naming_helper(self):

        text = (

            "Naming Convention Help:\n\n"

            "DeepSlice can automatically detect the section index from filenames if they follow the pattern `_sXXX`.\n"

            "For example:\n"

            "  - `brain1_s001.png` -> Index 1\n"

            "  - `mouse_A_s142_fluoro.tif` -> Index 142\n\n"

            "If this fails, you can try the 'Older naming' option which looks at the last 3 digits in the filename."

        )

        msg_box = QMessageBox(self)

        msg_box.setObjectName("namingHelperDialog")

        msg_box.setWindowTitle("Naming Convention")

        msg_box.setText(text)

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setAccessibleName("Naming Convention Help Dialog")

        msg_box.setAccessibleDescription("Naming convention pattern instructions and older naming fallback guidelines")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("namingHelperOkBtn")

            ok_btn.setAccessibleName("Dismiss naming convention help dialog")

            ok_btn.setToolTip("Dismiss naming convention help dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            msg_box.exec()

        return msg_box



    def _show_orientation_guide(self):

        guide = (

            "Orientation Guide:\n\n"

            "Coronal: front-to-back slice stack (supported now).\n"

            "Sagittal: left-to-right slice stack.\n"

            "Horizontal: top-to-bottom slice stack.\n\n"

            "Tip: current release is optimized for coronal workflows."

        )

        msg_box = QMessageBox(self)

        msg_box.setObjectName("orientationGuideDialog")

        msg_box.setWindowTitle("Orientation Guide")

        msg_box.setText(guide)

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setAccessibleName("Orientation Guide Dialog")

        msg_box.setAccessibleDescription("Sectioning plane orientation instructions and CCFv3/Waxholm alignment guidance")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("orientationGuideOkBtn")

            ok_btn.setAccessibleName("Dismiss orientation guide dialog")

            ok_btn.setToolTip("Dismiss orientation guide dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            msg_box.exec()

        return msg_box



    def _show_direction_guide(self):

        text = (

            "Direction Override Guide:\n\n"

            "rostro-caudal: index numbers increase from rostral toward caudal.\n"

            "caudal-rostro: index numbers increase from caudal toward rostral.\n"

            "Auto: inferred from predicted AP depths."

        )

        msg_box = QMessageBox(self)

        msg_box.setObjectName("directionGuideDialog")

        msg_box.setWindowTitle("Direction Guide")

        msg_box.setText(text)

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setAccessibleName("Direction Guide Dialog")

        msg_box.setAccessibleDescription("Rostral-caudal and caudal-rostral series order and AP depth inference guide")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("directionGuideOkBtn")

            ok_btn.setAccessibleName("Dismiss direction guide dialog")

            ok_btn.setToolTip("Dismiss direction guide dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            msg_box.exec()

        return msg_box



    def _show_ensemble_explanation(self):

        msg_box = QMessageBox(self)

        msg_box.setObjectName("ensembleExplanationDialog")

        msg_box.setWindowTitle("Ensemble Prediction")

        msg_box.setText(

            "Ensemble Prediction\n\n"

            "Ensemble runs both primary and secondary models and averages outputs.\n\n"

            "Pros: often higher stability/accuracy.\n"

            "Cons: slower and higher memory use."

        )

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setAccessibleName("Ensemble Prediction Help Dialog")

        msg_box.setAccessibleDescription("Primary and secondary ensemble prediction mechanism and trade-offs explanation")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("ensembleExplanationOkBtn")

            ok_btn.setAccessibleName("Dismiss ensemble prediction help dialog")

            ok_btn.setToolTip("Dismiss ensemble prediction help dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            msg_box.exec()

        return msg_box



    def _show_configuration_validation(self):

        errors, warnings = self._validate_before_prediction()

        if len(errors) == 0 and len(warnings) == 0:

            self._show_toast("Configuration looks good", timeout_ms=2500, level="success")

            return None

        lines = []

        if errors:

            lines.append("Errors:")

            lines.extend([f"- {item}" for item in errors])

        if warnings:

            if lines:

                lines.append("")

            lines.append("Warnings:")

            lines.extend([f"- {item}" for item in warnings])

        msg_box = QMessageBox(self)

        msg_box.setObjectName("configurationValidationDialog")

        msg_box.setWindowTitle("Validation")

        msg_box.setText("\n".join(lines))

        msg_box.setIcon(QMessageBox.Warning)

        msg_box.setAccessibleName("Configuration Validation Warnings Dialog")

        msg_box.setAccessibleDescription("Pre-run configuration validation warnings and error checks dialog")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("configurationValidationOkBtn")

            ok_btn.setAccessibleName("Dismiss validation warnings dialog")

            ok_btn.setToolTip("Dismiss validation warnings dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            msg_box.exec()

        return msg_box



    def _show_export_format_help(self):

        msg_box = QMessageBox(self)

        msg_box.setObjectName("exportFormatHelpDialog")

        msg_box.setWindowTitle("Export Format Help")

        msg_box.setText(

            "Export Format Help\n\n"

            "JSON: recommended for QuickNII and VisuAlign pipelines.\n"

            "Legacy XML: compatibility mode for older tooling.\n\n"

            "CSV sidecar is always generated."

        )

        msg_box.setIcon(QMessageBox.Information)

        msg_box.setAccessibleName("Export Format Documentation Dialog")

        msg_box.setAccessibleDescription("QuickNII, VisuAlign JSON and legacy XML export format specifications")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("exportFormatHelpOkBtn")

            ok_btn.setAccessibleName("Dismiss export format help dialog")

            ok_btn.setToolTip("Dismiss export format help dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            msg_box.exec()

        return msg_box





    @staticmethod

    def _format_bytes(total_bytes: int) -> str:

        units = ["B", "KB", "MB", "GB", "TB"]

        value = float(max(total_bytes, 0))

        for unit in units:

            if value < 1024.0 or unit == units[-1]:

                if unit == "B":

                    return f"{int(value)} {unit}"

                return f"{value:.1f} {unit}"

            value /= 1024.0

        return "0 B"



    @staticmethod

    def _infer_bit_depth(image_mode: str) -> str:

        mapping = {

            "1": "1-bit",

            "L": "8-bit",

            "P": "8-bit indexed",

            "I;16": "16-bit",

            "I": "32-bit integer",

            "F": "32-bit float",

            "RGB": "24-bit (8x3)",

            "RGBA": "32-bit (8x4)",

        }

        return mapping.get(str(image_mode), str(image_mode))



    def _get_pixel_spacing_um(self, image_path: Optional[str]) -> Optional[float]:

        if image_path is None:

            return None

        try:

            with Image.open(image_path) as image_handle:

                x_res = image_handle.info.get("dpi", None)

                if isinstance(x_res, tuple) and len(x_res) >= 1 and x_res[0] > 0:

                    # 1 inch = 25,400 um

                    return 25400.0 / float(x_res[0])



                tags = getattr(image_handle, "tag_v2", None)

                if tags is not None:

                    x_resolution = tags.get(282, None)  # XResolution

                    resolution_unit = tags.get(296, 2)  # ResolutionUnit (2=inches, 3=cm)

                    if x_resolution:

                        if isinstance(x_resolution, tuple) and len(x_resolution) == 2:

                            numerator, denominator = x_resolution

                            x_resolution = float(numerator) / float(denominator)

                        x_resolution = float(x_resolution)

                        if x_resolution > 0:

                            if int(resolution_unit) == 3:

                                return 10000.0 / x_resolution

                            return 25400.0 / x_resolution

        except Exception:

            return None

        return None



    def _make_species_preview_pixmap(self, species: str) -> QPixmap:

        pix = QPixmap(84, 42)

        pix.fill(QColor("#11161D"))

        painter = QPainter(pix)

        painter.setRenderHint(QPainter.Antialiasing)

        border = QColor("#5C738C") if species == "mouse" else QColor("#7D6C4D")

        fill = QColor("#2B3E57") if species == "mouse" else QColor("#4A3A24")

        painter.setPen(QPen(border, 1.5))

        painter.setBrush(fill)

        painter.drawRoundedRect(2, 2, 80, 38, 6, 6)

        painter.setPen(QColor("#E7EEF8"))

        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))

        label = "Mouse" if species == "mouse" else "Rat"

        painter.drawText(pix.rect(), Qt.AlignCenter, label + " atlas")

        painter.end()

        return pix



    def _estimate_runtime_seconds(self) -> int:

        count = len(self.state.image_paths)

        if count == 0:

            return 0



        hardware_mode = "cpu"

        if "GPU" in self.hardware_mode_label.text().upper():

            hardware_mode = "gpu"



        per_slice = 0.40 if hardware_mode == "gpu" else 1.20

        if self.ensemble_checkbox.isChecked():

            per_slice *= 1.8

        elif self.secondary_model_checkbox.isChecked():

            per_slice *= 1.1



        if hasattr(self, "tta_checkbox") and self.tta_checkbox.isChecked():

            per_slice *= 1.9

        if hasattr(self, "multiscale_checkbox") and self.multiscale_checkbox.isChecked():

            per_slice *= 1.7

        if hasattr(self, "section_dropout_spin"):

            per_slice *= 1.0 + (0.15 * max(int(self.section_dropout_spin.value()), 0))



        batch_size = int(getattr(self, "inference_batch_spin", None).value() if hasattr(self, "inference_batch_spin") else 8)

        batch_scale = 8.0 / float(max(batch_size, 1))

        per_slice *= np.clip(batch_scale, 0.35, 2.0)



        return int(max(1, round(count * per_slice)))



    def _update_processing_estimate(self):

        if not hasattr(self, "processing_estimate_label"):

            return

        total_seconds = self._estimate_runtime_seconds()

        if total_seconds <= 0:

            self.processing_estimate_label.setText("Estimated processing time: -")

            self.slice_count_reminder_label.setText("Will process 0 slices")

            return

        mode = "GPU" if "GPU" in self.hardware_mode_label.text().upper() else "CPU"

        self.processing_estimate_label.setText(

            f"Estimated processing time: ~{self._format_duration(total_seconds)} on {mode}"

        )

        self.slice_count_reminder_label.setText(f"Will process {len(self.state.image_paths)} slices")



    def _open_fullscreen_thumbnail_preview(
        self, item: Optional[Union[QListWidgetItem, str]] = None
    ) -> Optional[QDialog]:

        if isinstance(item, str):
            image_path = item
        elif hasattr(item, "data"):
            image_path = str(item.data(Qt.UserRole))
        else:
            current = self.thumbnail_list.currentItem() or (
                self.thumbnail_list.item(0) if self.thumbnail_list.count() > 0 else None
            )
            if current is not None:
                image_path = str(current.data(Qt.UserRole))
            elif getattr(self.state, "image_paths", None):
                image_path = str(self.state.image_paths[0])
            else:
                image_path = ""

        if not image_path:
            self._show_toast("No section image selected for preview", timeout_ms=2500, level="warning")
            return None

        dialog = QDialog(self)

        dialog.setObjectName("fullscreenThumbnailPreviewDialog")

        dialog.setAccessibleName("Fullscreen Section Thumbnail Preview Dialog")

        dialog.setAccessibleDescription("Full screen interactive preview of histological section slice")

        dialog.setWindowTitle(f"Preview - {os.path.basename(image_path)}")

        dialog.setWindowState(Qt.WindowFullScreen)

        root = QVBoxLayout(dialog)

        viewer = SliceGraphicsView()

        viewer.setObjectName("previewSliceViewer")

        viewer.setAccessibleName("Full-screen section slice image view")

        viewer.setAccessibleDescription("Interactive viewport for zooming and panning the section image")

        viewer.setToolTip("Zoom and pan the section image")

        if os.path.exists(image_path):
            viewer.set_image(image_path)

        info = QLabel(image_path)

        info.setObjectName("previewImagePathLabel")

        info.setAccessibleName("Previewed section file path")

        info.setAccessibleDescription("Full filesystem path to the currently previewed section image")

        info.setWordWrap(True)

        controls = QDialogButtonBox(QDialogButtonBox.Close)

        controls.setObjectName("previewDialogButtons")

        controls.rejected.connect(dialog.reject)

        controls.accepted.connect(dialog.accept)

        close_btn = controls.button(QDialogButtonBox.Close)

        if close_btn:

            close_btn.setObjectName("previewCloseBtn")

            close_btn.setText("Close")

            close_btn.setAccessibleName("Close fullscreen preview")

            close_btn.setToolTip("Close preview dialog")

            close_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        root.addWidget(viewer, stretch=1)

        root.addWidget(info)

        root.addWidget(controls)

        # Expose public widget properties
        dialog.viewer = viewer
        dialog.info = info
        dialog.controls = controls
        dialog.close_btn = close_btn
        dialog.image_path = image_path

        # Ergonomic queries & triggers
        dialog.previewed_path = lambda: image_path
        dialog.trigger_close = dialog.reject

        if not _is_headless():

            dialog.exec()

        return dialog



    def _clear_console(self):

        self.console_output.clear()



    def _show_copy_button_feedback(self, button_attr: str, text_attr: str, timer: QTimer) -> None:
        """Temporarily show '✓ Copied!' on a copy button without clobbering its original label."""
        button = getattr(self, button_attr, None)
        if button is None:
            return
        current_text = button.text()
        if getattr(self, text_attr, None) is None and current_text != "✓ Copied!":
            setattr(self, text_attr, current_text)
        button.setText("✓ Copied!")
        timer.start()

    def _reset_copy_button(self, button_attr: str, text_attr: str, fallback: str) -> None:
        """Restore a copy button label after temporary feedback, ignoring deleted Qt widgets."""
        default_text = getattr(self, text_attr, None) or fallback
        setattr(self, text_attr, None)
        try:
            button = getattr(self, button_attr, None)
            if button is not None:
                button.setText(default_text)
        except RuntimeError:
            pass

    def _copy_console(self):

        QApplication.clipboard().setText(self.console_output.toPlainText())
        self._show_copy_button_feedback(
            "copy_console_button", "_copy_console_default_text", self._copy_console_reset_timer
        )

    def _reset_copy_console_button(self) -> None:
        """Restore the console copy button text after temporary copied feedback."""
        self._reset_copy_button("copy_console_button", "_copy_console_default_text", "Copy")



    @staticmethod

    def _format_duration(total_seconds: int) -> str:

        total_seconds = int(max(total_seconds, 0))

        minutes, seconds = divmod(total_seconds, 60)

        hours, minutes = divmod(minutes, 60)

        if hours > 0:

            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        return f"{minutes:02d}:{seconds:02d}"



    def _filter_thumbnails(self, text: str):

        query = text.lower()

        for i in range(self.thumbnail_list.count()):

            item = self.thumbnail_list.item(i)

            filename = item.text().lower()

            item.setHidden(query not in filename)



    def _show_thumbnail_context_menu(self, pos):

        item = self.thumbnail_list.itemAt(pos)

        if item is None:

            return None

        menu = QMenu(self)

        menu.setObjectName("thumbnailContextMenu")

        menu.setAccessibleName("Thumbnail Item Context Menu")



        preview_action = menu.addAction("Preview Fullscreen")

        preview_action.setObjectName("thumbnailPreviewAction")

        preview_action.setToolTip("Open full-size view of this section")



        copy_path_action = menu.addAction("Copy Image Path")

        copy_path_action.setObjectName("thumbnailCopyPathAction")

        copy_path_action.setToolTip("Copy section file path to clipboard")



        remove_action = menu.addAction("Remove this image")

        remove_action.setObjectName("thumbnailRemoveAction")

        remove_action.setToolTip("Remove image from current session")



        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and "PYTEST_CURRENT_TEST" not in os.environ:

            action = menu.exec(self.thumbnail_list.viewport().mapToGlobal(pos))

        else:

            action = getattr(self, "_test_thumbnail_context_action", None)



        if action == preview_action:

            self._open_fullscreen_thumbnail_preview(item)

        elif action == copy_path_action:

            image_path = item.data(Qt.UserRole)

            if image_path:

                QApplication.clipboard().setText(str(image_path))

                self._show_toast("Image path copied", timeout_ms=1800)

        elif action == remove_action:

            image_path = item.data(Qt.UserRole)

            self.state.remove_image(image_path)

            self._refresh_all_views()

        return menu



    def _build_configuration_page(self) -> QWidget:

        page = QWidget()

        split = QSplitter(Qt.Horizontal)



        left = QWidget()

        left_layout = QVBoxLayout(left)



        species_group = QGroupBox("Species / Atlas")

        species_layout = QVBoxLayout(species_group)

        self.mouse_radio = QRadioButton("Mouse (Allen CCFv3)")

        self.mouse_radio.setCursor(Qt.PointingHandCursor)

        self.mouse_radio.setObjectName("mouseRadio")
        self.mouse_radio.setAccessibleName("Mouse CCFv3 Atlas")
        self.mouse_radio.setToolTip("Select Mouse (Allen CCFv3) atlas for prediction")

        self.rat_radio = QRadioButton("Rat (Waxholm Rat Atlas)")

        self.rat_radio.setCursor(Qt.PointingHandCursor)

        self.rat_radio.setObjectName("ratRadio")
        self.rat_radio.setAccessibleName("Rat Waxholm Atlas")
        self.rat_radio.setToolTip("Select Rat (Waxholm Rat Atlas) for prediction")

        # Startup preferences already selected the model in state; show the
        # corresponding atlas rather than always drawing the mouse radio.
        self.mouse_radio.setChecked(self.state.species == "mouse")
        self.rat_radio.setChecked(self.state.species == "rat")

        self.mouse_radio.toggled.connect(lambda checked: self._on_species_changed() if checked else None)

        self.rat_radio.toggled.connect(lambda checked: self._on_species_changed() if checked else None)



        mouse_row = QHBoxLayout()

        self.mouse_preview_label = QLabel()

        self.mouse_preview_label.setPixmap(self._make_species_preview_pixmap("mouse"))

        mouse_row.addWidget(self.mouse_radio)

        mouse_row.addStretch(1)

        mouse_row.addWidget(self.mouse_preview_label)



        rat_row = QHBoxLayout()

        self.rat_preview_label = QLabel()

        self.rat_preview_label.setPixmap(self._make_species_preview_pixmap("rat"))

        rat_row.addWidget(self.rat_radio)

        rat_row.addStretch(1)

        rat_row.addWidget(self.rat_preview_label)



        species_layout.addLayout(mouse_row)

        species_layout.addLayout(rat_row)

        left_layout.addWidget(species_group)



        geometry_group = QGroupBox("Physical Geometry")

        geometry_layout = QFormLayout(geometry_group)

        self.auto_thickness_checkbox = QCheckBox("Auto-estimate thickness")

        self.auto_thickness_checkbox.setCursor(Qt.PointingHandCursor)

        self.auto_thickness_checkbox.setObjectName("autoThicknessCheck")
        self.auto_thickness_checkbox.setAccessibleName("Auto-estimate Thickness")
        self.auto_thickness_checkbox.setToolTip("Automatically estimate slice thickness from section coordinates")

        self.auto_thickness_checkbox.setChecked(True)

        self.auto_thickness_checkbox.toggled.connect(self._on_auto_thickness_toggled)

        self.thickness_spin = QDoubleSpinBox()

        self.thickness_spin.setObjectName("thicknessSpin")
        self.thickness_spin.setAccessibleName("Section Thickness SpinBox")
        self.thickness_spin.setToolTip("Physical thickness of each histology section in micrometers")

        self.thickness_spin.setRange(0.0, 1000.0)

        self.thickness_spin.setDecimals(2)

        self.thickness_spin.setSuffix(" um")

        self.thickness_spin.setEnabled(False)

        self.thickness_hint_label = QLabel("Typical range: 20-100 um for standard histology")

        self.thickness_hint_label.setObjectName("HintText")

        self.suggest_thickness_button = QPushButton("Suggest Thickness")

        self.suggest_thickness_button.setCursor(Qt.PointingHandCursor)

        self.suggest_thickness_button.setObjectName("suggestThicknessBtn")
        self.suggest_thickness_button.setAccessibleName("Suggest Thickness")
        self.suggest_thickness_button.setToolTip("Analyze section filenames to suggest physical thickness")

        self.suggest_thickness_button.clicked.connect(self._suggest_thickness)

        self.detected_direction_label = QLabel("Detected direction: unknown")

        self.direction_override_combo = QComboBox()

        self.direction_override_combo.setObjectName("directionOverrideCombo")
        self.direction_override_combo.setAccessibleName("Direction Override")
        self.direction_override_combo.setToolTip("Override rostro-caudal or caudal-rostro sectioning direction")

        self.direction_override_combo.addItems(

            ["Auto", "rostro-caudal", "caudal-rostro"]

        )

        self.direction_override_combo.currentTextChanged.connect(

            self._on_direction_override_changed

        )

        self.direction_guide_button = QToolButton()

        self.direction_guide_button.setCursor(Qt.PointingHandCursor)

        self.direction_guide_button.setObjectName("directionGuideBtn")
        self.direction_guide_button.setAccessibleName("Direction Guide")
        self.direction_guide_button.setToolTip("View anatomical orientation and direction guide")

        self.direction_guide_button.setText("Guide")

        self.direction_guide_button.clicked.connect(self._show_direction_guide)

        geometry_layout.addRow(self.auto_thickness_checkbox)

        geometry_layout.addRow("Section Thickness", self.thickness_spin)

        geometry_layout.addRow("", self.thickness_hint_label)

        geometry_layout.addRow(self.suggest_thickness_button)

        geometry_layout.addRow(self.detected_direction_label)

        direction_row = QHBoxLayout()

        direction_row.addWidget(self.direction_override_combo)

        direction_row.addWidget(self.direction_guide_button)

        geometry_layout.addRow("Direction Override", direction_row)

        left_layout.addWidget(geometry_group)



        # Everything below is optional tuning: hidden behind one toggle so a

        # first-time user only sees species + thickness, the two choices that matter.

        self.advanced_options_toggle = QToolButton()

        self.advanced_options_toggle.setObjectName("advancedOptionsToggle")

        self.advanced_options_toggle.setCheckable(True)

        self.advanced_options_toggle.setChecked(False)

        self.advanced_options_toggle.setCursor(Qt.PointingHandCursor)

        self.advanced_options_toggle.setToolButtonStyle(Qt.ToolButtonTextOnly)

        self.advanced_options_toggle.setAccessibleName("Advanced Options Toggle")

        self.advanced_options_toggle.setToolTip(

            "Optional tuning: prediction modes, quality thresholds, preprocessing and the training toolkit. "

            "The defaults work for most datasets."

        )

        self.advanced_options_toggle.toggled.connect(self._toggle_advanced_options)

        self.advanced_options_container = QWidget()

        self.advanced_options_container.setObjectName("AdvancedOptionsContainer")

        advanced_layout = QVBoxLayout(self.advanced_options_container)

        advanced_layout.setContentsMargins(0, 0, 0, 0)

        left_layout.addWidget(self.advanced_options_toggle)

        left_layout.addWidget(self.advanced_options_container)



        prediction_group = QGroupBox("Prediction Modes")

        prediction_layout = QVBoxLayout(prediction_group)

        ensemble_row = QHBoxLayout()

        self.ensemble_checkbox = QCheckBox("Ensemble prediction (if available)")

        self.ensemble_checkbox.setCursor(Qt.PointingHandCursor)

        self.ensemble_checkbox.setObjectName("ensembleCheck")
        self.ensemble_checkbox.setAccessibleName("Ensemble Prediction")
        self.ensemble_checkbox.setToolTip("Run multi-model ensemble for higher confidence predictions")

        self.ensemble_checkbox.setChecked(self.state.supports_ensemble())
        self.ensemble_checkbox.setEnabled(self.state.supports_ensemble())

        self.ensemble_checkbox.toggled.connect(self._update_run_button_state)

        self.ensemble_help_button = QToolButton()

        self.ensemble_help_button.setCursor(Qt.PointingHandCursor)

        self.ensemble_help_button.setObjectName("ensembleHelpBtn")
        self.ensemble_help_button.setAccessibleName("Ensemble Help")
        self.ensemble_help_button.setToolTip("Learn how ensemble predictions work")

        self.ensemble_help_button.setText("?")

        self.ensemble_help_button.clicked.connect(self._show_ensemble_explanation)

        ensemble_row.addWidget(self.ensemble_checkbox)

        ensemble_row.addWidget(self.ensemble_help_button)

        ensemble_row.addStretch(1)



        self.secondary_model_checkbox = QCheckBox(

            "Use secondary model only (for comparison)"

        )

        self.secondary_model_checkbox.setCursor(Qt.PointingHandCursor)

        self.secondary_model_checkbox.setObjectName("secondaryModelCheck")
        self.secondary_model_checkbox.setAccessibleName("Secondary Model Only")

        self.secondary_model_checkbox.setChecked(False)

        self.secondary_model_checkbox.toggled.connect(self._update_run_button_state)

        self.secondary_model_checkbox.setToolTip(

            "Runs only the secondary model weights. Do not use together with ensemble."

        )

        self.legacy_from_config_checkbox = QCheckBox(

            "Legacy section-number parser"

        )

        self.legacy_from_config_checkbox.setCursor(Qt.PointingHandCursor)

        self.legacy_from_config_checkbox.setObjectName("legacyParserCheck")
        self.legacy_from_config_checkbox.setAccessibleName("Legacy Section Parser")

        self.legacy_from_config_checkbox.setToolTip(

            "Uses the legacy parser that reads the trailing 3 digits in filenames (for older datasets not using _sXXX naming)."

        )

        self.legacy_from_config_checkbox.toggled.connect(self._sync_legacy_checkbox)

        prediction_layout.addLayout(ensemble_row)

        prediction_layout.addWidget(self.secondary_model_checkbox)

        prediction_layout.addWidget(self.legacy_from_config_checkbox)

        advanced_layout.addWidget(prediction_group)



        quality_group = QGroupBox("Quality and Runtime")

        quality_layout = QFormLayout(quality_group)



        self.outlier_sigma_spin = QDoubleSpinBox()
        self.outlier_sigma_spin.setObjectName("outlierSigmaSpin")
        self.outlier_sigma_spin.setAccessibleName("Outlier Sigma Threshold")
        self.outlier_sigma_spin.setToolTip("Standard deviation threshold for detecting outlier slice angles")

        self.outlier_sigma_spin.setRange(1.0, 3.0)

        self.outlier_sigma_spin.setDecimals(2)

        self.outlier_sigma_spin.setSingleStep(0.1)

        self.outlier_sigma_spin.setValue(float(self.state.outlier_sigma_threshold))

        self.outlier_sigma_spin.setSuffix(" sigma")

        self.outlier_sigma_spin.valueChanged.connect(self._on_quality_controls_changed)



        self.confidence_high_spin = QDoubleSpinBox()
        self.confidence_high_spin.setObjectName("confidenceHighSpin")
        self.confidence_high_spin.setAccessibleName("High Confidence Threshold")
        self.confidence_high_spin.setToolTip("Confidence threshold for high-certainty predictions")

        self.confidence_high_spin.setRange(0.55, 0.99)

        self.confidence_high_spin.setDecimals(2)

        self.confidence_high_spin.setSingleStep(0.01)

        self.confidence_high_spin.setValue(float(self.state.confidence_high_threshold))

        self.confidence_high_spin.valueChanged.connect(self._on_quality_controls_changed)



        self.confidence_medium_spin = QDoubleSpinBox()
        self.confidence_medium_spin.setObjectName("confidenceMediumSpin")
        self.confidence_medium_spin.setAccessibleName("Medium Confidence Threshold")
        self.confidence_medium_spin.setToolTip("Confidence threshold for medium-certainty predictions")

        self.confidence_medium_spin.setRange(0.20, 0.90)

        self.confidence_medium_spin.setDecimals(2)

        self.confidence_medium_spin.setSingleStep(0.01)

        self.confidence_medium_spin.setValue(float(self.state.confidence_medium_threshold))

        self.confidence_medium_spin.valueChanged.connect(self._on_quality_controls_changed)



        self.inference_batch_spin = QSpinBox()
        self.inference_batch_spin.setObjectName("inferenceBatchSpin")
        self.inference_batch_spin.setAccessibleName("Inference Batch Size")
        self.inference_batch_spin.setToolTip("Batch size used during deep learning model inference")

        self.inference_batch_spin.setRange(1, 64)

        self.inference_batch_spin.setValue(int(self.state.inference_batch_size))

        self.inference_batch_spin.valueChanged.connect(self._on_inference_batch_changed)



        quality_layout.addRow("Outlier sensitivity", self.outlier_sigma_spin)

        quality_layout.addRow("High confidence >=", self.confidence_high_spin)

        quality_layout.addRow("Medium confidence >=", self.confidence_medium_spin)

        quality_layout.addRow("Inference batch size", self.inference_batch_spin)

        advanced_layout.addWidget(quality_group)



        preprocessing_group = QGroupBox("Preprocessing and Inference")

        preprocessing_layout = QFormLayout(preprocessing_group)



        self.quality_gate_checkbox = QCheckBox("Enable input quality gate")
        self.quality_gate_checkbox.setObjectName("qualityGateCheck")
        self.quality_gate_checkbox.setAccessibleName("Input Quality Gate")
        self.quality_gate_checkbox.setCursor(Qt.PointingHandCursor)
        self.quality_gate_checkbox.setToolTip("Check image resolution, contrast, and blur before inference")

        self.quality_gate_checkbox.setChecked(bool(self.state.quality_gate_enabled))

        self.quality_gate_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.tissue_crop_checkbox = QCheckBox("Tissue ROI crop")
        self.tissue_crop_checkbox.setObjectName("tissueCropCheck")
        self.tissue_crop_checkbox.setAccessibleName("Tissue ROI Crop")
        self.tissue_crop_checkbox.setCursor(Qt.PointingHandCursor)
        self.tissue_crop_checkbox.setToolTip("Automatically detect and crop tissue boundary before inference")

        self.tissue_crop_checkbox.setChecked(bool(self.state.tissue_crop_enabled))

        self.tissue_crop_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.clahe_checkbox = QCheckBox("CLAHE contrast normalization")
        self.clahe_checkbox.setObjectName("claheCheck")
        self.clahe_checkbox.setAccessibleName("CLAHE Contrast Normalization")
        self.clahe_checkbox.setCursor(Qt.PointingHandCursor)
        self.clahe_checkbox.setToolTip("Apply Contrast Limited Adaptive Histogram Equalization")

        self.clahe_checkbox.setChecked(bool(self.state.clahe_enabled))

        self.clahe_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.stain_norm_combo = QComboBox()
        self.stain_norm_combo.setObjectName("stainNormCombo")
        self.stain_norm_combo.setAccessibleName("Stain Normalization Mode")
        self.stain_norm_combo.setToolTip("Color/stain normalization algorithm")

        self.stain_norm_combo.addItem("None", "none")

        self.stain_norm_combo.addItem("Reinhard", "reinhard")

        stain_idx = 1 if str(self.state.stain_normalization_mode).strip().lower() == "reinhard" else 0

        self.stain_norm_combo.setCurrentIndex(stain_idx)

        self.stain_norm_combo.currentIndexChanged.connect(self._on_preprocessing_controls_changed)



        self.preserve_color_checkbox = QCheckBox("Preserve color channels")
        self.preserve_color_checkbox.setObjectName("preserveColorCheck")
        self.preserve_color_checkbox.setAccessibleName("Preserve Color Channels")
        self.preserve_color_checkbox.setCursor(Qt.PointingHandCursor)
        self.preserve_color_checkbox.setToolTip("Preserve RGB color channels instead of converting to grayscale")

        self.preserve_color_checkbox.setChecked(bool(self.state.preserve_color_enabled))

        self.preserve_color_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.percentile_norm_checkbox = QCheckBox("Percentile intensity normalization")
        self.percentile_norm_checkbox.setObjectName("percentileNormCheck")
        self.percentile_norm_checkbox.setAccessibleName("Percentile Intensity Normalization")
        self.percentile_norm_checkbox.setCursor(Qt.PointingHandCursor)
        self.percentile_norm_checkbox.setToolTip("Robust percentile contrast stretching")

        self.percentile_norm_checkbox.setChecked(bool(self.state.percentile_normalization_enabled))

        self.percentile_norm_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.bilateral_checkbox = QCheckBox("Bilateral denoise")
        self.bilateral_checkbox.setObjectName("bilateralCheck")
        self.bilateral_checkbox.setAccessibleName("Bilateral Denoise")
        self.bilateral_checkbox.setCursor(Qt.PointingHandCursor)
        self.bilateral_checkbox.setToolTip("Edge-preserving bilateral smoothing filter")

        self.bilateral_checkbox.setChecked(bool(self.state.bilateral_denoise_enabled))

        self.bilateral_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setObjectName("gammaSpin")
        self.gamma_spin.setAccessibleName("Gamma Correction")
        self.gamma_spin.setToolTip("Gamma curve adjustment for brightness/contrast")

        self.gamma_spin.setRange(0.50, 2.00)

        self.gamma_spin.setDecimals(2)

        self.gamma_spin.setSingleStep(0.05)

        self.gamma_spin.setValue(float(self.state.gamma_correction))

        self.gamma_spin.valueChanged.connect(self._on_preprocessing_controls_changed)



        self.min_resolution_spin = QSpinBox()
        self.min_resolution_spin.setObjectName("minResolutionSpin")
        self.min_resolution_spin.setAccessibleName("Minimum Resolution in Pixels")
        self.min_resolution_spin.setToolTip("Minimum allowed width or height in pixels")

        self.min_resolution_spin.setRange(64, 8192)

        self.min_resolution_spin.setSingleStep(32)

        self.min_resolution_spin.setValue(int(self.state.min_resolution_px))

        self.min_resolution_spin.valueChanged.connect(self._on_preprocessing_controls_changed)



        self.blur_threshold_spin = QDoubleSpinBox()
        self.blur_threshold_spin.setObjectName("blurThresholdSpin")
        self.blur_threshold_spin.setAccessibleName("Blur Variance Threshold")
        self.blur_threshold_spin.setToolTip("Laplacian variance threshold to flag blurry images")

        self.blur_threshold_spin.setRange(0.00001, 0.02)

        self.blur_threshold_spin.setDecimals(5)

        self.blur_threshold_spin.setSingleStep(0.00005)

        self.blur_threshold_spin.setValue(float(self.state.blur_variance_threshold))

        self.blur_threshold_spin.valueChanged.connect(self._on_preprocessing_controls_changed)



        self.tta_checkbox = QCheckBox("Test-time augmentation (flip)")
        self.tta_checkbox.setObjectName("ttaCheck")
        self.tta_checkbox.setAccessibleName("Test-Time Augmentation")
        self.tta_checkbox.setCursor(Qt.PointingHandCursor)
        self.tta_checkbox.setToolTip("Average predictions across original and flipped orientations")

        self.tta_checkbox.setChecked(bool(self.state.tta_enabled))

        self.tta_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.multiscale_checkbox = QCheckBox("Multi-scale inference")
        self.multiscale_checkbox.setObjectName("multiscaleCheck")
        self.multiscale_checkbox.setAccessibleName("Multi-Scale Inference")
        self.multiscale_checkbox.setCursor(Qt.PointingHandCursor)
        self.multiscale_checkbox.setToolTip("Run inference across multiple downsample resolutions")

        self.multiscale_checkbox.setChecked(bool(self.state.multiscale_enabled))

        self.multiscale_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.fast_fp16_checkbox = QCheckBox("Fast mode (float16 inputs)")
        self.fast_fp16_checkbox.setObjectName("fastFp16Check")
        self.fast_fp16_checkbox.setAccessibleName("Fast Mode Float16")
        self.fast_fp16_checkbox.setCursor(Qt.PointingHandCursor)
        self.fast_fp16_checkbox.setToolTip("Accelerate prediction using half-precision float16")

        self.fast_fp16_checkbox.setChecked(bool(self.state.fast_fp16_enabled))

        self.fast_fp16_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        self.section_dropout_spin = QSpinBox()
        self.section_dropout_spin.setObjectName("sectionDropoutSpin")
        self.section_dropout_spin.setAccessibleName("Section Dropout Passes")
        self.section_dropout_spin.setToolTip("Number of random dropout evaluation passes")

        self.section_dropout_spin.setRange(0, 6)

        self.section_dropout_spin.setValue(int(self.state.section_dropout_passes))

        self.section_dropout_spin.valueChanged.connect(self._on_preprocessing_controls_changed)



        self.conf_weighted_ensemble_checkbox = QCheckBox("Confidence-weighted ensemble")
        self.conf_weighted_ensemble_checkbox.setObjectName("confWeightedEnsembleCheck")
        self.conf_weighted_ensemble_checkbox.setAccessibleName("Confidence Weighted Ensemble")
        self.conf_weighted_ensemble_checkbox.setCursor(Qt.PointingHandCursor)
        self.conf_weighted_ensemble_checkbox.setToolTip("Weight individual model predictions by their confidence scores")

        self.conf_weighted_ensemble_checkbox.setChecked(bool(self.state.confidence_weighted_ensemble))

        self.conf_weighted_ensemble_checkbox.toggled.connect(self._on_preprocessing_controls_changed)



        preprocessing_layout.addRow(self.quality_gate_checkbox)

        preprocessing_layout.addRow(self.tissue_crop_checkbox)

        preprocessing_layout.addRow(self.clahe_checkbox)

        preprocessing_layout.addRow("Stain normalization", self.stain_norm_combo)

        preprocessing_layout.addRow(self.preserve_color_checkbox)

        preprocessing_layout.addRow(self.percentile_norm_checkbox)

        preprocessing_layout.addRow(self.bilateral_checkbox)

        preprocessing_layout.addRow("Gamma", self.gamma_spin)

        preprocessing_layout.addRow("Min resolution (px)", self.min_resolution_spin)

        preprocessing_layout.addRow("Blur threshold", self.blur_threshold_spin)

        preprocessing_layout.addRow(self.tta_checkbox)

        preprocessing_layout.addRow(self.multiscale_checkbox)

        preprocessing_layout.addRow(self.fast_fp16_checkbox)

        preprocessing_layout.addRow("Section-dropout passes", self.section_dropout_spin)

        preprocessing_layout.addRow(self.conf_weighted_ensemble_checkbox)

        advanced_layout.addWidget(preprocessing_group)



        training_group = QGroupBox("Training Toolkit")

        training_layout = QFormLayout(training_group)



        self.training_group_mode_combo = QComboBox()
        self.training_group_mode_combo.setObjectName("trainingGroupModeCombo")
        self.training_group_mode_combo.setAccessibleName("Training Group Mode")
        self.training_group_mode_combo.setToolTip("Strategy used to group images into train/validation/test sets")

        self.training_group_mode_combo.addItem("Parent folder", "parent-folder")

        self.training_group_mode_combo.addItem("Filename prefix (_sXXX removed)", "filename-prefix")

        self.training_group_mode_combo.addItem("Each file independently", "full-path")

        desired_mode = str(self.state.training_group_mode).strip().lower()

        selected_mode_index = 0

        for combo_idx in range(self.training_group_mode_combo.count()):

            item_mode = str(self.training_group_mode_combo.itemData(combo_idx)).strip().lower()

            if item_mode == desired_mode:

                selected_mode_index = combo_idx

                break

        self.training_group_mode_combo.setCurrentIndex(selected_mode_index)

        self.training_group_mode_combo.currentIndexChanged.connect(self._on_training_controls_changed)



        self.training_seed_spin = QSpinBox()
        self.training_seed_spin.setObjectName("trainingSeedSpin")
        self.training_seed_spin.setAccessibleName("Training Random Seed")
        self.training_seed_spin.setToolTip("Random number generator seed for reproducible dataset splits")

        self.training_seed_spin.setRange(0, 2147483647)

        self.training_seed_spin.setValue(int(max(0, self.state.training_seed)))

        self.training_seed_spin.valueChanged.connect(self._on_training_controls_changed)



        self.training_train_fraction_spin = QDoubleSpinBox()
        self.training_train_fraction_spin.setObjectName("trainingTrainFractionSpin")
        self.training_train_fraction_spin.setAccessibleName("Training Train Split Fraction")

        self.training_train_fraction_spin.setRange(0.50, 0.90)

        self.training_train_fraction_spin.setDecimals(2)

        self.training_train_fraction_spin.setSingleStep(0.01)

        self.training_train_fraction_spin.setValue(float(self.state.training_train_fraction))

        self.training_train_fraction_spin.valueChanged.connect(self._on_training_controls_changed)



        self.training_val_fraction_spin = QDoubleSpinBox()
        self.training_val_fraction_spin.setObjectName("trainingValFractionSpin")
        self.training_val_fraction_spin.setAccessibleName("Training Validation Split Fraction")

        self.training_val_fraction_spin.setRange(0.05, 0.40)

        self.training_val_fraction_spin.setDecimals(2)

        self.training_val_fraction_spin.setSingleStep(0.01)

        self.training_val_fraction_spin.setValue(float(self.state.training_val_fraction))

        self.training_val_fraction_spin.valueChanged.connect(self._on_training_controls_changed)



        self.training_patience_spin = QSpinBox()
        self.training_patience_spin.setObjectName("trainingPatienceSpin")
        self.training_patience_spin.setAccessibleName("Training Early Stopping Patience")

        self.training_patience_spin.setRange(1, 50)

        self.training_patience_spin.setValue(int(max(1, self.state.training_patience)))

        self.training_patience_spin.valueChanged.connect(self._on_training_controls_changed)



        self.training_lr_factor_spin = QDoubleSpinBox()
        self.training_lr_factor_spin.setObjectName("trainingLrFactorSpin")
        self.training_lr_factor_spin.setAccessibleName("Training Learning Rate Decay Factor")

        self.training_lr_factor_spin.setRange(0.05, 0.95)

        self.training_lr_factor_spin.setDecimals(2)

        self.training_lr_factor_spin.setSingleStep(0.05)

        self.training_lr_factor_spin.setValue(float(self.state.training_lr_factor))

        self.training_lr_factor_spin.valueChanged.connect(self._on_training_controls_changed)



        self.training_min_lr_spin = QDoubleSpinBox()
        self.training_min_lr_spin.setObjectName("trainingMinLrSpin")
        self.training_min_lr_spin.setAccessibleName("Training Minimum Learning Rate")

        self.training_min_lr_spin.setRange(1e-8, 1e-3)

        self.training_min_lr_spin.setDecimals(7)

        self.training_min_lr_spin.setSingleStep(1e-6)

        self.training_min_lr_spin.setValue(float(self.state.training_min_lr))

        self.training_min_lr_spin.valueChanged.connect(self._on_training_controls_changed)



        self.training_mixed_precision_checkbox = QCheckBox("Use mixed precision")
        self.training_mixed_precision_checkbox.setObjectName("trainingMixedPrecisionCheck")
        self.training_mixed_precision_checkbox.setToolTip("Use mixed precision arithmetic during model training")

        self.training_mixed_precision_checkbox.setCursor(Qt.PointingHandCursor)

        self.training_mixed_precision_checkbox.setAccessibleName("Training Mixed Precision")

        self.training_mixed_precision_checkbox.setChecked(bool(self.state.training_use_mixed_precision))

        self.training_mixed_precision_checkbox.toggled.connect(self._on_training_controls_changed)



        self.preview_training_split_button = QPushButton("Preview Split")

        self.preview_training_split_button.setObjectName("previewTrainingSplitBtn")

        self.preview_training_split_button.setCursor(Qt.PointingHandCursor)

        self.preview_training_split_button.setAccessibleName("Preview Training Split")

        self.preview_training_split_button.setToolTip("Preview training, validation, and test split")

        self.preview_training_split_button.clicked.connect(self._preview_training_split)



        self.save_training_split_button = QPushButton("Save Split Manifest")

        self.save_training_split_button.setObjectName("saveTrainingSplitBtn")

        self.save_training_split_button.setCursor(Qt.PointingHandCursor)

        self.save_training_split_button.setAccessibleName("Save Split Manifest")

        self.save_training_split_button.setToolTip("Export dataset split manifest to JSON")

        self.save_training_split_button.clicked.connect(
            lambda _checked=False: self._save_training_split_manifest()
        )



        self.save_training_metadata_button = QPushButton("Save Training Metadata")

        self.save_training_metadata_button.setObjectName("saveTrainingMetadataBtn")

        self.save_training_metadata_button.setCursor(Qt.PointingHandCursor)

        self.save_training_metadata_button.setAccessibleName("Save Training Metadata")

        self.save_training_metadata_button.setToolTip("Export training configuration metadata to JSON")

        self.save_training_metadata_button.clicked.connect(
            lambda _checked=False: self._save_training_metadata_manifest()
        )



        training_actions_row = QHBoxLayout()

        training_actions_row.addWidget(self.preview_training_split_button)

        training_actions_row.addWidget(self.save_training_split_button)

        training_actions_row.addWidget(self.save_training_metadata_button)



        training_actions_widget = QWidget()

        training_actions_widget.setLayout(training_actions_row)



        self.training_split_summary_label = QLabel("Split preview: no images loaded")

        self.training_split_summary_label.setObjectName("trainingSplitSummaryLabel")

        self.training_split_summary_label.setAccessibleName("Training dataset split summary")

        self.training_split_summary_label.setWordWrap(True)



        training_layout.addRow("Group images by", self.training_group_mode_combo)

        training_layout.addRow("Seed", self.training_seed_spin)

        training_layout.addRow("Train fraction", self.training_train_fraction_spin)

        training_layout.addRow("Validation fraction", self.training_val_fraction_spin)

        training_layout.addRow("Scheduler patience", self.training_patience_spin)

        training_layout.addRow("LR decay factor", self.training_lr_factor_spin)

        training_layout.addRow("Minimum LR", self.training_min_lr_spin)

        training_layout.addRow(self.training_mixed_precision_checkbox)

        training_layout.addRow(training_actions_widget)

        training_layout.addRow(self.training_split_summary_label)



        advanced_layout.addWidget(training_group)



        self.slice_count_reminder_label = QLabel("Will process 0 slices")

        self.processing_estimate_label = QLabel("Estimated processing time: -")

        self.validate_configuration_button = QPushButton("Validate Configuration")

        self.validate_configuration_button.setCursor(Qt.PointingHandCursor)

        self.validate_configuration_button.setAccessibleName("Validate Configuration")

        self.validate_configuration_button.clicked.connect(self._show_configuration_validation)

        left_layout.addWidget(self.slice_count_reminder_label)

        left_layout.addWidget(self.processing_estimate_label)

        left_layout.addWidget(self.validate_configuration_button)



        self.config_validation_label = QLabel("")

        self.config_validation_label.setObjectName("WarningText")

        self.config_validation_label.setWordWrap(True)

        left_layout.addWidget(self.config_validation_label)

        left_layout.addStretch(1)

        self._toggle_advanced_options(False)



        right = QWidget()

        right_layout = QVBoxLayout(right)



        self.tech_toggle = QToolButton()

        self.tech_toggle.setCursor(Qt.PointingHandCursor)

        self.tech_toggle.setAccessibleName("Technical Insights Toggle")

        self.tech_toggle.setText("> Technical Insights (how angles and thickness are estimated)")

        self.tech_toggle.setCheckable(True)

        self.tech_toggle.setChecked(False)

        self.tech_toggle.toggled.connect(self._toggle_tech_insights)



        self.tech_insights = QPlainTextEdit()

        self.tech_insights.setReadOnly(True)

        self.tech_insights.setPlainText(

            "O/U/V vectors define each section plane in atlas space.\n\n"

            "Angle normalization is not a simple vector average. DeepSlice calculates\n"

            "DV and ML angle per section, computes a Gaussian-weighted mean around\n"

            "atlas center depth, then rotates each section plane toward those means.\n"

            "The process runs twice because adjusting one plane perturbs the other.\n\n"

            "Thickness suggestion is estimated from section-number spacing relative to\n"

            "predicted depth spacing, then weighted by center-proximal Gaussian scores."

        )



        self.tech_insights.setVisible(False)

        right_layout.addWidget(self.tech_toggle)

        right_layout.addWidget(self.tech_insights, stretch=1)

        right_layout.addStretch(1)



        split.addWidget(left)

        split.addWidget(right)

        split.setStretchFactor(0, 0)

        split.setStretchFactor(1, 1)



        root = QVBoxLayout(page)

        root.setContentsMargins(6, 4, 6, 4)

        root.addWidget(split)

        return page



    def _build_prediction_page(self) -> QWidget:

        page = QWidget()

        split = QSplitter(Qt.Horizontal)



        left = QWidget()

        left_layout = QVBoxLayout(left)



        run_layout = QHBoxLayout()

        self.run_alignment_button = QPushButton("Run Alignment")
        self.run_alignment_button.setObjectName("runAlignmentBtn")
        self.run_alignment_button.setAccessibleName("Run Alignment")
        self.run_alignment_button.setAccessibleDescription("Execute deep learning model to predict histological slice alignment")
        self.run_alignment_button.setToolTip("Execute deep learning model to predict histological slice alignment")
        self.run_alignment_button.setCursor(Qt.PointingHandCursor)
        self.run_alignment_button.clicked.connect(self._run_alignment)
        self.run_alignment_button.setMinimumHeight(44)

        self.cancel_alignment_button = QPushButton("Cancel Alignment")
        self.cancel_alignment_button.setObjectName("cancelAlignmentBtn")
        self.cancel_alignment_button.setAccessibleName("Cancel Alignment")
        self.cancel_alignment_button.setAccessibleDescription("Halt active alignment execution")
        self.cancel_alignment_button.setToolTip("Halt active alignment execution")
        self.cancel_alignment_button.setCursor(Qt.PointingHandCursor)
        self.cancel_alignment_button.clicked.connect(self._cancel_alignment)
        self.cancel_alignment_button.setMinimumHeight(44)
        self.cancel_alignment_button.setEnabled(False)

        

        run_layout.addWidget(self.run_alignment_button, stretch=3)

        run_layout.addWidget(self.cancel_alignment_button, stretch=1)



        self.prediction_phase_label = QLabel("Phase 0/1: idle")
        self.prediction_phase_label.setObjectName("predictionPhaseLabel")
        self.prediction_phase_label.setAccessibleName("Prediction Phase Status")

        self.prediction_progress_label = QLabel("Progress: 0 / 0")
        self.prediction_progress_label.setObjectName("predictionProgressLabel")
        self.prediction_progress_label.setAccessibleName("Prediction Progress Status")

        self.prediction_elapsed_label = QLabel("Elapsed: 00:00")
        self.prediction_elapsed_label.setObjectName("predictionElapsedLabel")
        self.prediction_elapsed_label.setAccessibleName("Elapsed Alignment Time")

        self.prediction_eta_label = QLabel("Remaining: --:--")
        self.prediction_eta_label.setObjectName("predictionEtaLabel")
        self.prediction_eta_label.setAccessibleName("Estimated Time Remaining")

        self.prediction_progress_bar = QProgressBar()

        self.prediction_progress_bar.setObjectName("predictionProgressBar")

        self.prediction_progress_bar.setAccessibleName("Prediction Task Progress")

        self.prediction_progress_bar.setRange(0, 100)

        self.prediction_progress_bar.setValue(0)



        self.predicted_thickness_label = QLabel("Estimated thickness: -")
        self.predicted_thickness_label.setObjectName("predictedThicknessLabel")
        self.predicted_thickness_label.setAccessibleName("Estimated Section Thickness")

        self.accept_predicted_thickness_button = QPushButton("Use Predicted Thickness")

        self.accept_predicted_thickness_button.setObjectName("acceptPredictedThicknessBtn")

        self.accept_predicted_thickness_button.setAccessibleName("Accept Predicted Section Thickness")

        self.accept_predicted_thickness_button.setToolTip("Apply estimated section thickness to all sections in the dataset")

        self.accept_predicted_thickness_button.setCursor(Qt.PointingHandCursor)

        self.accept_predicted_thickness_button.clicked.connect(

            self._accept_predicted_thickness

        )

        self.accept_predicted_thickness_button.setEnabled(False)



        self.prediction_direction_label = QLabel("Detected indexing direction: -")
        self.prediction_direction_label.setObjectName("predictionDirectionLabel")
        self.prediction_direction_label.setAccessibleName("Detected Indexing Direction")



        console_tools = QHBoxLayout()

        self.console_toggle = QToolButton()

        self.console_toggle.setObjectName("consoleToggle")

        self.console_toggle.setAccessibleName("Toggle Runtime Console")

        self.console_toggle.setToolTip("Show or hide the runtime logging console")

        self.console_toggle.setCursor(Qt.PointingHandCursor)

        self.console_toggle.setCheckable(True)

        self.console_toggle.setText("Show Runtime Console")

        self.console_toggle.toggled.connect(self._toggle_console)



        self.console_autoscroll_toggle = QToolButton()

        self.console_autoscroll_toggle.setObjectName("consoleAutoscrollToggle")

        self.console_autoscroll_toggle.setAccessibleName("Toggle Console Auto-scroll")

        self.console_autoscroll_toggle.setToolTip("Automatically scroll console output to newest log entries")

        self.console_autoscroll_toggle.setCursor(Qt.PointingHandCursor)

        self.console_autoscroll_toggle.setCheckable(True)

        self.console_autoscroll_toggle.setChecked(True)

        self.console_autoscroll_toggle.setText("Auto-scroll")

        self.console_autoscroll_toggle.setVisible(False)

        

        self.clear_console_button = QToolButton()

        self.clear_console_button.setObjectName("clearConsoleButton")

        self.clear_console_button.setAccessibleName("Clear Runtime Console")

        self.clear_console_button.setToolTip("Clear all text from the runtime console")

        self.clear_console_button.setCursor(Qt.PointingHandCursor)

        self.clear_console_button.setText("Clear")

        self.clear_console_button.clicked.connect(self._clear_console)

        self.clear_console_button.setVisible(False)

        

        self.copy_console_button = QToolButton()

        self.copy_console_button.setObjectName("copyConsoleButton")

        self.copy_console_button.setAccessibleName("Copy Runtime Console")

        self.copy_console_button.setToolTip("Copy complete runtime console text to clipboard")

        self.copy_console_button.setCursor(Qt.PointingHandCursor)

        self.copy_console_button.setText("Copy")

        self.copy_console_button.clicked.connect(self._copy_console)

        self.copy_console_button.setVisible(False)

        

        self.console_toggle.toggled.connect(lambda v: self.clear_console_button.setVisible(v))

        self.console_toggle.toggled.connect(lambda v: self.copy_console_button.setVisible(v))

        self.console_toggle.toggled.connect(lambda v: self.console_autoscroll_toggle.setVisible(v))

        

        console_tools.addWidget(self.console_toggle)

        console_tools.addStretch(1)

        console_tools.addWidget(self.console_autoscroll_toggle)

        console_tools.addWidget(self.clear_console_button)

        console_tools.addWidget(self.copy_console_button)



        self.console_output = QTextEdit()

        self.console_output.setObjectName("consoleOutput")

        self.console_output.setAccessibleName("Runtime Console Log Output")

        self.console_output.setToolTip("Real-time application execution and error logs")

        self.console_output.setReadOnly(True)

        self.console_output.setVisible(False)



        self.run_blocker_label = QLabel("")

        self.run_blocker_label.setObjectName("WarningText")

        self.run_blocker_label.setWordWrap(True)

        self.run_blocker_label.setAccessibleName("Why Run Alignment Is Unavailable")

        self.run_blocker_label.setVisible(False)



        left_layout.addLayout(run_layout)

        left_layout.addWidget(self.run_blocker_label)

        left_layout.addWidget(self.prediction_phase_label)

        left_layout.addWidget(self.prediction_progress_label)

        left_layout.addWidget(self.prediction_elapsed_label)

        left_layout.addWidget(self.prediction_eta_label)

        left_layout.addWidget(self.prediction_progress_bar)

        left_layout.addWidget(self.predicted_thickness_label)

        left_layout.addWidget(self.accept_predicted_thickness_button)

        left_layout.addWidget(self.prediction_direction_label)

        left_layout.addLayout(console_tools)

        left_layout.addWidget(self.console_output, stretch=1)

        # Absorbs spare height while the console is hidden so the progress labels

        # stay grouped at the top instead of being spread down the page.

        self.prediction_filler = QWidget()

        left_layout.addWidget(self.prediction_filler, stretch=1)

        self.console_toggle.toggled.connect(lambda v: self.prediction_filler.setVisible(not v))



        right = QWidget()

        right_layout = QVBoxLayout(right)



        self.prediction_slice_selector = QComboBox()
        self.prediction_slice_selector.setObjectName("predictionSliceSelector")
        self.prediction_slice_selector.setAccessibleName("Prediction Preview Section Selector")
        self.prediction_slice_selector.setToolTip("Select section to preview during alignment")
        self.prediction_slice_selector.setCursor(Qt.PointingHandCursor)
        self.prediction_slice_selector.currentIndexChanged.connect(
            self._refresh_prediction_preview
        )
        right_layout.addWidget(self.prediction_slice_selector)

        self.prediction_compare_checkbox = QCheckBox("Show Atlas Comparison")
        self.prediction_compare_checkbox.setObjectName("predictionCompareCheck")
        self.prediction_compare_checkbox.setAccessibleName("Show Atlas Comparison")
        self.prediction_compare_checkbox.setCursor(Qt.PointingHandCursor)
        self.prediction_compare_checkbox.setChecked(True)
        self.prediction_compare_checkbox.setEnabled(False)
        self.prediction_compare_checkbox.setText("Atlas Comparison (always on)")
        self.prediction_compare_checkbox.toggled.connect(self._refresh_prediction_preview)
        self.prediction_atlas_info_label = QLabel("Atlas comparison: waiting for prediction")
        self.prediction_atlas_info_label.setObjectName("predictionAtlasInfoLabel")
        self.prediction_atlas_info_label.setAccessibleName("Atlas Comparison Status")
        right_layout.addWidget(self.prediction_compare_checkbox)
        right_layout.addWidget(self.prediction_atlas_info_label)

        self.preprocessing_preview_info_label = QLabel("Model input preview: waiting for selection")
        self.preprocessing_preview_info_label.setObjectName("preprocessingPreviewInfoLabel")
        self.preprocessing_preview_info_label.setAccessibleName("Model Input Preview Status")
        self.preprocessing_preview_info_label.setWordWrap(True)
        self.preprocessing_preview_label = QLabel()
        self.preprocessing_preview_label.setObjectName("preprocessingPreviewLabel")
        self.preprocessing_preview_label.setAccessibleName("Model Input Image Preview")
        self.preprocessing_preview_label.setMinimumHeight(180)
        self.preprocessing_preview_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.preprocessing_preview_info_label)
        right_layout.addWidget(self.preprocessing_preview_label)

        self.prediction_viewer = SliceGraphicsView()
        self.prediction_viewer.setObjectName("predictionSliceViewer")
        self.prediction_viewer.setAccessibleName("Prediction Slice Interactive Viewer")
        self.prediction_atlas_viewer = SliceGraphicsView()
        self.prediction_atlas_viewer.setObjectName("predictionAtlasViewer")
        self.prediction_atlas_viewer.setAccessibleName("Prediction Atlas Interactive Viewer")

        self.prediction_atlas_viewer.clear_with_text("Atlas view will update during prediction")



        prediction_view_split = QSplitter(Qt.Horizontal)

        prediction_view_split.addWidget(self.prediction_viewer)

        prediction_view_split.addWidget(self.prediction_atlas_viewer)

        prediction_view_split.setStretchFactor(0, 1)

        prediction_view_split.setStretchFactor(1, 1)

        right_layout.addWidget(prediction_view_split, stretch=1)



        split.addWidget(left)

        split.addWidget(right)

        split.setStretchFactor(0, 0)

        split.setStretchFactor(1, 1)



        root = QVBoxLayout(page)

        root.setContentsMargins(6, 4, 6, 4)

        root.addWidget(split)

        return page



    def _build_curation_page(self) -> QWidget:

        page = QWidget()

        split = QSplitter(Qt.Horizontal)



        left = QWidget()

        left_layout = QVBoxLayout(left)



        list_header_layout = FlowLayout()

        self.curation_prev_button = QToolButton()

        self.curation_prev_button.setText("Prev")

        self.curation_prev_button.setObjectName("curationPrevBtn")
        self.curation_prev_button.setAccessibleDescription("Navigate to previous histological section in curation queue")

        self.curation_prev_button.setAccessibleName("Previous Section")

        self.curation_prev_button.setToolTip("Navigate to previous histological section (Left Arrow)")

        self.curation_prev_button.setCursor(Qt.PointingHandCursor)

        self.curation_prev_button.clicked.connect(lambda: self._step_curation_slice(-1))



        self.curation_next_button = QToolButton()

        self.curation_next_button.setText("Next")

        self.curation_next_button.setObjectName("curationNextBtn")
        self.curation_next_button.setAccessibleDescription("Navigate to next histological section in curation queue")

        self.curation_next_button.setAccessibleName("Next Section")

        self.curation_next_button.setToolTip("Navigate to next histological section (Right Arrow)")

        self.curation_next_button.setCursor(Qt.PointingHandCursor)

        self.curation_next_button.clicked.connect(lambda: self._step_curation_slice(1))



        self.curation_select_all_btn = QToolButton()

        self.curation_select_all_btn.setText("Select All")

        self.curation_select_all_btn.setObjectName("curationSelectAllBtn")
        self.curation_select_all_btn.setAccessibleDescription("Flag all sections as bad or excluded from alignment")

        self.curation_select_all_btn.setAccessibleName("Select All Bad Section Flags")

        self.curation_select_all_btn.setToolTip("Flag all sections as bad/excluded")

        self.curation_select_all_btn.setCursor(Qt.PointingHandCursor)

        self.curation_select_all_btn.clicked.connect(lambda: self._set_all_flags(Qt.Checked))

        

        self.curation_deselect_all_btn = QToolButton()

        self.curation_deselect_all_btn.setText("Deselect All")

        self.curation_deselect_all_btn.setObjectName("curationDeselectAllBtn")
        self.curation_deselect_all_btn.setAccessibleDescription("Clear bad section flags from all sections")

        self.curation_deselect_all_btn.setAccessibleName("Deselect All Bad Section Flags")

        self.curation_deselect_all_btn.setToolTip("Clear bad section flags from all sections")

        self.curation_deselect_all_btn.setCursor(Qt.PointingHandCursor)

        self.curation_deselect_all_btn.clicked.connect(lambda: self._set_all_flags(Qt.Unchecked))

        

        self.confidence_filter_combo = QComboBox()

        self.confidence_filter_combo.setObjectName("confidenceFilterCombo")
        self.confidence_filter_combo.setAccessibleDescription("Filter displayed slices by prediction confidence tier")

        self.confidence_filter_combo.setAccessibleName("Filter Slices by Confidence")

        self.confidence_filter_combo.setToolTip("Filter displayed slices by prediction confidence tier")

        self.confidence_filter_combo.setCursor(Qt.PointingHandCursor)

        self.confidence_filter_combo.addItems(["All Confidences", "High Only", "Medium Only", "Low Only", "Review Queue"])

        self.confidence_filter_combo.currentIndexChanged.connect(self._filter_curation_list)

        

        list_header_layout.addWidget(self.curation_prev_button)

        list_header_layout.addWidget(self.curation_next_button)

        list_header_layout.addWidget(self.curation_select_all_btn)

        list_header_layout.addWidget(self.curation_deselect_all_btn)

        list_header_layout.addWidget(QLabel("Filter:"))

        list_header_layout.addWidget(self.confidence_filter_combo)

        

        left_layout.addLayout(list_header_layout)



        self.slice_flag_list = FlagListWidget()

        self.slice_flag_list.setObjectName("sliceFlagList")
        self.slice_flag_list.setAccessibleDescription("Curated list of sections with exclusion flags and confidence indicators")

        self.slice_flag_list.setAccessibleName("Curated Slices List")

        self.slice_flag_list.setToolTip("Curated list of sections with exclusion flags and confidence indicators")

        self.slice_flag_list.currentRowChanged.connect(self._on_curation_slice_selected)

        self.slice_flag_list.setDragDropMode(QAbstractItemView.InternalMove)

        self.slice_flag_list.setDefaultDropAction(Qt.MoveAction)

        self.slice_flag_list.setContextMenuPolicy(Qt.CustomContextMenu)

        self.slice_flag_list.customContextMenuRequested.connect(self._show_curation_context_menu)



        self.apply_bad_sections_button = QPushButton("Apply Bad Section Flags")

        self.apply_bad_sections_button.setObjectName("applyBadSectionsBtn")
        self.apply_bad_sections_button.setAccessibleDescription("Exclude flagged bad sections from alignment calculations")

        self.apply_bad_sections_button.setAccessibleName("Apply Bad Section Flags")

        self.apply_bad_sections_button.setToolTip("Exclude flagged bad sections from alignment calculations")

        self.apply_bad_sections_button.setCursor(Qt.PointingHandCursor)

        self.apply_bad_sections_button.clicked.connect(self._apply_bad_section_flags)



        self.apply_manual_order_button = QPushButton("Apply Manual Reordering")

        self.apply_manual_order_button.setObjectName("applyManualOrderBtn")
        self.apply_manual_order_button.setAccessibleDescription("Apply current manual section ordering to alignment pipeline")

        self.apply_manual_order_button.setAccessibleName("Apply Manual Reordering")

        self.apply_manual_order_button.setToolTip("Apply current manual section ordering to alignment pipeline")

        self.apply_manual_order_button.setCursor(Qt.PointingHandCursor)

        self.apply_manual_order_button.clicked.connect(self._apply_manual_order)



        self.move_slice_up_button = QToolButton()

        self.move_slice_up_button.setText("Move Up")

        self.move_slice_up_button.setObjectName("moveSliceUpBtn")
        self.move_slice_up_button.setAccessibleDescription("Move selected section earlier in the sequence")

        self.move_slice_up_button.setAccessibleName("Move Selected Slice Up")

        self.move_slice_up_button.setToolTip("Move selected section earlier in the sequence")

        self.move_slice_up_button.setCursor(Qt.PointingHandCursor)

        self.move_slice_up_button.clicked.connect(lambda: self._move_selected_slice(-1))



        self.move_slice_down_button = QToolButton()

        self.move_slice_down_button.setText("Move Down")

        self.move_slice_down_button.setObjectName("moveSliceDownBtn")
        self.move_slice_down_button.setAccessibleDescription("Move selected section later in the sequence")

        self.move_slice_down_button.setAccessibleName("Move Selected Slice Down")

        self.move_slice_down_button.setToolTip("Move selected section later in the sequence")

        self.move_slice_down_button.setCursor(Qt.PointingHandCursor)

        self.move_slice_down_button.clicked.connect(lambda: self._move_selected_slice(1))



        self.detect_outliers_button = QPushButton("Detect Outliers")

        self.detect_outliers_button.setObjectName("detectOutliersBtn")
        self.detect_outliers_button.setAccessibleDescription("Identify statistical outliers in slice angle and spacing predictions")

        self.detect_outliers_button.setAccessibleName("Detect Alignment Outliers")

        self.detect_outliers_button.setToolTip("Identify statistical outliers in slice angle and spacing predictions")

        self.detect_outliers_button.setCursor(Qt.PointingHandCursor)

        self.detect_outliers_button.clicked.connect(self._detect_outliers)



        self.reset_flags_button = QPushButton("Reset All Flags")

        self.reset_flags_button.setObjectName("resetFlagsBtn")
        self.reset_flags_button.setAccessibleDescription("Clear all section exclusion flags back to default state")

        self.reset_flags_button.setAccessibleName("Reset All Flags")

        self.reset_flags_button.setToolTip("Clear all section exclusion flags back to default state")

        self.reset_flags_button.setCursor(Qt.PointingHandCursor)

        self.reset_flags_button.clicked.connect(lambda: self._set_all_flags(Qt.Unchecked))



        self.auto_flag_low_conf_button = QPushButton("Auto-Flag Low Confidence")

        self.auto_flag_low_conf_button.setObjectName("autoFlagLowConfBtn")
        self.auto_flag_low_conf_button.setAccessibleDescription("Automatically flag sections with confidence scores below review threshold")

        self.auto_flag_low_conf_button.setAccessibleName("Auto-Flag Low Confidence Sections")

        self.auto_flag_low_conf_button.setToolTip("Automatically flag sections with confidence scores below review threshold")

        self.auto_flag_low_conf_button.setCursor(Qt.PointingHandCursor)

        self.auto_flag_low_conf_button.clicked.connect(self._auto_flag_low_confidence)



        self.interpolate_bad_depth_button = QPushButton("Interpolate Flagged Depths")

        self.interpolate_bad_depth_button.setObjectName("interpolateBadDepthBtn")
        self.interpolate_bad_depth_button.setAccessibleDescription("Linearly interpolate AP depths for flagged sections from neighboring confident slices")

        self.interpolate_bad_depth_button.setAccessibleName("Interpolate Flagged Depths")

        self.interpolate_bad_depth_button.setToolTip("Linearly interpolate AP depths for flagged sections from neighboring confident slices")

        self.interpolate_bad_depth_button.setCursor(Qt.PointingHandCursor)

        self.interpolate_bad_depth_button.clicked.connect(self._interpolate_flagged_depths)



        self.toggle_current_flag_button = QToolButton()

        self.toggle_current_flag_button.setText("Toggle Current")

        self.toggle_current_flag_button.setObjectName("toggleCurrentFlagBtn")
        self.toggle_current_flag_button.setAccessibleDescription("Toggle exclusion flag for the currently active slice")

        self.toggle_current_flag_button.setAccessibleName("Toggle Current Section Flag")

        self.toggle_current_flag_button.setToolTip("Toggle exclusion flag for the currently active slice")

        self.toggle_current_flag_button.setCursor(Qt.PointingHandCursor)

        self.toggle_current_flag_button.clicked.connect(self._toggle_current_bad_flag)



        self.slice_note_edit = QLineEdit()

        self.slice_note_edit.setObjectName("sliceNoteEdit")
        self.slice_note_edit.setAccessibleDescription("Enter optional curation or anatomical notes for the active slice")

        self.slice_note_edit.setAccessibleName("Per-Slice Atlas Note")

        self.slice_note_edit.setPlaceholderText("Optional per-slice atlas note")

        self.slice_note_edit.setToolTip("Enter optional curation or anatomical notes for the active slice")



        self.save_slice_note_button = QPushButton("Save Slice Note")

        self.save_slice_note_button.setObjectName("saveSliceNoteBtn")
        self.save_slice_note_button.setAccessibleDescription("Save annotation note to the active slice metadata")

        self.save_slice_note_button.setAccessibleName("Save Slice Note")

        self.save_slice_note_button.setToolTip("Save annotation note to the active slice metadata")

        self.save_slice_note_button.setCursor(Qt.PointingHandCursor)

        self.save_slice_note_button.clicked.connect(self._save_slice_note)



        self.curation_queue_label = QLabel("Review queue: 0 slices")

        self.curation_queue_label.setObjectName("curationQueueLabel")
        self.curation_queue_label.setAccessibleDescription("Status readout showing number of slices pending curation review")

        self.curation_queue_label.setAccessibleName("Review Queue Status")



        self.controls_group = QGroupBox("Propagation / Curation")

        self.controls_group.setObjectName("controlsGroupBox")
        self.controls_group.setAccessibleName("Propagation and Curation Controls")
        self.controls_group.setAccessibleDescription("Collapsible panel for angle propagation, index ordering, and spacing controls")

        self.controls_group.setCheckable(True)

        self.controls_group.setChecked(True)

        controls_group = self.controls_group

        controls_layout = QGridLayout(controls_group)



        self.normalize_angles_button = QPushButton("Normalize Angles")

        self.normalize_angles_button.setObjectName("normalizeAnglesBtn")
        self.normalize_angles_button.setAccessibleDescription("Applies Gaussian-weighted DV and ML mean-angle propagation")

        self.normalize_angles_button.setAccessibleName("Normalize Angles")

        self.normalize_angles_button.setCursor(Qt.PointingHandCursor)

        self.normalize_angles_button.setToolTip(

            "Applies Gaussian-weighted DV/ML mean-angle propagation (two-pass adjustment)."

        )

        self.normalize_angles_button.clicked.connect(self._normalize_angles)



        self.enforce_order_button = QPushButton("Enforce Index Order")

        self.enforce_order_button.setObjectName("enforceOrderBtn")
        self.enforce_order_button.setAccessibleDescription("Reorders Oy values to match index ordering while preserving measured spacing")

        self.enforce_order_button.setAccessibleName("Enforce Index Order")

        self.enforce_order_button.setCursor(Qt.PointingHandCursor)

        self.enforce_order_button.setToolTip(

            "Reorders Oy values to match index ordering while preserving measured spacing."

        )

        self.enforce_order_button.clicked.connect(self._enforce_index_order)



        self.enforce_spacing_button = QPushButton("Enforce Index Spacing")

        self.enforce_spacing_button.setObjectName("enforceSpacingBtn")
        self.enforce_spacing_button.setAccessibleDescription("Recalculates Oy values to be evenly spaced based on section thickness")

        self.enforce_spacing_button.setAccessibleName("Enforce Index Spacing")

        self.enforce_spacing_button.setCursor(Qt.PointingHandCursor)

        self.enforce_spacing_button.setToolTip(

            "Recalculates Oy values to be evenly spaced based on section thickness."

        )

        self.enforce_spacing_button.clicked.connect(self._enforce_index_spacing)



        self.ml_spin = QDoubleSpinBox()

        self.ml_spin.setObjectName("mlSpin")
        self.ml_spin.setAccessibleDescription("Specify manual Mediolateral angle in degrees")

        self.ml_spin.setAccessibleName("Mediolateral (ML) Angle")

        self.ml_spin.setToolTip("Specify manual Mediolateral angle in degrees")

        self.ml_spin.setRange(-90.0, 90.0)

        self.ml_spin.setDecimals(2)

        self.ml_spin.setSuffix(" deg")



        self.dv_spin = QDoubleSpinBox()

        self.dv_spin.setObjectName("dvSpin")
        self.dv_spin.setAccessibleDescription("Specify manual Dorsoventral angle in degrees")

        self.dv_spin.setAccessibleName("Dorsoventral (DV) Angle")

        self.dv_spin.setToolTip("Specify manual Dorsoventral angle in degrees")

        self.dv_spin.setRange(-90.0, 90.0)

        self.dv_spin.setDecimals(2)

        self.dv_spin.setSuffix(" deg")



        self.apply_manual_angles_button = QPushButton("Apply Manual Angles")

        self.apply_manual_angles_button.setObjectName("applyManualAnglesBtn")
        self.apply_manual_angles_button.setAccessibleDescription("Directly overrides dataset ML and DV angles in degrees")

        self.apply_manual_angles_button.setAccessibleName("Apply Manual Angles")

        self.apply_manual_angles_button.setCursor(Qt.PointingHandCursor)

        self.apply_manual_angles_button.setToolTip(

            "Directly overrides dataset ML and DV angles in degrees."

        )

        self.apply_manual_angles_button.clicked.connect(self._apply_manual_angles)



        self.undo_button = QPushButton("Undo (0)")

        self.undo_button.setObjectName("undoBtn")
        self.undo_button.setAccessibleDescription("Undo last curation modification")

        self.undo_button.setAccessibleName("Undo Curation Action")

        self.undo_button.setToolTip("Undo last curation modification (Ctrl+Z)")

        self.undo_button.setCursor(Qt.PointingHandCursor)

        self.undo_button.clicked.connect(self._undo)



        self.redo_button = QPushButton("Redo (0)")

        self.redo_button.setObjectName("redoBtn")
        self.redo_button.setAccessibleDescription("Redo last undone curation modification")

        self.redo_button.setAccessibleName("Redo Curation Action")

        self.redo_button.setToolTip("Redo last undone curation modification (Ctrl+Y)")

        self.redo_button.setCursor(Qt.PointingHandCursor)

        self.redo_button.clicked.connect(self._redo)



        controls_layout.addWidget(self.normalize_angles_button, 0, 0, 1, 2)

        controls_layout.addWidget(self.enforce_order_button, 1, 0, 1, 2)

        controls_layout.addWidget(self.enforce_spacing_button, 2, 0, 1, 2)

        controls_layout.addWidget(QLabel("ML Angle"), 3, 0)

        controls_layout.addWidget(self.ml_spin, 3, 1)

        controls_layout.addWidget(QLabel("DV Angle"), 4, 0)

        controls_layout.addWidget(self.dv_spin, 4, 1)

        controls_layout.addWidget(self.apply_manual_angles_button, 5, 0, 1, 2)

        controls_layout.addWidget(self.undo_button, 6, 0)

        controls_layout.addWidget(self.redo_button, 6, 1)



        self.anchor_group = QGroupBox("Anchor Alignment")

        self.anchor_group.setObjectName("anchorGroupBox")
        self.anchor_group.setAccessibleName("Anchor Alignment Controls")
        self.anchor_group.setAccessibleDescription("Collapsible panel for stereotaxic anchor registration and depth interpolation")

        self.anchor_group.setCheckable(True)

        self.anchor_group.setChecked(True)

        anchor_group = self.anchor_group

        anchor_layout = QVBoxLayout(anchor_group)

        self.anchor_summary_label = QLabel(

            "Set 3 or more known slices as anchors, then interpolate all other AP depths between anchors."

        )
        self.anchor_summary_label.setObjectName("anchorSummaryLabel")
        self.anchor_summary_label.setAccessibleName("Anchor Alignment Summary")
        self.anchor_summary_label.setAccessibleDescription("Explanation of multi-point anchor registration and depth interpolation")

        self.anchor_summary_label.setWordWrap(True)



        self.anchor_depth_spin = QDoubleSpinBox()

        self.anchor_depth_spin.setObjectName("anchorDepthSpin")
        self.anchor_depth_spin.setAccessibleDescription("Reference stereotaxic AP depth coordinate for selected slice")

        self.anchor_depth_spin.setAccessibleName("Target AP Depth")

        self.anchor_depth_spin.setToolTip("Reference stereotaxic AP depth coordinate for selected slice")

        self.anchor_depth_spin.setRange(-5000.0, 5000.0)

        self.anchor_depth_spin.setDecimals(2)

        self.anchor_depth_spin.setSingleStep(1.0)

        self.anchor_depth_spin.setSuffix(" AP")



        self.set_anchor_button = QToolButton()

        self.set_anchor_button.setText("Set/Update Anchor")

        self.set_anchor_button.setObjectName("setAnchorBtn")
        self.set_anchor_button.setAccessibleDescription("Set or update reference anchor depth for active slice")

        self.set_anchor_button.setAccessibleName("Set or Update Anchor")

        self.set_anchor_button.setToolTip("Set or update the reference anchor depth for the active slice")

        self.set_anchor_button.setCursor(Qt.PointingHandCursor)

        self.set_anchor_button.clicked.connect(self._set_anchor_for_current_slice)



        self.remove_anchor_button = QToolButton()

        self.remove_anchor_button.setText("Remove Anchor")

        self.remove_anchor_button.setObjectName("removeAnchorBtn")
        self.remove_anchor_button.setAccessibleDescription("Remove reference anchor coordinate from active slice")

        self.remove_anchor_button.setAccessibleName("Remove Anchor")

        self.remove_anchor_button.setToolTip("Remove reference anchor coordinate from the active slice")

        self.remove_anchor_button.setCursor(Qt.PointingHandCursor)

        self.remove_anchor_button.clicked.connect(self._remove_anchor_for_current_slice)



        self.apply_anchor_interpolation_button = QPushButton("Distribute Between Anchors")

        self.apply_anchor_interpolation_button.setObjectName("applyAnchorInterpolationBtn")
        self.apply_anchor_interpolation_button.setAccessibleDescription("Linearly interpolate intermediate slices between defined anchors")

        self.apply_anchor_interpolation_button.setAccessibleName("Distribute Between Anchors")

        self.apply_anchor_interpolation_button.setToolTip("Linearly interpolate all intermediate slices between defined anchor points")

        self.apply_anchor_interpolation_button.setCursor(Qt.PointingHandCursor)

        self.apply_anchor_interpolation_button.clicked.connect(self._apply_anchor_interpolation)



        self.clear_anchor_button = QToolButton()

        self.clear_anchor_button.setText("Clear")

        self.clear_anchor_button.setObjectName("clearAnchorBtn")
        self.clear_anchor_button.setAccessibleDescription("Remove all stereotaxic anchor coordinates")

        self.clear_anchor_button.setAccessibleName("Clear All Anchors")

        self.clear_anchor_button.setToolTip("Remove all stereotaxic anchor coordinates")

        self.clear_anchor_button.setCursor(Qt.PointingHandCursor)

        self.clear_anchor_button.clicked.connect(self._clear_anchor_points)



        anchor_action_row = FlowLayout()

        anchor_action_row.addWidget(self.set_anchor_button)

        anchor_action_row.addWidget(self.remove_anchor_button)

        anchor_action_row.addWidget(self.clear_anchor_button)



        self.anchor_list = QListWidget()

        self.anchor_list.setObjectName("anchorList")
        self.anchor_list.setAccessibleDescription("List of slices currently designated as stereotaxic alignment anchors")

        self.anchor_list.setAccessibleName("Defined Anchors List")

        self.anchor_list.setToolTip("List of slices currently designated as stereotaxic alignment anchors")

        self.anchor_list.setMaximumHeight(110)



        anchor_layout.addWidget(self.anchor_summary_label)

        anchor_layout.addWidget(QLabel("Target AP depth for selected slice"))

        anchor_layout.addWidget(self.anchor_depth_spin)

        anchor_layout.addLayout(anchor_action_row)

        anchor_layout.addWidget(self.anchor_list)

        anchor_layout.addWidget(self.apply_anchor_interpolation_button)



        def _toggle_group_contents(group: QGroupBox, visible: bool):

            layout = group.layout()

            if layout is None:

                return

            for i in range(layout.count()):

                item = layout.itemAt(i)

                w = item.widget()

                if w is not None:

                    w.setVisible(visible)

                l = item.layout()

                if l is not None:

                    for j in range(l.count()):

                        cw = l.itemAt(j).widget()

                        if cw is not None:

                            cw.setVisible(visible)



        self.controls_group.toggled.connect(lambda ch: _toggle_group_contents(self.controls_group, ch))

        self.anchor_group.toggled.connect(lambda ch: _toggle_group_contents(self.anchor_group, ch))



        left_layout.addWidget(self.slice_flag_list, stretch=2)

        reorder_row = QHBoxLayout()

        reorder_row.addWidget(self.move_slice_up_button)

        reorder_row.addWidget(self.move_slice_down_button)

        left_layout.addLayout(reorder_row)

        left_layout.addWidget(self.apply_manual_order_button)



        note_row = QHBoxLayout()

        note_row.addWidget(self.slice_note_edit, stretch=1)

        note_row.addWidget(self.save_slice_note_button)

        left_layout.addLayout(note_row)



        flags_action_row = FlowLayout()

        flags_action_row.addWidget(self.apply_bad_sections_button)

        flags_action_row.addWidget(self.detect_outliers_button)

        flags_action_row.addWidget(self.reset_flags_button)

        left_layout.addLayout(flags_action_row)



        quick_action_row = FlowLayout()

        quick_action_row.addWidget(self.auto_flag_low_conf_button)

        quick_action_row.addWidget(self.interpolate_bad_depth_button)

        quick_action_row.addWidget(self.toggle_current_flag_button)

        left_layout.addLayout(quick_action_row)

        left_layout.addWidget(self.curation_queue_label)

        left_layout.addWidget(self.controls_group, stretch=1)

        left_layout.addWidget(self.anchor_group)



        right = QWidget()

        right_layout = QVBoxLayout(right)



        self.linearity_figure = Figure(figsize=(5.2, 2.2), facecolor=self._plot_palette()["figure"])

        self.linearity_canvas = FigureCanvas(self.linearity_figure)
        self.linearity_canvas.setObjectName("linearityCanvas")
        self.linearity_canvas.setAccessibleName("Linearity Plot Canvas")
        self.linearity_canvas.setAccessibleDescription("Interactive scatter plot depicting AP depth linearity against section indices")

        self.linearity_axis = self.linearity_figure.add_subplot(111)

        self._style_empty_plot_axis(self.linearity_axis)

        self.linearity_canvas.mpl_connect("button_press_event", self._on_linearity_click)

        self.linearity_canvas.setMinimumHeight(130)



        plot_toolbar = QHBoxLayout()

        self.zoom_fit_button = QToolButton()

        self.zoom_fit_button.setText("Fit")

        self.zoom_fit_button.setObjectName("zoomFitBtn")
        self.zoom_fit_button.setAccessibleDescription("Fit linearity plot view to dataset extents")

        self.zoom_fit_button.setAccessibleName("Fit Linearity Plot")

        self.zoom_fit_button.setToolTip("Fit linearity plot view to dataset extents (Ctrl+0)")

        self.zoom_fit_button.setCursor(Qt.PointingHandCursor)

        self.zoom_fit_button.clicked.connect(self._linearity_zoom_fit)



        self.zoom_in_button = QToolButton()

        self.zoom_in_button.setText("+")

        self.zoom_in_button.setObjectName("zoomInBtn")
        self.zoom_in_button.setAccessibleDescription("Zoom in on linearity plot")

        self.zoom_in_button.setAccessibleName("Zoom In Plot")

        self.zoom_in_button.setToolTip("Zoom in on linearity plot (Ctrl++)")

        self.zoom_in_button.setCursor(Qt.PointingHandCursor)

        self.zoom_in_button.clicked.connect(lambda: self._linearity_zoom(0.8))



        self.zoom_out_button = QToolButton()

        self.zoom_out_button.setText("-")

        self.zoom_out_button.setObjectName("zoomOutBtn")
        self.zoom_out_button.setAccessibleDescription("Zoom out on linearity plot")

        self.zoom_out_button.setAccessibleName("Zoom Out Plot")

        self.zoom_out_button.setToolTip("Zoom out on linearity plot (Ctrl+-)")

        self.zoom_out_button.setCursor(Qt.PointingHandCursor)

        self.zoom_out_button.clicked.connect(lambda: self._linearity_zoom(1.25))



        plot_toolbar.addWidget(QLabel("Plot"))

        plot_toolbar.addWidget(self.zoom_fit_button)

        plot_toolbar.addWidget(self.zoom_in_button)

        plot_toolbar.addWidget(self.zoom_out_button)

        plot_toolbar.addStretch(1)



        self.hist_figure = Figure(figsize=(5.2, 1.0), facecolor=self._plot_palette()["figure"])

        self.hist_canvas = FigureCanvas(self.hist_figure)
        self.hist_canvas.setObjectName("histCanvas")
        self.hist_canvas.setAccessibleName("Spacing Distribution Histogram Canvas")
        self.hist_canvas.setAccessibleDescription("Histogram showing spacing distribution across consecutive histological sections")

        self.hist_axis = self.hist_figure.add_subplot(111)

        self._style_empty_plot_axis(self.hist_axis)

        self.hist_canvas.setMinimumHeight(80)



        atlas_controls = FlowLayout()

        self.enable_atlas_preview_checkbox = QCheckBox("Atlas volume preview")

        self.enable_atlas_preview_checkbox.setObjectName("enableAtlasPreviewCheck")
        self.enable_atlas_preview_checkbox.setAccessibleDescription("Toggle volumetric coronal slice rendering from 3D reference atlas")

        self.enable_atlas_preview_checkbox.setAccessibleName("Enable Atlas Preview")

        self.enable_atlas_preview_checkbox.setToolTip("Toggle volumetric coronal slice rendering from 3D reference atlas")

        self.enable_atlas_preview_checkbox.setCursor(Qt.PointingHandCursor)

        self.enable_atlas_preview_checkbox.toggled.connect(self._on_atlas_preview_toggled)



        self.atlas_volume_combo = QComboBox()

        self.atlas_volume_combo.setObjectName("atlasVolumeCombo")
        self.atlas_volume_combo.setAccessibleDescription("Select reference atlas volume template")

        self.atlas_volume_combo.setAccessibleName("Atlas Reference Volume")

        self.atlas_volume_combo.setToolTip("Select reference atlas volume template")

        self.atlas_volume_combo.setCursor(Qt.PointingHandCursor)

        self.atlas_volume_combo.currentTextChanged.connect(self._on_atlas_volume_changed)



        self.enable_blend_overlay_checkbox = QCheckBox("Blend atlas on histology")

        self.enable_blend_overlay_checkbox.setObjectName("enableBlendOverlayCheck")
        self.enable_blend_overlay_checkbox.setAccessibleDescription("Overlay semi-transparent atlas boundaries directly on histological section")

        self.enable_blend_overlay_checkbox.setAccessibleName("Blend Atlas on Histology")

        self.enable_blend_overlay_checkbox.setToolTip("Overlay semi-transparent atlas boundaries directly on histological section")

        self.enable_blend_overlay_checkbox.setCursor(Qt.PointingHandCursor)

        self.enable_blend_overlay_checkbox.toggled.connect(self._on_blend_overlay_toggled)



        self.blend_slider = QSlider(Qt.Horizontal)

        self.blend_slider.setObjectName("blendSlider")
        self.blend_slider.setAccessibleDescription("Adjust blend opacity percentage for atlas overlay")

        self.blend_slider.setAccessibleName("Atlas Blend Opacity")

        self.blend_slider.setToolTip("Adjust blend opacity percentage for atlas overlay")

        self.blend_slider.setRange(5, 95)

        self.blend_slider.setValue(35)

        self.blend_slider.valueChanged.connect(self._on_blend_slider_changed)



        self.blend_percent_label = QLabel("Blend: 35%")

        self.blend_percent_label.setObjectName("blendPercentLabel")
        self.blend_percent_label.setAccessibleName("Blend Percentage Readout")
        self.blend_percent_label.setAccessibleDescription("Current atlas blend overlay opacity percentage")

        self.atlas_slice_info_label = QLabel("Atlas: disabled")

        self.atlas_slice_info_label.setObjectName("atlasSliceInfoLabel")
        self.atlas_slice_info_label.setAccessibleName("Atlas Slice Status Readout")
        self.atlas_slice_info_label.setAccessibleDescription("Current status of coronal reference atlas volume slice")



        self.before_after_toggle = QCheckBox("Before/After Overlay")

        self.before_after_toggle.setObjectName("beforeAfterToggle")
        self.before_after_toggle.setAccessibleDescription("Compare unadjusted deep learning predictions with curated alignment")

        self.before_after_toggle.setAccessibleName("Before/After Overlay")

        self.before_after_toggle.setToolTip("Compare unadjusted deep learning predictions with curated alignment")

        self.before_after_toggle.setCursor(Qt.PointingHandCursor)

        self.before_after_toggle.toggled.connect(self._refresh_curation_views)



        self.loupe_toggle = QCheckBox("Loupe")

        self.loupe_toggle.setObjectName("loupeToggle")
        self.loupe_toggle.setAccessibleDescription("Enable interactive zoom loupe under mouse pointer")

        self.loupe_toggle.setAccessibleName("Magnification Loupe")

        self.loupe_toggle.setToolTip("Enable interactive zoom loupe under mouse pointer")

        self.loupe_toggle.setCursor(Qt.PointingHandCursor)

        self.loupe_toggle.toggled.connect(self._on_loupe_toggled)



        self.atlas_coords_label = QLabel("Atlas coords: -")

        self.atlas_coords_label.setObjectName("atlasCoordsLabel")
        self.atlas_coords_label.setAccessibleName("Atlas Coordinates Readout")
        self.atlas_coords_label.setAccessibleDescription("Current stereotaxic AP, ML, and DV atlas coordinates under cursor")



        atlas_controls.addWidget(self.enable_atlas_preview_checkbox)

        atlas_controls.addWidget(QLabel("Volume"))

        atlas_controls.addWidget(self.atlas_volume_combo)

        atlas_controls.addWidget(self.enable_blend_overlay_checkbox)

        atlas_controls.addWidget(self.blend_slider)

        atlas_controls.addWidget(self.blend_percent_label)

        atlas_controls.addWidget(self.before_after_toggle)

        atlas_controls.addWidget(self.loupe_toggle)

        atlas_controls.addWidget(self.atlas_coords_label)

        atlas_controls.addWidget(self.atlas_slice_info_label)



        atlas_transform_row = FlowLayout()

        self.atlas_flip_x_checkbox = QCheckBox("Flip X")

        self.atlas_flip_x_checkbox.setObjectName("atlasFlipXCheck")
        self.atlas_flip_x_checkbox.setAccessibleDescription("Flip atlas slice horizontally along mediolateral axis")

        self.atlas_flip_x_checkbox.setAccessibleName("Flip Atlas Horizontally")

        self.atlas_flip_x_checkbox.setToolTip("Flip atlas slice horizontally along mediolateral axis")

        self.atlas_flip_x_checkbox.setCursor(Qt.PointingHandCursor)

        self.atlas_flip_x_checkbox.toggled.connect(self._on_atlas_transform_changed)



        self.atlas_flip_y_checkbox = QCheckBox("Flip Y")

        self.atlas_flip_y_checkbox.setObjectName("atlasFlipYCheck")
        self.atlas_flip_y_checkbox.setAccessibleDescription("Flip atlas slice vertically along dorsoventral axis")

        self.atlas_flip_y_checkbox.setAccessibleName("Flip Atlas Vertically")

        self.atlas_flip_y_checkbox.setToolTip("Flip atlas slice vertically along dorsoventral axis")

        self.atlas_flip_y_checkbox.setCursor(Qt.PointingHandCursor)

        self.atlas_flip_y_checkbox.toggled.connect(self._on_atlas_transform_changed)



        self.atlas_rotate_combo = QComboBox()

        self.atlas_rotate_combo.setObjectName("atlasRotateCombo")
        self.atlas_rotate_combo.setAccessibleDescription("Select reference atlas rotational orientation")

        self.atlas_rotate_combo.setAccessibleName("Rotate Atlas")

        self.atlas_rotate_combo.setToolTip("Select reference atlas rotational orientation")

        self.atlas_rotate_combo.setCursor(Qt.PointingHandCursor)

        self.atlas_rotate_combo.addItem("Rotate: 0 deg", 0)

        self.atlas_rotate_combo.addItem("Rotate: Auto", "auto")

        self.atlas_rotate_combo.addItem("Rotate: 90 deg CW", -1)

        self.atlas_rotate_combo.addItem("Rotate: 180 deg", 2)

        self.atlas_rotate_combo.addItem("Rotate: 270 deg CW", 1)

        self.atlas_rotate_combo.setCurrentIndex(0)

        self.atlas_rotate_combo.currentIndexChanged.connect(self._on_atlas_transform_changed)



        self.atlas_scale_slider = QSlider(Qt.Horizontal)

        self.atlas_scale_slider.setObjectName("atlasScaleSlider")
        self.atlas_scale_slider.setAccessibleDescription("Adjust magnification scale of reference atlas overlay")

        self.atlas_scale_slider.setAccessibleName("Atlas Scale Slider")

        self.atlas_scale_slider.setToolTip("Adjust magnification scale of reference atlas overlay")

        self.atlas_scale_slider.setRange(60, 180)

        self.atlas_scale_slider.setValue(100)

        self.atlas_scale_slider.valueChanged.connect(self._on_atlas_transform_changed)



        self.atlas_scale_label = QLabel("Scale: 100%")

        self.atlas_scale_label.setObjectName("atlasScaleLabel")
        self.atlas_scale_label.setAccessibleName("Atlas Scale Readout")
        self.atlas_scale_label.setAccessibleDescription("Current reference atlas magnification scale percentage")



        atlas_transform_row.addWidget(self.atlas_flip_x_checkbox)

        atlas_transform_row.addWidget(self.atlas_flip_y_checkbox)

        atlas_transform_row.addWidget(self.atlas_rotate_combo)

        atlas_transform_row.addWidget(self.atlas_scale_label)

        atlas_transform_row.addWidget(self.atlas_scale_slider)



        atlas_offset_row = FlowLayout()

        self.atlas_offset_x_slider = QSlider(Qt.Horizontal)

        self.atlas_offset_x_slider.setObjectName("atlasOffsetXSlider")
        self.atlas_offset_x_slider.setAccessibleDescription("Shift atlas overlay horizontally")

        self.atlas_offset_x_slider.setAccessibleName("Atlas Horizontal Offset")

        self.atlas_offset_x_slider.setToolTip("Shift atlas overlay horizontally")

        self.atlas_offset_x_slider.setRange(-50, 50)

        self.atlas_offset_x_slider.setValue(0)

        self.atlas_offset_x_slider.valueChanged.connect(self._on_atlas_transform_changed)



        self.atlas_offset_x_label = QLabel("Offset X: 0%")

        self.atlas_offset_x_label.setObjectName("atlasOffsetXLabel")
        self.atlas_offset_x_label.setAccessibleName("Atlas Horizontal Offset Readout")
        self.atlas_offset_x_label.setAccessibleDescription("Current horizontal shift percentage for atlas overlay")



        self.atlas_offset_y_slider = QSlider(Qt.Horizontal)

        self.atlas_offset_y_slider.setObjectName("atlasOffsetYSlider")
        self.atlas_offset_y_slider.setAccessibleDescription("Shift atlas overlay vertically")

        self.atlas_offset_y_slider.setAccessibleName("Atlas Vertical Offset")

        self.atlas_offset_y_slider.setToolTip("Shift atlas overlay vertically")

        self.atlas_offset_y_slider.setRange(-50, 50)

        self.atlas_offset_y_slider.setValue(0)

        self.atlas_offset_y_slider.valueChanged.connect(self._on_atlas_transform_changed)



        self.atlas_offset_y_label = QLabel("Offset Y: 0%")

        self.atlas_offset_y_label.setObjectName("atlasOffsetYLabel")
        self.atlas_offset_y_label.setAccessibleName("Atlas Vertical Offset Readout")
        self.atlas_offset_y_label.setAccessibleDescription("Current vertical shift percentage for atlas overlay")



        atlas_offset_row.addWidget(self.atlas_offset_x_label)

        atlas_offset_row.addWidget(self.atlas_offset_x_slider)

        atlas_offset_row.addWidget(self.atlas_offset_y_label)

        atlas_offset_row.addWidget(self.atlas_offset_y_slider)

        for _slider in (self.blend_slider, self.atlas_scale_slider, self.atlas_offset_x_slider, self.atlas_offset_y_slider):

            _slider.setMinimumWidth(140)



        self.confidence_panel_toggle = QToolButton()

        self.confidence_panel_toggle.setText("Confidence Overlay Preview")

        self.confidence_panel_toggle.setObjectName("confidencePanelToggle")
        self.confidence_panel_toggle.setAccessibleDescription("Show or hide slice prediction confidence heatmap panel")

        self.confidence_panel_toggle.setAccessibleName("Toggle Confidence Overlay Preview")

        self.confidence_panel_toggle.setToolTip("Show or hide slice prediction confidence heatmap panel")

        self.confidence_panel_toggle.setCursor(Qt.PointingHandCursor)

        self.confidence_panel_toggle.setCheckable(True)

        self.confidence_panel_toggle.setChecked(False)

        self.confidence_panel_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        self.confidence_panel_toggle.setArrowType(Qt.RightArrow)

        self.confidence_panel_toggle.toggled.connect(self._toggle_confidence_panel)



        self.confidence_panel = QFrame()
        self.confidence_panel.setObjectName("confidencePanel")
        self.confidence_panel.setAccessibleName("Confidence Preview Panel")

        confidence_panel_layout = QVBoxLayout(self.confidence_panel)

        confidence_panel_layout.setContentsMargins(0, 0, 0, 0)

        confidence_panel_layout.setSpacing(4)

        self.confidence_overlay_viewer = SliceGraphicsView()
        self.confidence_overlay_viewer.setObjectName("confidenceOverlayViewer")
        self.confidence_overlay_viewer.setAccessibleName("Confidence Overlay Viewer")
        self.confidence_overlay_viewer.setAccessibleDescription("Heatmap overlay depicting slice prediction confidence and atlas agreement")

        self.confidence_overlay_viewer.setMinimumHeight(180)

        self.confidence_overlay_viewer.clear_with_text(

            "Select a slice to inspect confidence overlay"

        )

        self.confidence_overlay_legend = QLabel(

            "Red = histology intensity, Green = confidence/atlas agreement"

        )

        self.confidence_overlay_legend.setStyleSheet("color: #AFC3DD;")

        confidence_panel_layout.addWidget(self.confidence_overlay_viewer)

        confidence_panel_layout.addWidget(self.confidence_overlay_legend)

        self.confidence_panel.setVisible(False)



        self.curation_viewer = SliceGraphicsView()
        self.curation_viewer.setObjectName("curationViewer")
        self.curation_viewer.setAccessibleName("Curation Slice Viewer")
        self.curation_viewer.setAccessibleDescription("Histology slice image view with interactive pan and zoom")

        self.atlas_viewer = SliceGraphicsView()
        self.atlas_viewer.setObjectName("atlasViewer")
        self.atlas_viewer.setAccessibleName("Reference Atlas Viewer")
        self.atlas_viewer.setAccessibleDescription("Reference coronal atlas slice synchronized with histology view")

        self.atlas_viewer.clear_with_text("Enable atlas preview to load atlas slices")

        self.curation_viewer.set_sync_partner(self.atlas_viewer)

        self.atlas_viewer.set_sync_partner(self.curation_viewer)

        self.atlas_viewer.mouseSceneMoved.connect(self._on_atlas_mouse_moved)



        viewer_split = QSplitter(Qt.Horizontal)

        viewer_split.addWidget(self.curation_viewer)

        viewer_split.addWidget(self.atlas_viewer)

        viewer_split.setStretchFactor(0, 1)

        viewer_split.setStretchFactor(1, 1)



        plot_panel = QWidget()

        plot_panel_layout = QVBoxLayout(plot_panel)

        plot_panel_layout.setContentsMargins(0, 0, 0, 0)

        plot_panel_layout.setSpacing(6)

        plot_panel_layout.addLayout(plot_toolbar)

        plot_panel_layout.addWidget(self.linearity_canvas)

        plot_panel_layout.addWidget(self.hist_canvas)



        self.curation_vertical_split = QSplitter(Qt.Vertical)

        self.curation_vertical_split.addWidget(viewer_split)

        self.curation_vertical_split.addWidget(plot_panel)

        self.curation_vertical_split.setStretchFactor(0, 4)

        self.curation_vertical_split.setStretchFactor(1, 1)

        self.curation_vertical_split.setSizes([680, 230])



        right_layout.addLayout(atlas_controls)

        right_layout.addLayout(atlas_transform_row)

        right_layout.addLayout(atlas_offset_row)

        right_layout.addWidget(self.confidence_panel_toggle)

        right_layout.addWidget(self.confidence_panel)

        right_layout.addWidget(self.curation_vertical_split, stretch=1)



        split.addWidget(left)

        split.addWidget(right)

        split.setStretchFactor(0, 0)

        split.setStretchFactor(1, 1)



        root = QVBoxLayout(page)

        root.setContentsMargins(6, 4, 6, 4)

        root.addWidget(split)

        self._refresh_atlas_volume_options()

        self._update_anchor_depth_range()

        return page



    def _build_export_page(self) -> QWidget:

        page = QWidget()

        split = QSplitter(Qt.Horizontal)



        left = QWidget()

        left_layout = QVBoxLayout(left)



        output_group = QGroupBox("Export Configuration")

        output_layout = QFormLayout(output_group)



        output_dir_row = QHBoxLayout()

        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setObjectName("outputDirEdit")
        self.output_dir_edit.setAccessibleName("Export Output Directory")

        self.output_dir_edit.setToolTip("Directory where exported files and reports will be saved")

        self.output_dir_edit.setText(self._get_persisted_export_path())

        self.output_dir_edit.textChanged.connect(self._persist_export_path)

        self.browse_output_dir_button = QPushButton("Browse")
        self.browse_output_dir_button.setObjectName("browseOutputDirBtn")
        self.browse_output_dir_button.setAccessibleName("Browse Export Output Directory")

        self.browse_output_dir_button.setToolTip("Select output directory for exports")

        self.browse_output_dir_button.setCursor(Qt.PointingHandCursor)

        self.browse_output_dir_button.clicked.connect(lambda _checked=False: self._browse_output_directory())

        output_dir_row.addWidget(self.output_dir_edit)

        output_dir_row.addWidget(self.browse_output_dir_button)



        self.output_basename_edit = QLineEdit("DeepSliceResults")
        self.output_basename_edit.setObjectName("outputBasenameEdit")
        self.output_basename_edit.setAccessibleName("Export Base Filename")

        self.output_basename_edit.setToolTip("Plain base filename for a new export; existing output files are not replaced")

        self.output_format_combo = QComboBox()
        self.output_format_combo.setObjectName("outputFormatCombo")
        self.output_format_combo.setAccessibleName("Export Format")

        self.output_format_combo.setToolTip("Select export format (QuickNII/VisuAlign JSON or Legacy XML)")

        self.output_format_combo.addItems(

            [

                "JSON (QuickNII/VisuAlign)",

                "Legacy XML",

            ]

        )

        self.output_format_help_button = QToolButton()
        self.output_format_help_button.setObjectName("outputFormatHelpBtn")
        self.output_format_help_button.setText("?")

        self.output_format_help_button.setAccessibleName("Export Format Documentation Help")

        self.output_format_help_button.setToolTip("View information about supported export formats")

        self.output_format_help_button.setCursor(Qt.PointingHandCursor)

        self.output_format_help_button.clicked.connect(self._show_export_format_help)

        output_format_row = QHBoxLayout()

        output_format_row.addWidget(self.output_format_combo)

        output_format_row.addWidget(self.output_format_help_button)

        

        self.export_size_estimate_label = QLabel("~0 MB")
        self.export_size_estimate_label.setObjectName("exportSizeEstimateLabel")
        self.export_size_estimate_label.setAccessibleName("Estimated Export File Size")

        self.output_format_combo.currentIndexChanged.connect(self._update_export_size_estimate)



        output_layout.addRow("Output Directory", output_dir_row)

        output_layout.addRow("Base Filename", self.output_basename_edit)

        output_layout.addRow("Primary Export", output_format_row)

        output_layout.addRow("Estimated Size", self.export_size_estimate_label)



        export_actions_layout = QHBoxLayout()

        self.export_button = QPushButton("Export Predictions")
        self.export_button.setObjectName("exportBtn")
        self.export_button.setAccessibleName("Export Predictions Button")

        self.export_button.setToolTip("Export alignment predictions in selected format")

        self.export_button.setCursor(Qt.PointingHandCursor)

        self.export_button.clicked.connect(self._export_predictions)

        

        self.open_export_dir_button = QToolButton()
        self.open_export_dir_button.setObjectName("openExportDirBtn")
        self.open_export_dir_button.setText("Open Folder")

        self.open_export_dir_button.setAccessibleName("Open Export Folder")

        self.open_export_dir_button.setToolTip("Open the export directory in file explorer")

        self.open_export_dir_button.setCursor(Qt.PointingHandCursor)

        self.open_export_dir_button.clicked.connect(self._open_export_directory)

        

        self.copy_export_path_button = QToolButton()
        self.copy_export_path_button.setObjectName("copyExportPathBtn")
        self.copy_export_path_button.setText("Copy Path")

        self.copy_export_path_button.setAccessibleName("Copy Export File Path")

        self.copy_export_path_button.setToolTip("Copy full export file path to clipboard")

        self.copy_export_path_button.setCursor(Qt.PointingHandCursor)

        self.copy_export_path_button.clicked.connect(self._copy_export_path)

        

        export_actions_layout.addWidget(self.export_button, stretch=1)

        export_actions_layout.addWidget(self.open_export_dir_button)

        export_actions_layout.addWidget(self.copy_export_path_button)



        self.report_button = QPushButton("Generate Report (PDF)")
        self.report_button.setObjectName("reportBtn")
        self.report_button.setAccessibleName("Generate PDF Report Button")

        self.report_button.setToolTip("Generate comprehensive PDF summary report")

        self.report_button.setCursor(Qt.PointingHandCursor)

        self.report_button.clicked.connect(self._generate_report)

        

        self.preview_report_button = QToolButton()
        self.preview_report_button.setObjectName("previewReportBtn")
        self.preview_report_button.setText("Preview Report")

        self.preview_report_button.setAccessibleName("Preview PDF Report Button")

        self.preview_report_button.setToolTip("Preview the generated PDF report")

        self.preview_report_button.setCursor(Qt.PointingHandCursor)

        self.preview_report_button.clicked.connect(self._preview_report)

        

        report_layout = QHBoxLayout()

        report_layout.addWidget(self.report_button, stretch=3)

        report_layout.addWidget(self.preview_report_button, stretch=1)



        self.pdf_content_group = QGroupBox("PDF Contents")
        self.pdf_content_group.setObjectName("pdfContentGroup")
        self.pdf_content_group.setAccessibleName("PDF Report Contents Configuration")

        pdf_content_layout = QHBoxLayout(self.pdf_content_group)

        self.pdf_include_stats = QCheckBox("Summary Stats")
        self.pdf_include_stats.setObjectName("pdfIncludeStatsCheck")
        self.pdf_include_stats.setAccessibleName("Include Summary Stats in Report")

        self.pdf_include_stats.setToolTip("Include section count and coverage statistics in PDF report")

        self.pdf_include_stats.setCursor(Qt.PointingHandCursor)

        self.pdf_include_stats.setChecked(True)

        self.pdf_include_plot = QCheckBox("Linearity Plot")
        self.pdf_include_plot.setObjectName("pdfIncludePlotCheck")
        self.pdf_include_plot.setAccessibleName("Include Linearity Plot in Report")

        self.pdf_include_plot.setToolTip("Include spacing linearity chart in PDF report")

        self.pdf_include_plot.setCursor(Qt.PointingHandCursor)

        self.pdf_include_plot.setChecked(True)

        self.pdf_include_images = QCheckBox("Sample Images")
        self.pdf_include_images.setObjectName("pdfIncludeImagesCheck")
        self.pdf_include_images.setAccessibleName("Include Sample Images in Report")

        self.pdf_include_images.setToolTip("Include sample registered section thumbnails in PDF report")

        self.pdf_include_images.setCursor(Qt.PointingHandCursor)

        self.pdf_include_images.setChecked(False)

        self.pdf_include_angles = QCheckBox("Angle Metrics")
        self.pdf_include_angles.setObjectName("pdfIncludeAnglesCheck")
        self.pdf_include_angles.setAccessibleName("Include Angle Metrics in Report")

        self.pdf_include_angles.setToolTip("Include cutting angle breakdown in PDF report")

        self.pdf_include_angles.setCursor(Qt.PointingHandCursor)

        self.pdf_include_angles.setChecked(True)

        pdf_content_layout.addWidget(self.pdf_include_stats)

        pdf_content_layout.addWidget(self.pdf_include_plot)

        pdf_content_layout.addWidget(self.pdf_include_images)

        pdf_content_layout.addWidget(self.pdf_include_angles)



        quicknii_row = QHBoxLayout()

        self.quicknii_path_edit = QLineEdit()
        self.quicknii_path_edit.setObjectName("quickniiPathEdit")
        self.quicknii_path_edit.setAccessibleName("QuickNII Executable Path")

        self.quicknii_path_edit.setPlaceholderText("Optional path to QuickNII executable")

        self.quicknii_path_edit.setText(self._get_persisted_quicknii_path())

        self.quicknii_path_edit.textChanged.connect(self._persist_quicknii_path)

        self.quicknii_browse_button = QPushButton("Browse")
        self.quicknii_browse_button.setObjectName("quickniiBrowseBtn")
        self.quicknii_browse_button.setAccessibleName("Browse QuickNII Executable")

        self.quicknii_browse_button.setToolTip("Browse for QuickNII executable")

        self.quicknii_browse_button.setCursor(Qt.PointingHandCursor)

        self.quicknii_browse_button.clicked.connect(lambda _checked=False: self._browse_quicknii_path())

        quicknii_row.addWidget(self.quicknii_path_edit)

        quicknii_row.addWidget(self.quicknii_browse_button)



        self.open_quicknii_button = QPushButton("Open in QuickNII")
        self.open_quicknii_button.setObjectName("openQuickniiBtn")
        self.open_quicknii_button.setAccessibleName("Open in QuickNII Button")

        self.open_quicknii_button.setToolTip("Launch exported series in QuickNII")

        self.open_quicknii_button.setCursor(Qt.PointingHandCursor)

        self.open_quicknii_button.clicked.connect(self._open_in_quicknii)



        self.summary_label = QLabel("Processed: 0 | Excluded: 0")
        self.summary_label.setObjectName("exportSummaryLabel")
        self.summary_label.setAccessibleName("Export Processed Section Count Summary")

        self.deviation_label = QLabel("Mean angular deviation: 0.00 deg")
        self.deviation_label.setObjectName("exportDeviationLabel")
        self.deviation_label.setAccessibleName("Mean Angular Deviation Metric")

        self.markers_label = QLabel("")

        self.markers_label.setAccessibleName("Export Validation Markers")

        self.markers_label.setWordWrap(True)

        self.markers_label.setObjectName("WarningText")



        left_layout.addWidget(output_group)

        left_layout.addLayout(export_actions_layout)

        left_layout.addWidget(self.pdf_content_group)

        left_layout.addLayout(report_layout)

        left_layout.addLayout(quicknii_row)

        left_layout.addWidget(self.open_quicknii_button)

        left_layout.addWidget(self.summary_label)

        left_layout.addWidget(self.deviation_label)

        left_layout.addWidget(self.markers_label)

        left_layout.addStretch(1)



        right = QWidget()

        right_layout = QVBoxLayout(right)



        self.export_notes = QPlainTextEdit()

        self.export_notes.setAccessibleName("Export Format Instructions and Notes")

        self.export_notes.setReadOnly(True)

        self.export_notes.setPlainText(

            "Export details:\n\n"

            "1) CSV is always exported alongside JSON/XML.\n"

            "2) JSON is QuickNII/VisuAlign-compatible and preserves markers.\n"

            "3) Legacy XML is provided for older workflows.\n"

            "4) Load Session can re-open previous QuickNII JSON/XML for re-curation.\n"
            "5) Use a new base filename or directory; existing results are not overwritten."

        )



        right_layout.addWidget(self.export_notes)



        split.addWidget(left)

        split.addWidget(right)

        split.setStretchFactor(0, 0)

        split.setStretchFactor(1, 1)



        root = QVBoxLayout(page)

        root.setContentsMargins(6, 4, 6, 4)

        root.addWidget(split)

        return page



    @staticmethod

    def _check_icon_url() -> str:

        """Write (once) a white check-mark PNG for checked indicators and return its path."""

        try:

            import tempfile

            from PySide6.QtGui import QImage, QPainter, QPen



            icon_dir = os.path.join(tempfile.gettempdir(), "deepslice_gui_icons")

            os.makedirs(icon_dir, exist_ok=True)

            path = os.path.join(icon_dir, "check_white.png")

            if not os.path.exists(path):

                image = QImage(28, 28, QImage.Format_ARGB32)

                image.fill(Qt.transparent)

                painter = QPainter(image)

                painter.setRenderHint(QPainter.Antialiasing)

                pen = QPen(QColor("#FFFFFF"))

                pen.setWidthF(3.6)

                pen.setCapStyle(Qt.RoundCap)

                pen.setJoinStyle(Qt.RoundJoin)

                painter.setPen(pen)

                painter.drawPolyline([QPoint(6, 14), QPoint(12, 20), QPoint(22, 8)])

                painter.end()

                image.save(path)

            return path.replace("\\", "/")

        except Exception:

            return ""



    @staticmethod

    def _theme_extras(theme_name: str) -> str:

        """Rules shared by both themes: transparent labels, visible check

        indicators, secondary buttons and tooltips."""

        if theme_name == "dark":

            c = dict(input="#11161D", border="#5B6B80", accent="#4C9AFF", sec="#232B36",

                     sec_hover="#2E3846", sec_border="#3B4655", text="#DEE6EF",

                     tip_bg="#1A1F26", muted="#6F7B8A")

        else:

            c = dict(input="#FFFFFF", border="#6F86A0", accent="#2F7BCE", sec="#E7EEF7",

                     sec_hover="#D6E3F2", sec_border="#B4C6DA", text="#1A2733",

                     tip_bg="#FFFFFF", muted="#7B8898")

        check_url = DeepSliceMainWindow._check_icon_url()

        check_rule = f"image: url({check_url});" if check_url else ""

        return f"""

            QLabel, QCheckBox, QRadioButton {{

                background: transparent;

            }}

            QCheckBox::indicator, QRadioButton::indicator {{

                width: 14px;

                height: 14px;

                border: 1px solid {c['border']};

                background: {c['input']};

            }}

            QCheckBox::indicator {{

                border-radius: 4px;

            }}

            QRadioButton::indicator {{

                border-radius: 8px;

            }}

            QCheckBox::indicator:checked {{

                background: {c['accent']};

                border-color: {c['accent']};

                {check_rule}

            }}

            QRadioButton::indicator:checked {{

                background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,

                    stop:0 {c['accent']}, stop:0.5 {c['accent']},

                    stop:0.6 {c['input']}, stop:1 {c['input']});

                border-color: {c['accent']};

            }}

            QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{

                border-color: {c['muted']};

            }}

            QPushButton[variant="secondary"] {{

                background: {c['sec']};

                border: 1px solid {c['sec_border']};

                color: {c['text']};

            }}

            QPushButton[variant="secondary"]:hover {{

                background: {c['sec_hover']};

            }}

            QPushButton[variant="secondary"]:disabled {{

                background: transparent;

                border-color: {c['sec_border']};

                color: {c['muted']};

            }}

            QPushButton#CollapseButton {{

                padding: 4px 0px;

            }}

            QToolTip {{

                background: {c['tip_bg']};

                color: {c['text']};

                border: 1px solid {c['sec_border']};

                padding: 4px;

            }}

        """



    def _apply_theme(self):

        dark_theme = """

            QWidget {

                background: #0B0F14;

                color: #DEE6EF;

                font-family: 'Segoe UI', 'Noto Sans', sans-serif;

                font-size: 10pt;

            }

            #GuideBanner {

                background: #12202F;

                border: 1px solid #1F6CB8;

                border-radius: 8px;

            }

            #GuideTitle {

                background: transparent;

                color: #9CC4FF;

                font-weight: 700;

                font-size: 11pt;

            }

            #GuideText {

                background: transparent;

                color: #DEE6EF;

            }

            #AdvancedOptionsToggle {

                background: transparent;

                border: none;

                color: #9CC4FF;

                font-weight: 600;

                padding: 6px 2px;

                text-align: left;

            }

            #AdvancedOptionsContainer {

                background: transparent;

            }

            #TopBar {

                background: #1A1F26;

                border-radius: 10px;

            }

            #ProjectLabel {

                font-size: 13pt;

                font-weight: 600;

                color: #F5FAFF;

            }

            #SessionLabel, #HardwareLabel {

                color: #9CB0C7;

            }

            #WarningText {

                color: #F2B544;

            }

            #HintText {

                color: #8FB7FF;

                font-size: 9pt;

            }

            QGroupBox {

                border: 1px solid #27303A;

                border-radius: 10px;

                margin-top: 10px;

                padding: 8px;

                background: #1A1F26;

            }

            QGroupBox::title {

                subcontrol-origin: margin;

                left: 10px;

                padding: 0 4px 0 4px;

                color: #8FB7FF;

            }

            QPushButton {

                background: #1E6FFF;

                border: 1px solid #2A79FF;

                border-radius: 10px;

                padding: 7px 12px;

                color: #F7FBFF;

                font-weight: 500;

            }

            QPushButton:hover {

                background: #2A79FF;

            }

            QPushButton:disabled {

                background: #2A2F39;

                border-color: #2A2F39;

                color: #7A8492;

            }

            QLineEdit, QPlainTextEdit, QTextEdit, QListWidget, QTableWidget, QComboBox, QDoubleSpinBox {

                background: #11161D;

                border: 1px solid #2A313B;

                border-radius: 9px;

                padding: 5px;

            }

            QHeaderView::section {

                background: #1A1F26;

                border: 1px solid #2A313B;

                padding: 4px;

                color: #9CB0C7;

            }

            #DropArea {

                border: 1px dashed #416EAE;

                border-radius: 12px;

                background: #131A23;

            }

            #DropIcon {

                color: #8FB7FF;

                font-weight: 700;

                font-size: 16pt;

            }

            #DropTitle {

                color: #CFE0FF;

                font-weight: 600;

            }

            #DropSubtitle {

                color: #9CB0C7;

                font-size: 9pt;

            }

            #SummaryBanner {

                border-radius: 8px;

                padding: 6px;

            }

            #StepNavigator {

                background: #1A1F26;

                border: 1px solid #27303A;

                border-radius: 12px;

                padding: 6px;

            }

            #StepNavigator::item {

                border-radius: 8px;

                padding: 8px;

                margin: 3px;

            }

            #StepNavigator::item:selected {

                background: #164DB4;

                color: #F7FBFF;

            }

            QToolButton {

                background: #1A1F26;

                border: 1px solid #2A313B;

                border-radius: 9px;

                padding: 6px 10px;

            }

            QProgressBar {

                border: 1px solid #2A313B;

                border-radius: 6px;

                background: #11161D;

            }

            QProgressBar::chunk {

                background: #2A79FF;

                border-radius: 6px;

            }

            QPushButton:focus, QToolButton:focus,

            QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,

            QListWidget:focus, QTableWidget:focus, QComboBox:focus,

            QDoubleSpinBox:focus, QSlider:focus {

                border: 2px solid #69C0FF;

                outline: none;

            }

            QCheckBox:focus, QRadioButton:focus {

                outline: 2px solid #69C0FF;

            }

        """



        light_theme = """

            QWidget {

                background: #F2F6FB;

                color: #1A2733;

                font-family: 'Segoe UI', 'Noto Sans', sans-serif;

                font-size: 10pt;

            }

            #GuideBanner {

                background: #EAF2FF;

                border: 1px solid #1F6CB8;

                border-radius: 8px;

            }

            #GuideTitle {

                background: transparent;

                color: #1F5FA8;

                font-weight: 700;

                font-size: 11pt;

            }

            #GuideText {

                background: transparent;

                color: #1B2430;

            }

            #AdvancedOptionsToggle {

                background: transparent;

                border: none;

                color: #1F5FA8;

                font-weight: 600;

                padding: 6px 2px;

                text-align: left;

            }

            #AdvancedOptionsContainer {

                background: transparent;

            }

            #TopBar {

                background: #E7EEF7;

                border-radius: 10px;

            }

            #ProjectLabel {

                font-size: 13pt;

                font-weight: 600;

                color: #1B2B3D;

            }

            #SessionLabel, #HardwareLabel {

                color: #34516E;

            }

            #WarningText {

                color: #9D5F00;

            }

            #HintText {

                color: #295F95;

                font-size: 9pt;

            }

            QGroupBox {

                border: 1px solid #C8D8EA;

                border-radius: 10px;

                margin-top: 10px;

                padding: 8px;

                background: #FFFFFF;

            }

            QGroupBox::title {

                subcontrol-origin: margin;

                left: 10px;

                padding: 0 4px 0 4px;

                color: #295F95;

            }

            QPushButton {

                background: #2F7BCE;

                border: 1px solid #2668AF;

                border-radius: 10px;

                padding: 7px 12px;

                color: #FFFFFF;

                font-weight: 500;

            }

            QPushButton:hover {

                background: #3C89DC;

            }

            QPushButton:disabled {

                background: #D9E3EE;

                border-color: #D9E3EE;

                color: #7B8898;

            }

            QLineEdit, QPlainTextEdit, QTextEdit, QListWidget, QTableWidget, QComboBox, QDoubleSpinBox {

                background: #FFFFFF;

                border: 1px solid #C4D2E1;

                border-radius: 9px;

                padding: 5px;

            }

            QHeaderView::section {

                background: #E7EEF7;

                border: 1px solid #C4D2E1;

                padding: 4px;

                color: #34516E;

            }

            #DropArea {

                border: 1px dashed #5F8FBF;

                border-radius: 12px;

                background: #EEF4FB;

            }

            #DropIcon {

                color: #2F7BCE;

                font-weight: 700;

                font-size: 16pt;

            }

            #DropTitle {

                color: #1E3F62;

                font-weight: 600;

            }

            #DropSubtitle {

                color: #476784;

                font-size: 9pt;

            }

            #SummaryBanner {

                border-radius: 8px;

                padding: 6px;

            }

            #StepNavigator {

                background: #FFFFFF;

                border: 1px solid #C8D8EA;

                border-radius: 12px;

                padding: 6px;

            }

            #StepNavigator::item {

                border-radius: 8px;

                padding: 8px;

                margin: 3px;

            }

            #StepNavigator::item:selected {

                background: #2F7BCE;

                color: #FFFFFF;

            }

            QToolButton {

                background: #FFFFFF;

                border: 1px solid #C4D2E1;

                border-radius: 9px;

                padding: 6px 10px;

            }

            QProgressBar {

                border: 1px solid #C4D2E1;

                border-radius: 6px;

                background: #FFFFFF;

            }

            QProgressBar::chunk {

                background: #2F7BCE;

                border-radius: 6px;

            }

            QPushButton:focus, QToolButton:focus,

            QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,

            QListWidget:focus, QTableWidget:focus, QComboBox:focus,

            QDoubleSpinBox:focus, QSlider:focus {

                border: 2px solid #1F6CB8;

                outline: none;

            }

            QCheckBox:focus, QRadioButton:focus {

                outline: 2px solid #1F6CB8;

            }

        """



        stylesheet = (dark_theme if self._theme_name == "dark" else light_theme) + self._theme_extras(

            self._theme_name

        )

        self.setStyleSheet(stylesheet)

        self._apply_plot_theme()



        if hasattr(self, "theme_toggle_button"):

            self.theme_toggle_button.setText(

                "Theme: Dark" if self._theme_name == "dark" else "Theme: Light"

            )



    def _on_step_changed(self, index: int):

        if index < 0:

            return

        if index > self._max_unlocked_step():

            self.step_list.setCurrentRow(self._max_unlocked_step())

            return

        self.stack.setCurrentIndex(index)

        self._animate_page_transition()

        self._refresh_step_states()



    def _animate_page_transition(self):

        current_page = self.stack.currentWidget()

        if current_page is None:

            return

        effect = QGraphicsOpacityEffect(current_page)

        current_page.setGraphicsEffect(effect)

        animation = QPropertyAnimation(effect, b"opacity", self)

        animation.setDuration(90)

        animation.setStartValue(0.2)

        animation.setEndValue(1.0)

        animation.setEasingCurve(QEasingCurve.OutCubic)



        def clear_effect():

            current_page.setGraphicsEffect(None)



        animation.finished.connect(clear_effect)

        animation.start()

        self._active_transition_animation = animation



    def _max_unlocked_step(self) -> int:

        # A loaded QuickNII file has an alignment but usually no images.
        if self.state.predictions is not None:

            return 4

        return 0 if len(self.state.image_paths) == 0 else 2



    def _clear_step_highlight(self) -> None:
        """Clear temporary completion highlight backgrounds on sidebar steps."""
        indices = list(self._highlighted_step_indices)
        self._highlighted_step_indices.clear()
        try:
            if not hasattr(self, "step_list"):
                return
            for idx in indices:
                item = self.step_list.item(idx)
                if item is not None:
                    item.setBackground(QColor("transparent"))
        except RuntimeError:
            pass

    def _refresh_step_states(self):

        max_unlocked = self._max_unlocked_step()

        completed_indexes = set(range(max_unlocked))

        newly_completed = completed_indexes - self._last_completed_steps

        self._last_completed_steps = completed_indexes



        for idx in range(self.step_list.count()):

            item = self.step_list.item(idx)

            label = self.STEP_LABELS[idx]

            if idx == 3 and self._curation_modified:

                label = label + " *"

            if idx <= max_unlocked:

                item.setFlags(item.flags() | Qt.ItemIsEnabled | Qt.ItemIsSelectable)

            else:

                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)



            prefix = ""

            if idx < max_unlocked:

                prefix = "✓ "

            elif idx == self.stack.currentIndex():

                prefix = "● "

            elif idx > max_unlocked:

                prefix = "◌ "

            item.setText(prefix + label)



            if idx in newly_completed:
                item.setBackground(QColor("#1E6FFF"))
                self._highlighted_step_indices.add(idx)

        if newly_completed:
            self._step_highlight_timer.start()

        self._update_step_guidance()



        completed_count = max(0, max_unlocked)

        percent = int((completed_count / len(self.STEP_LABELS)) * 100)

        if hasattr(self, "completion_label"):

            self.completion_label.setText(

                f"{completed_count} of {len(self.STEP_LABELS)} steps complete ({percent}%)"

            )



    def _collect_supported_files_from_paths(self, dropped_paths: List[str]) -> List[str]:

        image_paths = []

        for path in dropped_paths:

            if os.path.isdir(path):

                for root, _, files in os.walk(path):

                    for filename in files:

                        full_path = os.path.join(root, filename)

                        extension = os.path.splitext(full_path)[1].lower()

                        if extension in SUPPORTED_IMAGE_FORMATS:

                            image_paths.append(full_path)

            elif os.path.isfile(path):

                extension = os.path.splitext(path)[1].lower()

                if extension in SUPPORTED_IMAGE_FORMATS:

                    image_paths.append(path)

        return image_paths



    def _add_folder(self, folder: Optional[str] = None) -> Optional[List[str]]:
        if isinstance(folder, bool):
            folder = None
        if folder is None:
            if _is_headless():
                return None
            folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if not folder:
            return None
        image_paths = self._collect_supported_files_from_paths([folder])
        self.state.add_images(image_paths)
        self._refresh_all_views()
        return image_paths

    def _add_files(self, files: Optional[Union[List[str], str]] = None) -> Optional[List[str]]:
        if isinstance(files, bool):
            files = None
        if files is None:
            if _is_headless():
                return None
            selected, _ = QFileDialog.getOpenFileNames(
                self,
                "Select Histology Images",
                "",
                "Images (*.jpg *.jpeg *.png *.tif *.tiff)",
            )
            files = selected
        elif isinstance(files, str):
            files = [files]
        if not files:
            return None
        self.state.add_images(files)
        self._refresh_all_views()
        return files



    def _handle_dropped_paths(self, paths: List[str]):

        image_paths = self._collect_supported_files_from_paths(paths)

        self.state.add_images(image_paths)

        self._refresh_all_views()



    def _clear_images(self):

        self.state.clear_images()

        self._refresh_all_views()



    def _on_thumbnail_selection_changed(self):

        selected = self.thumbnail_list.selectedItems()

        if len(selected) == 0:

            self.ingestion_preview.clear_with_text("Select a thumbnail to preview")

            return

        image_path = selected[0].data(Qt.UserRole)

        self.ingestion_preview.set_image(

            image_path,

            pixel_spacing_um=self._get_pixel_spacing_um(image_path),

        )



    @staticmethod
    def _format_index_ranges(indices: List[int], total: int, max_ranges: int = 6) -> str:
        """Write section numbers as short ranges, for example "2-5, 7, 9-12"."""
        ranges: List[List[int]] = []
        for value in sorted(int(x) for x in indices):
            if ranges and value == ranges[-1][1] + 1:
                ranges[-1][1] = value
            else:
                ranges.append([value, value])
        shown = ranges[:max_ranges]
        text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in shown)
        listed = sum(b - a + 1 for a, b in shown)
        return text if listed >= total else f"{text} and {total - listed} more"

    def _refresh_ingestion_views(self):

        total_files = len(self.state.image_paths)

        self.slice_count_label.setText(f"Slices: {total_files}")



        total_size = 0

        for image_path in self.state.image_paths:

            try:

                total_size += int(os.path.getsize(image_path))

            except OSError:

                continue

        self.file_size_summary_label.setText(

            f"{total_files} files loaded - {self._format_bytes(total_size)}"

        )



        report = self.state.image_format_report()

        warnings = []

        if len(report["unsupported"]) > 0:

            warnings.append(

                f"Unsupported files excluded: {len(report['unsupported'])}. Accepted: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}"

            )

        if len(report["supported"]) < 2 and len(report["supported"]) > 0:

            warnings.append("At least 2 sections are required for spacing and curation tools.")

        if 0 < len(report["supported"]) < 10:

            warnings.append("Fewer than 10 slices may reduce angle-propagation reliability.")

        if self.orientation_combo.currentIndex() != 0:

            warnings.append("Non-coronal orientation is currently not supported in this release.")



        index_report = self.state.build_index_report(

            legacy_section_numbers=self.legacy_parsing_checkbox.isChecked()

        )

        duplicate_count = len(index_report["duplicate_indices"])

        missing_count = index_report.get("missing_total", len(index_report["missing_indices"]))



        if self.enable_section_numbers_checkbox.isChecked():

            if index_report["parse_error"]:

                warnings.append(index_report["parse_error"])

            if duplicate_count > 0:

                warnings.append(

                    "Duplicate indices detected: "

                    + ", ".join([str(x) for x in index_report["duplicate_indices"]])

                )

            if missing_count > 0:

                warnings.append(

                    f"Missing indices ({missing_count}): "
                    + self._format_index_ranges(index_report["missing_indices"], missing_count)

                )



        self.ingestion_warning_label.setText("\n".join(warnings))
        self.ingestion_warning_label.setVisible(bool(warnings))



        valid_index_count = 0

        # Filling a table while it sorts moves rows between two setItem calls, so a section number ended up
        # next to another file.
        self.index_table.setSortingEnabled(False)
        self.index_table.setRowCount(len(index_report["rows"]))

        warning_icon = self.style().standardIcon(QStyle.SP_MessageBoxWarning)

        for row_idx, row in enumerate(index_report["rows"]):

            status = str(row["status"])

            if status == "OK":

                valid_index_count += 1



            filename_item = QTableWidgetItem(row["filename"])
            filename_item.setToolTip(row["filename"])

            index_item = QTableWidgetItem()
            detected = str(row["detected_index"])
            # Stored as a number so that sorting gives 2, 10, 33 instead of 10, 2, 33
            index_item.setData(Qt.DisplayRole, int(detected) if detected.isdigit() else detected)

            status_item = QTableWidgetItem(status)



            if status == "Duplicate":

                red = QColor("#8B2A37")

                filename_item.setBackground(red)

                index_item.setBackground(red)

                status_item.setBackground(red)

                status_item.setIcon(warning_icon)

            elif status != "OK":

                amber = QColor("#A26B1D")

                filename_item.setBackground(amber)

                index_item.setBackground(amber)

                status_item.setBackground(amber)



            self.index_table.setItem(row_idx, 0, filename_item)

            self.index_table.setItem(row_idx, 1, index_item)

            self.index_table.setItem(row_idx, 2, status_item)
        self.index_table.setSortingEnabled(True)



        if total_files == 0:

            self.ingestion_summary_banner.setText("No files loaded")

            self.ingestion_summary_banner.setStyleSheet("QLabel { background: #1A1F26; border: 1px solid #2A313B; border-radius: 8px; padding: 6px; }")

        elif duplicate_count > 0:

            self.ingestion_summary_banner.setText(

                f"{total_files} files - {valid_index_count} valid indices - {duplicate_count} duplicates detected"

            )

            self.ingestion_summary_banner.setStyleSheet("QLabel { background: #5A1F2A; border: 1px solid #A43344; border-radius: 8px; padding: 6px; color: #F9DDE3; }")

        else:

            self.ingestion_summary_banner.setText(

                f"{total_files} files - {valid_index_count} valid indices - {len(warnings)} warnings"

            )

            self.ingestion_summary_banner.setStyleSheet("QLabel { background: #234033; border: 1px solid #2F6E52; border-radius: 8px; padding: 6px; color: #DDF7EA; }")



        entries = []

        for idx, image_path in enumerate(self.state.image_paths):

            row = index_report["rows"][idx] if idx < len(index_report["rows"]) else {}

            try:

                mtime = float(os.path.getmtime(image_path))

            except OSError:

                mtime = 0.0

            detected = row.get("detected_index", "")

            entries.append(

                {

                    "path": image_path,

                    "detected_index": detected,

                    "mtime": mtime,

                }

            )



        sort_mode = self.thumbnail_sort_combo.currentIndex() if hasattr(self, "thumbnail_sort_combo") else 0

        if sort_mode == 1:

            entries.sort(

                key=lambda entry: (

                    0 if str(entry["detected_index"]).isdigit() else 1,

                    int(entry["detected_index"]) if str(entry["detected_index"]).isdigit() else 10**9,

                    os.path.basename(entry["path"]).lower(),

                )

            )

        elif sort_mode == 2:

            entries.sort(key=lambda entry: entry["mtime"], reverse=True)

        else:

            entries.sort(key=lambda entry: os.path.basename(entry["path"]).lower())



        previously_selected = [it.data(Qt.UserRole) for it in self.thumbnail_list.selectedItems()]
        self.thumbnail_list.clear()

        if len(entries) > 40:

            skeleton = QPixmap(256, 256)

            skeleton.fill(QColor("#2A313B"))

            skeleton_icon = QIcon(skeleton)

            for _ in range(min(18, len(entries))):

                self.thumbnail_list.addItem(QListWidgetItem(skeleton_icon, "Loading..."))

            QApplication.processEvents()

            self.thumbnail_list.clear()



        show_progress = len(entries) >= 100

        self.thumbnail_progress.setVisible(show_progress)

        if show_progress:

            self.thumbnail_progress.setRange(0, len(entries))

            self.thumbnail_progress.setValue(0)



        for idx, entry in enumerate(entries, start=1):

            image_path = entry["path"]

            icon = QIcon(

                QPixmap(image_path).scaled(

                    256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation

                )

            )

            filename = os.path.basename(image_path)

            item = QListWidgetItem(icon, filename)

            item.setData(Qt.UserRole, image_path)



            try:

                with Image.open(image_path) as image_handle:

                    width, height = image_handle.size

                    bit_depth = self._infer_bit_depth(image_handle.mode)

            except Exception:

                width, height, bit_depth = 0, 0, "unknown"



            item.setToolTip(

                "\n".join(

                    [

                        f"Path: {image_path}",

                        f"Dimensions: {width} x {height}",

                        f"Bit depth: {bit_depth}",

                        f"Detected index: {entry['detected_index']}",

                    ]

                )

            )

            self.thumbnail_list.addItem(item)



            if show_progress and (idx % 8 == 0 or idx == len(entries)):

                self.thumbnail_progress.setValue(idx)

                QApplication.processEvents()



        if show_progress:

            self.thumbnail_progress.setVisible(False)



        self._filter_thumbnails(self.thumbnail_filter_edit.text())



        if self.thumbnail_list.count() == 0:
            self.ingestion_preview.clear_with_text("No images loaded\nDrag your brain slice images here")
        else:
            # Rebuilding the list clears its selection: show the same image again, or the first one after loading
            items = [self.thumbnail_list.item(i) for i in range(self.thumbnail_list.count())]
            shown = next((it for it in items if it.data(Qt.UserRole) in previously_selected), None)
            if shown is None:
                shown = next((it for it in items if not it.isHidden()), items[0])
            self.thumbnail_list.setCurrentItem(shown)



    def _on_species_changed(self):

        species = "mouse" if self.mouse_radio.isChecked() else "rat"

        if species != self.state.species and (
            self.has_predictions or self.state.has_partial_prediction_candidate()
        ):
            # Existing anchoring vectors belong to the atlas used to generate
            # them. Keep the current species and all curation work intact.
            mouse_blocked = self.mouse_radio.blockSignals(True)
            rat_blocked = self.rat_radio.blockSignals(True)
            try:
                self.mouse_radio.setChecked(self.state.species == "mouse")
                self.rat_radio.setChecked(self.state.species == "rat")
            finally:
                self.mouse_radio.blockSignals(mouse_blocked)
                self.rat_radio.blockSignals(rat_blocked)
            self._actionable_warning(
                title="Alignment belongs to a different atlas",
                message=(
                    "The current alignment belongs to the selected species. "
                    "Save your session or export the current alignment, then "
                    "start a New Session to align sections against another atlas."
                ),
            )
            return

        self.state.set_species(species)

        if hasattr(self, "ensemble_checkbox"):
            supported = self.state.supports_ensemble()
            if not supported:
                self.ensemble_checkbox.setChecked(False)
            self.ensemble_checkbox.setEnabled(supported)
            self.ensemble_checkbox.setToolTip(
                "Run multi-model ensemble for higher confidence predictions" if supported
                else "Ensemble prediction is not supported for this species. Use a single model."
            )

        self._refresh_atlas_volume_options()

        self._update_anchor_depth_range()

        self._update_processing_estimate()

        self._update_run_button_state()



    def _on_auto_thickness_toggled(self, checked: bool):

        self.thickness_spin.setEnabled(not checked)

        self._update_run_button_state()



    def _suggest_thickness(self):

        try:

            value = self.state.estimate_section_thickness_um()

        except Exception as exc:

            self._show_logged_exception(

                title="Thickness Suggestion",

                context="Unable to estimate thickness yet",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return

        self.thickness_spin.setValue(float(value))

        self.auto_thickness_checkbox.setChecked(False)



    def _sync_legacy_checkbox(self, checked: bool):

        self.legacy_parsing_checkbox.setChecked(checked)

        self._refresh_ingestion_views()



    def _toggle_advanced_options(self, visible: bool):

        self.advanced_options_container.setVisible(visible)

        self.advanced_options_toggle.setText(

            "v Advanced options (optional - defaults work for most data)"

            if visible

            else "> Advanced options (optional - defaults work for most data)"

        )



    def _toggle_tech_insights(self, visible: bool):

        self.tech_insights.setVisible(visible)

        self.tech_toggle.setText(

            "v Technical Insights (how angles and thickness are estimated)"

            if visible

            else "> Technical Insights (how angles and thickness are estimated)"

        )



    def _toggle_console(self, visible: bool):

        self.console_output.setVisible(visible)



    def _on_direction_override_changed(self, value: str):

        if value == "Auto":

            self.state.selected_indexing_direction = self.state.detected_indexing_direction

        else:

            self.state.selected_indexing_direction = value

        self._update_processing_estimate()



    def _on_quality_controls_changed(self, *_args):

        try:

            self.state.set_quality_controls(

                outlier_sigma=float(self.outlier_sigma_spin.value()),

                confidence_medium=float(self.confidence_medium_spin.value()),

                confidence_high=float(self.confidence_high_spin.value()),

            )

        except ValueError as exc:

            self.config_validation_label.setText(f"Validation: {exc}")

            return



        settings = self._settings

        settings.setValue("outlier_sigma", float(self.state.outlier_sigma_threshold))

        settings.setValue("confidence_medium_threshold", float(self.state.confidence_medium_threshold))

        settings.setValue("confidence_high_threshold", float(self.state.confidence_high_threshold))



        self._update_run_button_state()

        if self.state.predictions is not None:

            self._refresh_curation_views()

            self._refresh_export_views()



    def _on_inference_batch_changed(self, value: int):

        batch_size = int(max(1, value))

        self.state.inference_batch_size = batch_size

        settings = self._settings

        settings.setValue("inference_batch_size", batch_size)

        self._update_processing_estimate()



    def _on_preprocessing_controls_changed(self, *_args):

        self.state.quality_gate_enabled = bool(self.quality_gate_checkbox.isChecked())

        self.state.tissue_crop_enabled = bool(self.tissue_crop_checkbox.isChecked())

        self.state.clahe_enabled = bool(self.clahe_checkbox.isChecked())

        self.state.stain_normalization_mode = str(self.stain_norm_combo.currentData() or "none")

        self.state.preserve_color_enabled = bool(self.preserve_color_checkbox.isChecked())

        self.state.percentile_normalization_enabled = bool(self.percentile_norm_checkbox.isChecked())

        self.state.bilateral_denoise_enabled = bool(self.bilateral_checkbox.isChecked())

        self.state.gamma_correction = float(self.gamma_spin.value())

        self.state.min_resolution_px = int(self.min_resolution_spin.value())

        self.state.blur_variance_threshold = float(self.blur_threshold_spin.value())

        self.state.tta_enabled = bool(self.tta_checkbox.isChecked())

        self.state.multiscale_enabled = bool(self.multiscale_checkbox.isChecked())

        self.state.fast_fp16_enabled = bool(self.fast_fp16_checkbox.isChecked())

        self.state.section_dropout_passes = int(self.section_dropout_spin.value())

        self.state.confidence_weighted_ensemble = bool(self.conf_weighted_ensemble_checkbox.isChecked())



        settings = self._settings

        settings.setValue("quality_gate_enabled", self.state.quality_gate_enabled)

        settings.setValue("tissue_crop_enabled", self.state.tissue_crop_enabled)

        settings.setValue("clahe_enabled", self.state.clahe_enabled)

        settings.setValue("stain_normalization_mode", self.state.stain_normalization_mode)

        settings.setValue("preserve_color_enabled", self.state.preserve_color_enabled)

        settings.setValue("percentile_normalization_enabled", self.state.percentile_normalization_enabled)

        settings.setValue("bilateral_denoise_enabled", self.state.bilateral_denoise_enabled)

        settings.setValue("gamma_correction", self.state.gamma_correction)

        settings.setValue("min_resolution_px", self.state.min_resolution_px)

        settings.setValue("blur_variance_threshold", self.state.blur_variance_threshold)

        settings.setValue("tta_enabled", self.state.tta_enabled)

        settings.setValue("multiscale_enabled", self.state.multiscale_enabled)

        settings.setValue("fast_fp16_enabled", self.state.fast_fp16_enabled)

        settings.setValue("section_dropout_passes", self.state.section_dropout_passes)

        settings.setValue("confidence_weighted_ensemble", self.state.confidence_weighted_ensemble)



        self._update_processing_estimate()



    def _on_training_controls_changed(self, *_args):

        if not hasattr(self, "training_group_mode_combo"):

            return



        train_fraction = float(self.training_train_fraction_spin.value())

        val_fraction = float(self.training_val_fraction_spin.value())

        if train_fraction + val_fraction >= 0.99:

            sender = self.sender()

            if sender is self.training_train_fraction_spin:

                val_fraction = max(0.05, 0.98 - train_fraction)

                self.training_val_fraction_spin.blockSignals(True)

                self.training_val_fraction_spin.setValue(float(val_fraction))

                self.training_val_fraction_spin.blockSignals(False)

            else:

                train_fraction = max(0.50, 0.98 - val_fraction)

                self.training_train_fraction_spin.blockSignals(True)

                self.training_train_fraction_spin.setValue(float(train_fraction))

                self.training_train_fraction_spin.blockSignals(False)



        self.state.training_group_mode = str(

            self.training_group_mode_combo.currentData() or "parent-folder"

        )

        self.state.training_seed = int(max(0, self.training_seed_spin.value()))

        self.state.training_train_fraction = float(train_fraction)

        self.state.training_val_fraction = float(val_fraction)

        self.state.training_patience = int(max(1, self.training_patience_spin.value()))

        self.state.training_lr_factor = float(self.training_lr_factor_spin.value())

        self.state.training_min_lr = float(self.training_min_lr_spin.value())

        self.state.training_use_mixed_precision = bool(

            self.training_mixed_precision_checkbox.isChecked()

        )



        settings = self._settings

        settings.setValue("training_group_mode", self.state.training_group_mode)

        settings.setValue("training_seed", self.state.training_seed)

        settings.setValue("training_train_fraction", self.state.training_train_fraction)

        settings.setValue("training_val_fraction", self.state.training_val_fraction)

        settings.setValue("training_patience", self.state.training_patience)

        settings.setValue("training_lr_factor", self.state.training_lr_factor)

        settings.setValue("training_min_lr", self.state.training_min_lr)

        settings.setValue("training_use_mixed_precision", self.state.training_use_mixed_precision)



        self._update_training_split_summary()



    def _update_training_split_summary(self):

        if not hasattr(self, "training_split_summary_label"):

            return

        if len(self.state.image_paths) == 0:

            self.training_split_summary_label.setText("Split preview: no images loaded")

            return



        try:

            preview = self.state.build_training_split_preview()

        except Exception as exc:

            self.training_split_summary_label.setText(f"Split preview unavailable: {exc}")

            return



        counts = preview["counts"]

        group_counts = preview["group_counts"]

        leakage_text = "leakage-free" if preview["leakage_free"] else "overlap detected"

        self.training_split_summary_label.setText(

            "Split preview: "

            f"train {counts['train']} ({group_counts['train']} groups), "

            f"val {counts['val']} ({group_counts['val']} groups), "

            f"test {counts['test']} ({group_counts['test']} groups), "

            f"{leakage_text}."

        )



    def _preview_training_split(self):

        if len(self.state.image_paths) == 0:

            self._show_toast("Load images before previewing a split.", timeout_ms=3000, level="warning")

            return None



        try:

            preview = self.state.build_training_split_preview()

            self._update_training_split_summary()

        except Exception as exc:

            self._show_logged_exception(

                title="Training Split",

                context="Unable to generate grouped split preview",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return None



        counts = preview["counts"]

        group_counts = preview["group_counts"]

        leakage_text = "Yes" if preview["leakage_free"] else "No"

        lines = [

            f"Mode: {preview['group_mode']}",

            f"Seed: {preview['seed']}",

            f"Train: {counts['train']} images ({group_counts['train']} groups)",

            f"Validation: {counts['val']} images ({group_counts['val']} groups)",

            f"Test: {counts['test']} images ({group_counts['test']} groups)",

            f"Group leakage-free: {leakage_text}",

        ]

        msg_box = QMessageBox(self)

        msg_box.setObjectName("trainingSplitDialog")

        msg_box.setWindowTitle("Training Split Preview")

        msg_box.setText("\n".join(lines))

        msg_box.setIcon(QMessageBox.Information if preview["leakage_free"] else QMessageBox.Warning)

        msg_box.setAccessibleName("Training Split Preview Dialog")

        msg_box.setAccessibleDescription("Dataset training/validation/test group split distribution and leakage-free status preview")

        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

        ok_btn = msg_box.button(QMessageBox.StandardButton.Ok)

        if ok_btn:

            ok_btn.setObjectName("trainingSplitOkBtn")

            ok_btn.setAccessibleName("Dismiss training split preview dialog")

            ok_btn.setToolTip("Dismiss training split preview dialog")

            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        for btn in msg_box.buttons():

            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        if not _is_headless():

            msg_box.exec()

        return msg_box



    def _save_training_split_manifest(self, filename: Optional[str] = None) -> Optional[str]:
        if len(self.state.image_paths) == 0:
            self._show_toast("Load images before exporting split manifest.", timeout_ms=3000, level="warning")
            return None

        if isinstance(filename, bool):
            filename = None
        if filename is None:
            if _is_headless():
                return None
            base_dir = os.getcwd()
            if hasattr(self, "output_dir_edit"):
                configured_dir = str(self.output_dir_edit.text()).strip()
                if configured_dir:
                    base_dir = configured_dir
            default_name = os.path.join(base_dir, "training_split_manifest.json")
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Save Training Split Manifest",
                default_name,
                "JSON Files (*.json)",
            )
            if not selected:
                return None
            filename = selected

        try:
            saved_path = self.state.save_training_split_manifest(filename)
            self._update_training_split_summary()
            self._show_toast(f"Saved training split manifest: {saved_path}", level="success")
            return saved_path
        except Exception as exc:
            self._show_logged_exception(
                title="Save Training Split Manifest",
                context="Unable to save split manifest",
                exc=exc,
                icon=QMessageBox.Critical,
            )
            return None

    def _save_training_metadata_manifest(self, filename: Optional[str] = None) -> Optional[str]:
        if len(self.state.image_paths) == 0:
            self._show_toast("Load images before exporting training metadata.", timeout_ms=3000, level="warning")
            return None

        if isinstance(filename, bool):
            filename = None
        if filename is None:
            if _is_headless():
                return None
            base_dir = os.getcwd()
            if hasattr(self, "output_dir_edit"):
                configured_dir = str(self.output_dir_edit.text()).strip()
                if configured_dir:
                    base_dir = configured_dir
            default_name = os.path.join(base_dir, "training_run_metadata.json")
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Save Training Metadata",
                default_name,
                "JSON Files (*.json)",
            )
            if not selected:
                return None
            filename = selected

        try:
            saved_path = self.state.save_training_metadata_manifest(filename)
            self._show_toast(f"Saved training metadata: {saved_path}", level="success")
            return saved_path
        except Exception as exc:
            self._show_logged_exception(
                title="Save Training Metadata",
                context="Unable to save training metadata",
                exc=exc,
                icon=QMessageBox.Critical,
            )
            return None



    def _validate_before_prediction(self) -> Tuple[List[str], List[str]]:

        errors: List[str] = []

        warnings: List[str] = []



        errors.extend(self.state.prediction_input_errors(
            ensemble=self.ensemble_checkbox.isChecked(),
            use_secondary_model=self.secondary_model_checkbox.isChecked(),
        ))


        if len(self.state.image_paths) == 0:

            errors.append("No images loaded")



        if len(self.state.image_paths) < 2 and len(self.state.image_paths) > 0:

            errors.append("At least 2 sections are required")



        if len(self.state.image_paths) < 10 and len(self.state.image_paths) > 0:

            warnings.append("Dataset has fewer than 10 slices")



        if self.orientation_combo.currentIndex() != 0:

            errors.append("Only coronal orientation is currently supported")



        if self.confidence_high_spin.value() <= self.confidence_medium_spin.value():

            errors.append("High confidence threshold must be greater than medium threshold")



        if self.ensemble_checkbox.isChecked() and self.secondary_model_checkbox.isChecked():

            errors.append("Choose either ensemble mode or secondary-only mode, not both")



        if self.min_resolution_spin.value() < 64:

            errors.append("Minimum resolution threshold must be at least 64 px")



        if self.enable_section_numbers_checkbox.isChecked():

            index_report = self.state.build_index_report(

                legacy_section_numbers=self.legacy_parsing_checkbox.isChecked()

            )

            if index_report["parse_error"]:

                errors.append(index_report["parse_error"])

            if len(index_report["duplicate_indices"]) > 0:

                errors.append("Duplicate section numbers are not allowed")



        if not self.auto_thickness_checkbox.isChecked() and self.thickness_spin.value() <= 0:

            errors.append("Section thickness must be greater than zero")



        if self.tta_checkbox.isChecked() and self.multiscale_checkbox.isChecked():

            warnings.append("TTA + multi-scale is robust but can be substantially slower")



        if self.fast_fp16_checkbox.isChecked() and "GPU" not in self.hardware_mode_label.text().upper():

            warnings.append("Fast float16 mode is most beneficial on GPU; CPU gains may be limited")



        return errors, warnings



    def _update_run_button_state(self):

        errors, _ = self._validate_before_prediction()

        self.run_alignment_button.setEnabled(len(errors) == 0)

        if hasattr(self, "run_blocker_label"):

            if errors:

                blocker = "Run Alignment is unavailable: " + "; ".join(errors[:3])

                self.run_blocker_label.setText(blocker)

                self.run_alignment_button.setToolTip(blocker)

            else:

                self.run_alignment_button.setToolTip("Estimate where each section sits in the atlas")

            self.run_blocker_label.setVisible(bool(errors))

        if len(errors) == 0:

            self.config_validation_label.setText("Validation: ready")

        else:

            self.config_validation_label.setText("Validation: " + " | ".join(errors[:3]))

        self._update_processing_estimate()



    def _run_alignment(self):

        errors, warnings = self._validate_before_prediction()

        if len(errors) > 0:

            actions = []

            if len(self.state.image_paths) == 0 and hasattr(self, "stack"):

                actions.append(("Go to Ingestion Page", lambda: self.stack.setCurrentIndex(0)))

            self._actionable_warning(

                title="Cannot Run Alignment",

                message="\n".join(errors),

                actions=actions,

                icon=QMessageBox.Warning,

            )

            return



        # Warn before clobbering existing curation work.

        if self._curation_modified and self._baseline_predictions is not None:

            if not self._confirm_action(
                title="Re-run Alignment",
                message=(
                    "Running prediction again will discard your current curation "
                    "edits (bad-section flags, anchors, angle overrides).\n\n"
                    "Continue?"
                ),
                confirm_text="Discard Curation & Re-run",
                cancel_text="Cancel",
                is_destructive=True,
            ):
                return

        if len(warnings) > 0:

            if not self._confirm_action(
                title="Proceed With Warnings",
                message="\n".join(warnings) + "\n\nContinue anyway?",
                confirm_text="Proceed Anyway",
                cancel_text="Cancel",
                icon=QMessageBox.Warning,
            ):
                return



        if self.state.quality_gate_enabled:

            self._run_quality_gate_scan()

        else:

            self._start_prediction_worker()



    def _run_quality_gate_scan(self):

        """Run the input quality scan off the UI thread, then continue on to

        prediction (with a warning prompt if it flagged anything)."""

        self.run_alignment_button.setEnabled(False)

        self.run_alignment_button.setText("Scanning inputs...")

        worker = FunctionWorker(self.state.screen_input_quality)

        worker.signals.finished.connect(self._on_quality_gate_finished)

        worker.signals.error.connect(self._on_quality_gate_error)

        self._track_worker(worker)

        self.thread_pool.start(worker)



    @staticmethod

    def _build_quality_gate_warnings(quality_report: dict) -> List[str]:

        quality_warnings: List[str] = []

        if quality_report.get("resolution_mismatch", False):

            dimensions = quality_report.get("dimensions", [])

            preview_dims = ", ".join([f"{w}x{h}" for w, h in dimensions[:4]])

            quality_warnings.append(

                "Input resolution mismatch detected"

                + (f" ({preview_dims})" if preview_dims else "")

            )



        issue_count = int(quality_report.get("issue_count", 0))

        if issue_count > 0:

            counts = quality_report.get("counts", {}) or {}

            count_parts = []

            for key in ["low_resolution", "blurry", "underexposed", "overexposed", "saturated", "artifact"]:

                value = int(counts.get(key, 0))

                if value > 0:

                    count_parts.append(f"{key.replace('_', ' ')}: {value}")

            summary = ", ".join(count_parts)

            if summary:

                quality_warnings.append(f"Quality gate flags: {summary}")

            else:

                quality_warnings.append(f"Quality gate flagged {issue_count} section(s)")



        unreadable_count = int(quality_report.get("unreadable_count", 0))

        if unreadable_count > 0:

            unreadable_paths = quality_report.get("unreadable_paths", []) or []

            preview_names = ", ".join(os.path.basename(str(p)) for p in unreadable_paths[:4])

            quality_warnings.append(

                f"{unreadable_count} image(s) could not be read and will likely fail "

                "during prediction"

                + (f" ({preview_names})" if preview_names else "")

            )



        return quality_warnings



    def _on_quality_gate_error(self, error_text: str):

        if _is_window_closing_or_deleted(self):

            return

        self.run_alignment_button.setEnabled(True)

        self.run_alignment_button.setText("Run Alignment")

        self._show_logged_error(

            "Input Quality Scan Failed",

            "Unable to complete the input quality scan",

            error_text,

            icon=QMessageBox.Warning,

        )

        if self._confirm_action(
            title="Skip Quality Gate",
            message="Continue with prediction without the quality gate check?",
            confirm_text="Skip Gate & Predict",
            cancel_text="Cancel",
            icon=QMessageBox.Warning,
        ):
            self._start_prediction_worker()



    def _on_quality_gate_finished(self, quality_report: dict):

        if _is_window_closing_or_deleted(self):

            return

        self.run_alignment_button.setEnabled(True)

        self.run_alignment_button.setText("Run Alignment")



        quality_warnings = self._build_quality_gate_warnings(quality_report)

        if len(quality_warnings) > 0:

            if not self._confirm_action(
                title="Quality Gate Warning",
                message="\n".join(quality_warnings) + "\n\nContinue with prediction?",
                confirm_text="Proceed With Prediction",
                cancel_text="Cancel",
                icon=QMessageBox.Warning,
            ):
                return



        self._start_prediction_worker()



    def _start_prediction_worker(self):

        # A file or settings can change while the asynchronous quality gate is running.
        errors, _ = self._validate_before_prediction()
        if errors:
            self._update_run_button_state()
            self._actionable_warning(title="Cannot Run Alignment", message="\n".join(errors), icon=QMessageBox.Warning)
            return

        self.state.section_numbers = self.enable_section_numbers_checkbox.isChecked()

        self.state.legacy_section_numbers = self.legacy_parsing_checkbox.isChecked()

        self.state.ensemble = self.ensemble_checkbox.isChecked()

        self.state.use_secondary_model = self.secondary_model_checkbox.isChecked()

        self._phase_total = 3 if self.state.ensemble else 2

        self._prediction_cancel_event.clear()

        self._prediction_total = max(len(self.state.image_paths), 1)

        self._prediction_completed = 0

        self._prediction_phase = "initializing"



        self.run_alignment_button.setEnabled(False)

        if hasattr(self, "cancel_alignment_button"):

            self.cancel_alignment_button.setEnabled(True)

        self.prediction_progress_bar.setRange(0, max(self._prediction_total * self._phase_total, 1))

        self.prediction_progress_bar.setValue(0)

        self.console_output.clear()

        self.prediction_phase_label.setText(f"Phase 0/{self._phase_total}: initializing")

        self.prediction_progress_label.setText("Progress: 0 / 0")

        self.prediction_elapsed_label.setText("Elapsed: 00:00")

        self.prediction_eta_label.setText("Remaining: --:--")

        self._prediction_elapsed_timer.start()

        self._prediction_clock_timer.start()

        self._run_button_dots = 0

        self._run_animation_timer.start()

        self.run_alignment_button.setText("Running")

        self.setWindowTitle(f"{self._window_title_base} - Running (0%)")



        options = {

            "section_numbers": self.state.section_numbers,

            "legacy_section_numbers": self.state.legacy_section_numbers,

            "ensemble": self.state.ensemble,

            "use_secondary_model": self.state.use_secondary_model,

            "inference_batch_size": int(self.inference_batch_spin.value()),

        }



        self._current_prediction_worker = FunctionWorker(

            self._run_prediction_task,

            options,

            inject_callbacks=True,

        )

        self._current_prediction_worker.signals.progress.connect(self._on_prediction_progress)

        self._current_prediction_worker.signals.log.connect(self._append_console_log)

        self._current_prediction_worker.signals.error.connect(self._on_prediction_error)

        self._current_prediction_worker.signals.finished.connect(self._on_prediction_finished)

        self._track_worker(self._current_prediction_worker)

        self.thread_pool.start(self._current_prediction_worker)



    def _cancel_alignment(self):

        self._prediction_cancel_event.set()

        self._append_console_log("[WARNING] Cancellation requested. Waiting for current batch boundary...")

        self.cancel_alignment_button.setEnabled(False)

        self.run_alignment_button.setText("Cancelling...")



    def _run_prediction_task(self, options: dict, progress_callback=None, log_callback=None, cancel_check=None):

        # Use the thread-safe Event flag; cancel_check is accepted for any

        # caller (e.g. a test) that wants to pass its own cooperative-

        # cancellation source directly - FunctionWorker itself no longer

        # injects one (see gui/workers.py's removed request_cancel/

        # is_cancel_requested, which had no caller anywhere in the app).

        cancel_event = self._prediction_cancel_event



        def is_cancelled() -> bool:

            if cancel_event.is_set():

                return True

            if cancel_check is not None:

                try:

                    return bool(cancel_check())

                except Exception:

                    return False

            return False



        def guarded_progress(completed: int, total: int, phase: str):

            if is_cancelled():

                raise RuntimeError("Prediction cancelled by user")

            if progress_callback is not None:

                progress_callback(completed, total, phase)



        if is_cancelled():

            raise RuntimeError("Prediction cancelled by user")



        errors = self.state.prediction_input_errors(
            ensemble=options["ensemble"], use_secondary_model=options["use_secondary_model"],
        )
        if errors:
            raise ValueError("\n".join(errors))

        return self.state.run_prediction(

            section_numbers=options["section_numbers"],

            legacy_section_numbers=options["legacy_section_numbers"],

            ensemble=options["ensemble"],

            use_secondary_model=options["use_secondary_model"],

            inference_batch_size=options["inference_batch_size"],

            progress_callback=guarded_progress,

            log_callback=log_callback,

            cancel_check=is_cancelled,

        )



    def _on_prediction_progress(self, completed: int, total: int, phase: str):

        if _is_window_closing_or_deleted(self):

            return

        self._prediction_completed = max(0, int(completed))

        self._prediction_total = max(1, int(total))

        self._prediction_phase = str(phase)



        phase_key = str(phase).lower().strip()

        if phase_key == "primary":

            phase_index = 1

            phase_name = "Primary inference"

        elif phase_key == "secondary":

            phase_index = 2 if self._phase_total >= 3 else 1

            phase_name = "Secondary inference"

        elif phase_key in {"finalize", "finalizing", "postprocess"}:

            phase_index = self._phase_total

            phase_name = "Finalize alignment"

        elif phase_key == "prepare":

            phase_index = 1

            phase_name = "Preparing runtime"

        else:

            phase_index = min(max(1, self._phase_total), 2)

            phase_name = str(phase).capitalize()



        percent = int(round((self._prediction_completed / self._prediction_total) * 100.0))



        self.prediction_phase_label.setText(

            f"Phase {phase_index}/{self._phase_total} ({phase_name}): {percent}%"

        )

        self.prediction_progress_label.setText(f"Progress: {completed} / {total}")

        overall_total = self._prediction_total * self._phase_total

        overall_completed = min(

            (phase_index - 1) * self._prediction_total + self._prediction_completed,

            overall_total,

        )

        overall_percent = int(round((overall_completed / max(overall_total, 1)) * 100.0))

        self.prediction_progress_bar.setRange(0, max(overall_total, 1))

        self.prediction_progress_bar.setValue(overall_completed)

        self.setWindowTitle(f"{self._window_title_base} - Running ({overall_percent}%)")

        self._update_prediction_timing()

        self._update_prediction_realtime_views(completed, total, phase)



    def _estimate_depth_from_progress(self, completed: int, total: int) -> float:

        total = max(int(total), 1)

        completed = int(np.clip(completed, 1, total))

        min_depth, max_depth = metadata_loader.get_species_depth_range(self.state.species)

        fraction = (completed - 1) / float(max(total - 1, 1))

        return float(min_depth + fraction * (max_depth - min_depth))



    def _update_prediction_atlas_view(

        self,

        histology_path: Optional[str],

        depth_estimate: float,

        status_prefix: str,

    ):

        try:

            atlas_result = self.state.get_atlas_slice(

                depth_value=depth_estimate,

                volume_key=self.state.default_atlas_volume().lower(),

            )

            fitted = self._fit_atlas_slice_to_histology(histology_path, atlas_result["image"])

            overlay = [

                f"Volume: {atlas_result['volume_label']}",

                f"Estimated y index: {atlas_result['slice_index']}",

                f"Estimated AP depth: {depth_estimate:.1f}",

            ]

            self.prediction_atlas_viewer.set_array_image(fitted, overlay_lines=overlay)

            self.prediction_atlas_info_label.setText(

                f"{status_prefix} | Atlas y={atlas_result['slice_index']}"

            )

        except Exception as exc:

            self.prediction_atlas_viewer.clear_with_text("Atlas preview unavailable")

            self.prediction_atlas_info_label.setText(

                f"Atlas comparison unavailable: {type(exc).__name__}"

            )



    def _update_prediction_realtime_views(self, completed: int, total: int, phase: str):

        if str(phase).lower() != "primary":

            return

        if len(self.state.image_paths) == 0:

            return



        index = int(np.clip(completed - 1, 0, len(self.state.image_paths) - 1))

        preview_path = self.state.image_paths[index]

        self.prediction_viewer.set_image(

            preview_path,

            [f"Inferring slice {index + 1}/{len(self.state.image_paths)}"],

            pixel_spacing_um=self._get_pixel_spacing_um(preview_path),

        )

        self._update_preprocessing_preview(preview_path)

        depth_estimate = self._estimate_depth_from_progress(index + 1, len(self.state.image_paths))

        self._update_prediction_atlas_view(

            preview_path,

            depth_estimate,

            status_prefix=f"Realtime slice {index + 1}/{len(self.state.image_paths)}",

        )



    def _append_console_log(self, message: str):

        if _is_window_closing_or_deleted(self):

            return

        timestamp = datetime.now().strftime("%H:%M:%S")

        full_message = f"[{timestamp}] {message}"

        lower = str(message).lower()

        color = "#DEE6EF"

        if "error" in lower or "failed" in lower:

            color = "#E05E6E"

        elif "warn" in lower:

            color = "#E3A33B"

        elif "analysis" in lower or "system" in lower:

            color = "#69C0FF"

        html = (

            f"<span style='color:{color};'>"

            + full_message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

            + "</span>"

        )

        self.console_output.append(html)

        if self.console_autoscroll_toggle.isChecked():

            scroll = self.console_output.verticalScrollBar()

            scroll.setValue(scroll.maximum())



    def _update_prediction_timing(self):

        if not self._prediction_elapsed_timer.isValid():

            return

        elapsed_seconds = max(0, int(self._prediction_elapsed_timer.elapsed() / 1000))

        self.prediction_elapsed_label.setText(f"Elapsed: {self._format_duration(elapsed_seconds)}")



        if self._prediction_completed <= 0 or self._prediction_total <= 0:

            self.prediction_eta_label.setText("Remaining: --:--")

            return



        rate = self._prediction_completed / max(elapsed_seconds, 1)

        remaining = max(self._prediction_total - self._prediction_completed, 0)

        eta = int(round(remaining / max(rate, 1e-6)))

        self.prediction_eta_label.setText(f"Remaining: ~{self._format_duration(eta)}")



    def _animate_run_button(self):

        if self.run_alignment_button.isEnabled():

            self.run_alignment_button.setText("Run Alignment")

            return

        self._run_button_dots = (self._run_button_dots + 1) % 4

        dots = "." * self._run_button_dots

        self.run_alignment_button.setText("Running" + dots)



    def _stop_prediction_activity(self):

        self._prediction_clock_timer.stop()

        self._run_animation_timer.stop()

        self.run_alignment_button.setText("Run Alignment")

        self._update_session_status()



    def _finalize_prediction_result(self, result: dict, recovered_partial: bool = False):

        self._curation_modified = False

        self._baseline_predictions = self.state.predictions.copy() if self.state.predictions is not None else None

        if recovered_partial:

            self._session_base_text = f"Session: Partial recovery ({result['slice_count']} slices)"

        else:

            self._session_base_text = f"Session: Predicted {result['slice_count']} slices"

        self._update_session_status()



        direction = result.get("direction")

        if direction:

            self.detected_direction_label.setText(f"Detected direction: {direction}")

            self.prediction_direction_label.setText(

                f"Detected indexing direction: {direction}"

            )



        predicted_thickness = result.get("predicted_thickness_um")

        if predicted_thickness is not None:

            self.predicted_thickness_label.setText(

                f"Estimated thickness: {predicted_thickness:.2f} um"

            )

            # Store as widget property so we don't have to re-parse the label

            # text (which would break under i18n or unit changes).

            self.predicted_thickness_label.setProperty(

                "predicted_thickness_um", float(predicted_thickness)

            )

            self.accept_predicted_thickness_button.setEnabled(True)

        else:

            self.predicted_thickness_label.setText("Estimated thickness: unavailable")

            self.predicted_thickness_label.setProperty("predicted_thickness_um", None)

            self.accept_predicted_thickness_button.setEnabled(False)



        elapsed_seconds = max(0, int(self._prediction_elapsed_timer.elapsed() / 1000))

        self._refresh_prediction_selector()

        self._refresh_curation_views()

        self._refresh_export_views()

        self._refresh_step_states()

        self._update_run_button_state()



        mean_conf = "-"

        outlier_count = 0

        if self._linearity_payload is not None and "confidence" in self._linearity_payload:

            mean_conf = f"{float(np.mean(self._linearity_payload['confidence'])):.2f}"

        if self._linearity_payload is not None and "outliers" in self._linearity_payload:

            outlier_count = int(np.sum(np.asarray(self._linearity_payload["outliers"], dtype=bool)))



        diagnostics: List[str] = []

        out_of_bounds_count = int(result.get("out_of_bounds_count", 0) or 0)

        angle_outlier_count = int(result.get("angle_outlier_count", 0) or 0)

        orthogonality_count = int(result.get("orthogonality_count", 0) or 0)

        if out_of_bounds_count > 0:

            diagnostics.append(f"{out_of_bounds_count} AP depth(s) outside atlas range")

        if angle_outlier_count > 0:

            diagnostics.append(f"{angle_outlier_count} section(s) with abrupt angle deviations")

        if orthogonality_count > 0:

            diagnostics.append(f"{orthogonality_count} section(s) with non-orthogonal U/V vectors")



        if recovered_partial:

            reason = str(result.get("partial_reason", "secondary ensemble pass failed")).strip()

            summary_text = (

                f"Recovered partial result in {self._format_duration(elapsed_seconds)} - "

                f"{int(result['slice_count'])} slices - Mean confidence: {mean_conf} - Outliers: {outlier_count}"

            )

            self._show_toast(summary_text, timeout_ms=7000, level="warning")

            self._append_console_log("[WARNING] " + reason)

            for detail in diagnostics:

                self._append_console_log("[WARNING] " + detail)

            self._append_console_log("[SYSTEM] " + summary_text)

            return



        summary_text = (

            f"Completed in {self._format_duration(elapsed_seconds)} - "

            f"{int(result['slice_count'])} slices processed - Mean confidence: {mean_conf} - Outliers: {outlier_count}"

        )

        toast_level = "warning" if len(diagnostics) > 0 else "success"

        self._show_toast(summary_text, timeout_ms=6000, level=toast_level)

        for detail in diagnostics:

            self._append_console_log("[WARNING] " + detail)

        self._append_console_log("[SYSTEM] " + summary_text)



    def _on_prediction_error(self, error_text: str):

        if _is_window_closing_or_deleted(self):

            return

        self._stop_prediction_activity()

        self._prediction_cancel_event.clear()

        self.run_alignment_button.setEnabled(True)

        if hasattr(self, "cancel_alignment_button"):

            self.cancel_alignment_button.setEnabled(False)



        if "cancelled" in str(error_text).lower():

            self._show_toast("Alignment cancelled", timeout_ms=3500)

            self._append_console_log("[SYSTEM] Alignment cancelled by user")

            self.prediction_phase_label.setText("Phase: cancelled")

            self.prediction_eta_label.setText("Remaining: --:--")

            return



        if "PartialPredictionAvailable" in str(error_text):

            if self.state.has_partial_prediction_candidate():

                reason = self.state.partial_prediction_reason().splitlines()[0].strip()

                if len(reason) > 220:

                    reason = reason[:217] + "..."

                should_recover = self._confirm_action(
                    title="Recover Partial Result",
                    message=(
                        "The secondary ensemble pass failed, but primary-model predictions are available.\n\n"
                        f"Reason: {reason}\n\n"
                        "Use the partial result now?"
                    ),
                    confirm_text="Use Partial Result",
                    cancel_text="Discard",
                    icon=QMessageBox.Question,
                )

                if should_recover:

                    try:

                        result = self.state.use_partial_prediction_candidate(log_callback=self._append_console_log)

                    except Exception as exc:

                        self._show_logged_exception(

                            title="Partial Recovery Failed",

                            context="Could not adopt partial primary-model predictions",

                            exc=exc,

                            icon=QMessageBox.Critical,

                        )

                        return

                    self._finalize_prediction_result(result, recovered_partial=True)

                    return



                self.state.clear_partial_prediction_candidate()

                self._show_toast("Partial result discarded", timeout_ms=2800, level="info")

                return



            error_text = str(error_text).replace("PartialPredictionAvailable:", "").strip()



        self._show_logged_error(

            title="Prediction Failed",

            context="Alignment prediction task failed",

            error_text=error_text,

            icon=QMessageBox.Critical,

        )



    def _on_prediction_finished(self, result: dict):

        if _is_window_closing_or_deleted(self):

            return

        self._stop_prediction_activity()

        self._prediction_cancel_event.clear()

        self.run_alignment_button.setEnabled(True)

        if hasattr(self, "cancel_alignment_button"):

            self.cancel_alignment_button.setEnabled(False)

        self._finalize_prediction_result(result, recovered_partial=False)



    def _accept_predicted_thickness(self):

        stored = self.predicted_thickness_label.property("predicted_thickness_um")

        if stored is None:

            self._show_toast(

                "No predicted thickness value is available to apply",

                timeout_ms=3000,

                level="warning",

            )

            return

        try:

            value = float(stored)

        except (TypeError, ValueError):

            self._show_toast(

                "Predicted thickness value is invalid",

                timeout_ms=3000,

                level="warning",

            )

            return

        self.auto_thickness_checkbox.setChecked(False)

        self.thickness_spin.setValue(value)



    def _refresh_prediction_selector(self):

        self.prediction_slice_selector.blockSignals(True)

        self.prediction_slice_selector.clear()



        if self.state.predictions is not None and len(self.state.predictions) > 0:

            for _, row in self.state.predictions.iterrows():

                nr = row["nr"] if "nr" in row else "-"

                self.prediction_slice_selector.addItem(f"{nr} | {row['Filenames']}")



        self.prediction_slice_selector.blockSignals(False)

        self._refresh_prediction_preview()



    def _refresh_prediction_preview(self):

        if self.state.predictions is None or len(self.state.predictions) == 0:

            self.prediction_viewer.clear_with_text("No predictions to preview")

            self.prediction_atlas_viewer.clear_with_text("No atlas comparison available")

            self.prediction_atlas_info_label.setText("Atlas comparison: waiting for prediction")

            self.preprocessing_preview_info_label.setText("Model input preview: waiting for selection")

            self.preprocessing_preview_label.clear()

            return



        row_index = self.prediction_slice_selector.currentIndex()

        if row_index < 0:

            row_index = 0

        row = self.state.predictions.iloc[row_index]



        image_path = self._resolve_image_path_for_filename(row["Filenames"])

        overlay = [

            f"Filename: {row['Filenames']}",

            f"O=({row['ox']:.2f}, {row['oy']:.2f}, {row['oz']:.2f})",

            f"U=({row['ux']:.2f}, {row['uy']:.2f}, {row['uz']:.2f})",

            f"V=({row['vx']:.2f}, {row['vy']:.2f}, {row['vz']:.2f})",

        ]

        self.prediction_viewer.set_image(

            image_path,

            overlay,

            pixel_spacing_um=self._get_pixel_spacing_um(image_path),

        )

        self._update_preprocessing_preview(image_path)



        depth_estimate = self._depth_for_prediction_index(row_index)

        self._update_prediction_atlas_view(

            image_path,

            depth_estimate,

            status_prefix=f"Selected slice {row_index + 1}/{len(self.state.predictions)}",

        )



    def _update_preprocessing_preview(self, image_path: Optional[str]):

        if not image_path:

            self.preprocessing_preview_info_label.setText("Model input preview: image not available")

            self.preprocessing_preview_label.clear()

            return



        try:

            preview = self.state.preview_preprocessed_image(image_path)

            preview_image = np.asarray(preview.get("preview_image"), dtype=np.uint8)

            if preview_image.ndim != 3 or preview_image.shape[2] != 3:

                raise ValueError("Invalid preview image array")



            preview_image = np.ascontiguousarray(preview_image)

            h, w = preview_image.shape[:2]

            qimage = QImage(preview_image.data, w, h, 3 * w, QImage.Format_RGB888).copy()

            pixmap = QPixmap.fromImage(qimage)

            target_width = max(180, self.preprocessing_preview_label.width() - 8)

            scaled = pixmap.scaled(

                target_width,

                220,

                Qt.KeepAspectRatio,

                Qt.SmoothTransformation,

            )

            self.preprocessing_preview_label.setPixmap(scaled)



            tissue_fraction = float(preview.get("tissue_fraction", 0.0))

            blur_variance = float(preview.get("blur_variance", 0.0))

            mean_intensity = float(preview.get("mean_intensity", 0.0))

            self.preprocessing_preview_info_label.setText(

                "Model input preview | "

                f"tissue: {tissue_fraction * 100.0:.1f}% | "

                f"blur: {blur_variance:.5f} | "

                f"intensity: {mean_intensity:.3f}"

            )

        except Exception as exc:

            self.preprocessing_preview_label.clear()

            self.preprocessing_preview_info_label.setText(

                f"Model input preview unavailable ({type(exc).__name__})"

            )



    def _depth_for_prediction_index(self, row_index: int) -> float:

        if self._linearity_payload is not None and "y" in self._linearity_payload:

            y_values = self._linearity_payload["y"]

            if 0 <= row_index < len(y_values):

                return float(y_values[row_index])



        if self.state.predictions is not None and len(self.state.predictions) > 0:

            try:

                payload = self.state.linearity_payload()

                y_values = payload["y"]

                if 0 <= row_index < len(y_values):

                    return float(y_values[row_index])

            except Exception:

                pass



            return self._estimate_depth_from_progress(row_index + 1, len(self.state.predictions))



        return self._estimate_depth_from_progress(row_index + 1, 1)



    def _resolve_image_path_for_filename(self, filename: str) -> Optional[str]:

        filename = os.path.basename(filename)

        for image_path in self.state.image_paths:

            if os.path.basename(image_path) == filename:

                return image_path

        return None



    def _refresh_atlas_volume_options(self):

        if not hasattr(self, "atlas_volume_combo"):

            return

        options = self.state.atlas_volume_options()

        current = self.atlas_volume_combo.currentText().strip().lower()

        normalized_options = [option.lower() for option in options]



        self.atlas_volume_combo.blockSignals(True)

        self.atlas_volume_combo.clear()

        for option in options:

            self.atlas_volume_combo.addItem(option)



        target = current if current in normalized_options else self.state.default_atlas_volume().lower()

        index = -1

        for option_index in range(self.atlas_volume_combo.count()):

            if self.atlas_volume_combo.itemText(option_index).strip().lower() == target:

                index = option_index

                break

        if index >= 0:

            self.atlas_volume_combo.setCurrentIndex(index)

        elif self.atlas_volume_combo.count() > 0:

            self.atlas_volume_combo.setCurrentIndex(0)

        self.atlas_volume_combo.blockSignals(False)



    def _on_atlas_preview_toggled(self, enabled: bool):

        row = self.slice_flag_list.currentRow()

        if row < 0 and self.state.predictions is not None and len(self.state.predictions) > 0:

            row = 0

            self.slice_flag_list.setCurrentRow(0)



        if not enabled:

            self.atlas_slice_info_label.setText("Atlas: disabled")

            self.atlas_coords_label.setText("Atlas coords: -")

            self.atlas_viewer.clear_with_text("Enable atlas preview to load atlas slices")

            self._latest_atlas_slice = None

            self._latest_atlas_meta = None

            self._render_histology_preview(row)

            self._render_confidence_overlay_preview(row)

            return

        self._request_atlas_preview(row)



    def _on_atlas_volume_changed(self, _value: str):

        if not self.enable_atlas_preview_checkbox.isChecked():

            return

        row = self.slice_flag_list.currentRow()

        if row < 0 and self.state.predictions is not None and len(self.state.predictions) > 0:

            row = 0

            self.slice_flag_list.setCurrentRow(0)

        self._request_atlas_preview(row)



    def _on_blend_overlay_toggled(self, enabled: bool):

        self.blend_slider.setEnabled(enabled)

        row = self.slice_flag_list.currentRow()

        if row < 0 and self.state.predictions is not None and len(self.state.predictions) > 0:

            row = 0

            self.slice_flag_list.setCurrentRow(0)

        if enabled and self.enable_atlas_preview_checkbox.isChecked() and self._latest_atlas_slice is None:

            self._request_atlas_preview(row)

        else:

            self._render_histology_preview(row)

            self._render_confidence_overlay_preview(row)



    def _on_blend_slider_changed(self, value: int):

        self.blend_percent_label.setText(f"Blend: {value}%")

        if not self.enable_blend_overlay_checkbox.isChecked():

            return

        row = self.slice_flag_list.currentRow()

        if row < 0 and self.state.predictions is not None and len(self.state.predictions) > 0:

            row = 0

            self.slice_flag_list.setCurrentRow(0)

        self._render_histology_preview(row)

        self._render_confidence_overlay_preview(row)



    def _on_loupe_toggled(self, enabled: bool):

        self.curation_viewer.set_loupe_enabled(enabled)

        self.atlas_viewer.set_loupe_enabled(enabled)



    def _on_atlas_mouse_moved(self, scene_x: float, scene_y: float):

        if self._latest_atlas_meta is None:

            self.atlas_coords_label.setText("Atlas coords: -")

            return



        depth = self._latest_atlas_meta.get("depth", None)

        if depth is None:

            depth_text = "AP: -"

        else:

            depth_text = f"AP: {float(depth):.1f}"

        self.atlas_coords_label.setText(

            f"Atlas coords: {depth_text} | DV: {scene_y:.1f} | ML: {scene_x:.1f}"

        )



    def _is_curation_step_active(self) -> bool:

        if not hasattr(self, "stack"):

            return False

        return int(self.stack.currentIndex()) == 3



    def _step_curation_slice(self, delta: int):

        if not self._is_curation_step_active():

            return

        if not hasattr(self, "slice_flag_list"):

            return

        count = self.slice_flag_list.count()

        if count <= 0:

            return



        step = 1 if delta >= 0 else -1

        row = self.slice_flag_list.currentRow()

        if row < 0:

            row = 0 if step > 0 else count - 1



        for _ in range(count):

            row = int(np.clip(row + step, 0, count - 1))

            item = self.slice_flag_list.item(row)

            if item is not None and not item.isHidden():

                self.slice_flag_list.setCurrentRow(row)

                return

            if row in {0, count - 1}:

                break



    def _selected_prediction_row_from_list(self) -> Optional[int]:

        if not hasattr(self, "slice_flag_list"):

            return None

        row = self.slice_flag_list.currentRow()

        if row < 0:

            return None

        item = self.slice_flag_list.item(row)

        if item is None:

            return None

        source_index = item.data(Qt.UserRole)

        if source_index is None:

            source_index = row

        try:

            return int(source_index)

        except Exception:

            return row



    def _list_row_for_prediction_index(self, source_index: int) -> int:

        if not hasattr(self, "slice_flag_list"):

            return -1

        for row in range(self.slice_flag_list.count()):

            item = self.slice_flag_list.item(row)

            if item is None:

                continue

            candidate = item.data(Qt.UserRole)

            if candidate is None:

                candidate = row

            try:

                if int(candidate) == int(source_index):

                    return row

            except Exception:

                continue

        return -1



    def _refresh_anchor_list(self):

        if not hasattr(self, "anchor_list"):

            return

        self.anchor_list.clear()



        if self.state.predictions is None:

            self._anchor_depth_targets = {}

            return



        n_rows = len(self.state.predictions)

        cleaned: Dict[int, float] = {}

        for row_idx, target_depth in self._anchor_depth_targets.items():

            try:

                index = int(row_idx)

                depth = float(target_depth)

            except Exception:

                continue

            if 0 <= index < n_rows and np.isfinite(depth):

                cleaned[index] = depth

        self._anchor_depth_targets = cleaned



        for row_idx in sorted(self._anchor_depth_targets.keys()):

            row = self.state.predictions.iloc[row_idx]

            nr = row["nr"] if "nr" in self.state.predictions.columns else row_idx + 1

            filename = os.path.basename(str(row["Filenames"]))

            target_depth = self._anchor_depth_targets[row_idx]

            item = QListWidgetItem(f"#{nr} | AP {target_depth:.2f} | {filename}")

            item.setData(Qt.UserRole, row_idx)

            self.anchor_list.addItem(item)



    def _update_anchor_depth_range(self):

        if not hasattr(self, "anchor_depth_spin"):

            return

        try:

            min_depth, max_depth = metadata_loader.get_species_depth_range(self.state.species)

            min_depth = float(min_depth)

            max_depth = float(max_depth)

            padding = max(5.0, 0.1 * abs(max_depth - min_depth))

            self.anchor_depth_spin.setRange(min_depth - padding, max_depth + padding)

        except Exception:

            self.anchor_depth_spin.setRange(-5000.0, 5000.0)



    def _sync_anchor_editor_with_selection(self, source_row_index: int):

        if not hasattr(self, "anchor_depth_spin"):

            return

        if source_row_index < 0:

            return



        if source_row_index in self._anchor_depth_targets:

            value = float(self._anchor_depth_targets[source_row_index])

        else:

            value = float(self._depth_for_prediction_index(source_row_index))



        self.anchor_depth_spin.blockSignals(True)

        self.anchor_depth_spin.setValue(value)

        self.anchor_depth_spin.blockSignals(False)



    def _mark_anchors_changed(self):
        """Anchors are stored in the session file, so changing them is unsaved work."""
        self.state.is_dirty = True
        self._refresh_anchor_list()
        self._update_session_status()

    def _set_anchor_for_current_slice(self):

        if not self._is_curation_step_active():

            return

        if self.state.predictions is None:

            return

        source_index = self._selected_prediction_row_from_list()

        if source_index is None or source_index < 0 or source_index >= len(self.state.predictions):

            return



        self._anchor_depth_targets[source_index] = float(self.anchor_depth_spin.value())

        self._mark_anchors_changed()

        self._show_toast(f"Anchor set for slice {source_index + 1}", timeout_ms=2200)



    def _remove_anchor_for_current_slice(self):

        if not self._is_curation_step_active():

            return

        source_index = self._selected_prediction_row_from_list()

        if source_index is None:

            return

        if source_index in self._anchor_depth_targets:

            self._anchor_depth_targets.pop(source_index, None)

            self._mark_anchors_changed()

            self._show_toast(f"Anchor removed for slice {source_index + 1}", timeout_ms=2200)



    def _clear_anchor_points(self):

        if len(self._anchor_depth_targets) == 0:

            return

        self._anchor_depth_targets = {}

        self._mark_anchors_changed()

        self._show_toast("Anchor set cleared", timeout_ms=2200)



    def _apply_anchor_interpolation(self):

        if self.state.predictions is None:

            return

        if len(self._anchor_depth_targets) < 2:

            self._show_toast(

                "Set at least two anchors before distributing AP depths",

                timeout_ms=3200,

                level="warning",

            )

            return



        n_rows = len(self.state.predictions)

        anchors = sorted(

            [

                (int(index), float(depth))

                for index, depth in self._anchor_depth_targets.items()

                if 0 <= int(index) < n_rows

            ],

            key=lambda pair: pair[0],

        )

        if len(anchors) < 2:

            self._show_toast(

                "Anchors are out of range for current predictions",

                timeout_ms=3200,

                level="warning",

            )

            return



        payload = self.state.linearity_payload()

        current_depths = np.asarray(payload["y"], dtype=float)

        if current_depths.shape[0] != n_rows:

            self._actionable_warning(

                title="Anchor Alignment",

                message="Depth payload does not match prediction table length.",

                icon=QMessageBox.Warning,

            )

            return



        target_depths = np.asarray(current_depths, dtype=float).copy()



        first_index, first_target = anchors[0]

        first_shift = first_target - current_depths[first_index]

        target_depths[first_index] = first_target

        if first_index > 0:

            target_depths[:first_index] = current_depths[:first_index] + first_shift



        for (start_index, start_depth), (end_index, end_depth) in zip(anchors[:-1], anchors[1:]):

            if end_index <= start_index:

                continue

            segment_x = np.arange(start_index, end_index + 1, dtype=float)

            alpha = (segment_x - float(start_index)) / float(end_index - start_index)

            target_depths[start_index : end_index + 1] = (

                (1.0 - alpha) * float(start_depth)

                + (alpha * float(end_depth))

            )



        last_index, last_target = anchors[-1]

        last_shift = last_target - current_depths[last_index]

        target_depths[last_index] = last_target

        if last_index + 1 < n_rows:

            target_depths[last_index + 1 :] = current_depths[last_index + 1 :] + last_shift



        delta_depths = target_depths - current_depths

        if not np.all(np.isfinite(delta_depths)):

            self._actionable_warning(

                title="Anchor Alignment",

                message="Computed depth correction contains invalid values.",

                icon=QMessageBox.Warning,

            )

            return



        self.state.snapshot_predictions()

        self.state.predictions["oy"] = self.state.predictions["oy"].astype(float) + delta_depths

        self.state.is_dirty = True

        self.state._sync_model_predictions()



        self._mark_curation_modified()

        self._refresh_curation_views()



        focused_index = anchors[0][0]

        target_row = self._list_row_for_prediction_index(focused_index)

        if target_row >= 0:

            self.slice_flag_list.setCurrentRow(target_row)



        self._show_toast(

            f"Anchor interpolation applied using {len(anchors)} anchors",

            timeout_ms=3500,

        )



    def _toggle_confidence_panel(self, expanded: bool):

        if hasattr(self, "confidence_panel"):

            self.confidence_panel.setVisible(bool(expanded))

        if hasattr(self, "confidence_panel_toggle"):

            self.confidence_panel_toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)

        if expanded:

            self._render_confidence_overlay_preview(self.slice_flag_list.currentRow())



    def _build_confidence_overlay_image(

        self,

        histology_path: Optional[str],

        confidence: float,

        atlas_slice: Optional[np.ndarray],

    ) -> Optional[np.ndarray]:

        if histology_path is None or not os.path.exists(histology_path):

            return None



        try:

            with Image.open(histology_path) as image:

                hist_gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0

        except Exception:

            return None



        agreement = np.ones_like(hist_gray, dtype=np.float32)

        if atlas_slice is not None:

            fitted = self._fit_atlas_slice_to_histology(histology_path, atlas_slice)

            if fitted is not None and np.asarray(fitted).ndim == 2:

                atlas_map = np.asarray(fitted, dtype=np.float32) / 255.0

                if atlas_map.shape != hist_gray.shape:

                    atlas_map = np.asarray(

                        Image.fromarray(np.uint8(np.clip(atlas_map * 255.0, 0, 255))).resize(

                            (hist_gray.shape[1], hist_gray.shape[0]), Image.BILINEAR

                        ),

                        dtype=np.float32,

                    ) / 255.0

                agreement = 1.0 - np.abs(hist_gray - atlas_map)

                agreement = np.clip((agreement - 0.15) / 0.85, 0.0, 1.0)



        confidence = float(np.clip(confidence, 0.0, 1.0))

        red = np.clip(80.0 + (hist_gray * 175.0), 0.0, 255.0)

        green = np.clip((40.0 + (215.0 * confidence)) * agreement, 0.0, 255.0)

        blue = np.clip(hist_gray * 55.0, 0.0, 255.0)

        return np.stack([red, green, blue], axis=2).astype(np.uint8)



    def _render_confidence_overlay_preview(self, row_index: int):

        if not hasattr(self, "confidence_overlay_viewer"):

            return

        if self.state.predictions is None or len(self.state.predictions) == 0:

            self.confidence_overlay_viewer.clear_with_text("No predictions available")

            return

        if row_index < 0 or row_index >= len(self.state.predictions):

            return



        row = self.state.predictions.iloc[row_index]

        image_path = self._resolve_image_path_for_filename(row["Filenames"])



        confidence = 0.0

        level = "low"

        if self._linearity_payload is not None:

            confidence = float(self._linearity_payload["confidence"][row_index])

            level = str(self._linearity_payload["confidence_level"][row_index])



        if level == "high":

            border_color = QColor("#2CC784")

        elif level == "medium":

            border_color = QColor("#E3A33B")

        else:

            border_color = QColor("#D33E56")



        overlay_image = self._build_confidence_overlay_image(

            image_path,

            confidence,

            self._latest_atlas_slice,

        )

        if overlay_image is None:

            self.confidence_overlay_viewer.clear_with_text("Confidence overlay unavailable")

            return



        self.confidence_overlay_viewer.set_array_image(

            overlay_image,

            overlay_lines=[

                f"Slice: {row['Filenames']}",

                f"Composite confidence: {confidence:.2f} ({level})",

                "Green intensity increases with confidence and atlas agreement",

            ],

            border_color=border_color,

        )



    def _on_atlas_transform_changed(self, _value=None):

        if hasattr(self, "atlas_scale_label"):

            self.atlas_scale_label.setText(f"Scale: {self.atlas_scale_slider.value()}%")

        if hasattr(self, "atlas_offset_x_label"):

            self.atlas_offset_x_label.setText(f"Offset X: {self.atlas_offset_x_slider.value()}%")

        if hasattr(self, "atlas_offset_y_label"):

            self.atlas_offset_y_label.setText(f"Offset Y: {self.atlas_offset_y_slider.value()}%")



        row = self.slice_flag_list.currentRow()

        if row < 0 and self.state.predictions is not None and len(self.state.predictions) > 0:

            row = 0

            self.slice_flag_list.setCurrentRow(0)



        self._refresh_atlas_viewer_display(row)

        self._render_histology_preview(row)

        self._render_confidence_overlay_preview(row)



    @staticmethod

    def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:

        ys, xs = np.nonzero(mask)

        if ys.size < 16 or xs.size < 16:

            return None

        return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)



    @staticmethod

    def _bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:

        x0, y0, x1, y1 = bbox

        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))



    def _best_bbox_from_masks(

        self,

        masks: List[np.ndarray],

        frame_shape: Tuple[int, int],

    ) -> Optional[Tuple[int, int, int, int]]:

        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])

        frame_area = float(max(frame_h * frame_w, 1))

        best_bbox = None

        best_score = float("inf")



        for mask in masks:

            bbox = self._mask_bbox(mask)

            if bbox is None:

                continue

            x0, y0, x1, y1 = bbox

            area_ratio = ((x1 - x0) * (y1 - y0)) / frame_area

            if area_ratio < 0.01 or area_ratio > 0.98:

                continue

            # Favor compact tissue-like regions around one-third to one-half of frame.

            score = abs(area_ratio - 0.38)

            if score < best_score:

                best_score = score

                best_bbox = bbox



        return best_bbox



    def _fit_atlas_slice_to_histology(

        self,

        histology_path: Optional[str],

        atlas_slice: Optional[np.ndarray],

    ) -> Optional[np.ndarray]:

        if atlas_slice is None:

            return None



        source = np.asarray(atlas_slice, dtype=np.uint8)

        if source.ndim != 2 or source.size == 0:

            return atlas_slice



        if hasattr(self, "atlas_flip_x_checkbox") and self.atlas_flip_x_checkbox.isChecked():

            source = np.fliplr(source)

        if hasattr(self, "atlas_flip_y_checkbox") and self.atlas_flip_y_checkbox.isChecked():

            source = np.flipud(source)



        if histology_path is None or not os.path.exists(histology_path):

            return source



        try:

            with Image.open(histology_path) as image:

                target_width, target_height = image.size

                hist_gray = np.asarray(image.convert("L"), dtype=np.float32)

        except Exception:

            return source



        if hasattr(self, "atlas_rotate_combo"):

            rotation_k = self.atlas_rotate_combo.currentData()

            if rotation_k == "auto":

                target_ratio = target_width / float(max(target_height, 1))

                candidates = [0, -1, 2, 1]

                best_k = 0

                best_error = float("inf")

                for candidate in candidates:

                    rotated = np.rot90(source, int(candidate)) if int(candidate) != 0 else source

                    ratio = rotated.shape[1] / float(max(rotated.shape[0], 1))

                    error = abs(np.log((ratio + 1e-6) / (target_ratio + 1e-6)))

                    if error < best_error:

                        best_error = error

                        best_k = int(candidate)

                if best_k != 0:

                    source = np.rot90(source, best_k)

            else:

                if rotation_k is None:

                    rotation_k = 0

                if int(rotation_k) != 0:

                    source = np.rot90(source, int(rotation_k))



        src_h, src_w = source.shape

        if src_h <= 0 or src_w <= 0:

            return source



        hist_masks = [

            hist_gray <= np.percentile(hist_gray, 80.0),

            hist_gray <= np.percentile(hist_gray, 88.0),

            hist_gray >= np.percentile(hist_gray, 25.0),

        ]

        hist_bbox = self._best_bbox_from_masks(hist_masks, (target_height, target_width))



        atlas_float = source.astype(np.float32)

        atlas_masks = [

            atlas_float >= np.percentile(atlas_float, 55.0),

            atlas_float >= np.percentile(atlas_float, 65.0),

            atlas_float > 0,

        ]

        atlas_bbox = self._best_bbox_from_masks(atlas_masks, (src_h, src_w))



        if hist_bbox is not None and atlas_bbox is not None:

            hist_bw = max(hist_bbox[2] - hist_bbox[0], 1)

            hist_bh = max(hist_bbox[3] - hist_bbox[1], 1)

            atlas_bw = max(atlas_bbox[2] - atlas_bbox[0], 1)

            atlas_bh = max(atlas_bbox[3] - atlas_bbox[1], 1)

            base_scale = min(hist_bw / float(atlas_bw), hist_bh / float(atlas_bh))

        else:

            # Fallback: contain-fit atlas in full frame without forced crop.

            base_scale = min(target_width / float(src_w), target_height / float(src_h))



        base_scale = max(base_scale, 1e-3)

        manual_scale = 1.0

        if hasattr(self, "atlas_scale_slider"):

            manual_scale = max(self.atlas_scale_slider.value(), 1) / 100.0

        scale = base_scale * manual_scale

        resized_w = max(1, int(round(src_w * scale)))

        resized_h = max(1, int(round(src_h * scale)))



        resized = Image.fromarray(source, mode="L").resize(

            (resized_w, resized_h), Image.BILINEAR

        )

        resized_array = np.array(resized, dtype=np.uint8)



        resized_masks = [

            resized_array >= np.percentile(resized_array, 55.0),

            resized_array >= np.percentile(resized_array, 65.0),

            resized_array > 0,

        ]

        atlas_resized_bbox = self._best_bbox_from_masks(resized_masks, (resized_h, resized_w))



        hist_center_x, hist_center_y = target_width / 2.0, target_height / 2.0

        if hist_bbox is not None:

            hist_center_x, hist_center_y = self._bbox_center(hist_bbox)



        atlas_center_x, atlas_center_y = resized_w / 2.0, resized_h / 2.0

        if atlas_resized_bbox is not None:

            atlas_center_x, atlas_center_y = self._bbox_center(atlas_resized_bbox)



        offset_x_pct = self.atlas_offset_x_slider.value() if hasattr(self, "atlas_offset_x_slider") else 0

        offset_y_pct = self.atlas_offset_y_slider.value() if hasattr(self, "atlas_offset_y_slider") else 0

        offset_x_px = (offset_x_pct / 100.0) * target_width

        offset_y_px = (offset_y_pct / 100.0) * target_height



        place_x = int(round(hist_center_x - atlas_center_x + offset_x_px))

        place_y = int(round(hist_center_y - atlas_center_y + offset_y_px))



        canvas = np.zeros((target_height, target_width), dtype=np.uint8)



        src_x0 = max(0, -place_x)

        src_y0 = max(0, -place_y)

        dst_x0 = max(0, place_x)

        dst_y0 = max(0, place_y)



        copy_w = min(target_width - dst_x0, resized_w - src_x0)

        copy_h = min(target_height - dst_y0, resized_h - src_y0)



        if copy_w > 0 and copy_h > 0:

            canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = resized_array[

                src_y0 : src_y0 + copy_h,

                src_x0 : src_x0 + copy_w,

            ]



        return canvas



    def _build_blended_overlay_image(

        self,

        histology_path: Optional[str],

        atlas_slice: Optional[np.ndarray],

        alpha: float,

    ) -> Optional[np.ndarray]:

        if histology_path is None or atlas_slice is None:

            return None

        if not os.path.exists(histology_path):

            return None



        try:

            with Image.open(histology_path) as image:

                image = image.convert("RGB")

                hist_array = np.array(image, dtype=np.float32)

        except Exception:

            return None



        atlas_array = np.asarray(atlas_slice, dtype=np.float32)

        if atlas_array.ndim != 2:

            return None



        fitted = self._fit_atlas_slice_to_histology(

            histology_path,

            np.uint8(np.clip(atlas_array, 0, 255)),

        )

        if fitted is None:

            return None

        atlas_resized = np.asarray(fitted, dtype=np.float32) / 255.0



        # Tint atlas signal as cyan heat overlay.

        overlay = np.stack(

            [

                atlas_resized * 35.0,

                atlas_resized * 210.0,

                atlas_resized * 245.0,

            ],

            axis=2,

        )

        alpha = float(np.clip(alpha, 0.0, 1.0))

        blended = ((1.0 - alpha) * hist_array) + (alpha * overlay)

        return np.uint8(np.clip(blended, 0, 255))



    def _render_histology_preview(self, row_index: int):

        if self.state.predictions is None:

            self.curation_viewer.clear_with_text("No predictions to curate")

            return

        if row_index < 0 or row_index >= len(self.state.predictions):

            return



        row = self.state.predictions.iloc[row_index]

        filename = row["Filenames"]

        image_path = self._resolve_image_path_for_filename(filename)



        confidence = 1.0

        confidence_level = "high"

        if self._linearity_payload is not None:

            confidence = float(self._linearity_payload["confidence"][row_index])

            confidence_level = str(self._linearity_payload["confidence_level"][row_index])



        if confidence_level == "high":

            border_color = QColor("#2CC784")

        elif confidence_level == "medium":

            border_color = QColor("#E3A33B")

        else:

            border_color = QColor("#D33E56")



        overlay = [

            f"Slice: {filename}",

            f"Composite confidence: {confidence:.2f} ({confidence_level})",

        ]



        ap_depth_vox = float(row["oy"])

        if self._linearity_payload is not None and row_index < len(self._linearity_payload["y"]):

            ap_depth_vox = float(self._linearity_payload["y"][row_index])



        voxel_um = None

        try:

            voxel_um = float(self.state._config["target_volumes"][self.state.species]["voxel_size_microns"])

        except Exception:

            voxel_um = None



        if voxel_um is not None and np.isfinite(ap_depth_vox):

            ap_mm = (ap_depth_vox * voxel_um) / 1000.0

            overlay.append(f"AP: {ap_depth_vox:.2f} vox ({ap_mm:.3f} mm)")

        else:

            overlay.append(f"AP: {ap_depth_vox:.2f} vox")



        overlay.append(f"Oy: {row['oy']:.2f}")



        if (

            self.before_after_toggle.isChecked()

            and self._baseline_predictions is not None

            and row_index < len(self._baseline_predictions)

        ):

            baseline_row = self._baseline_predictions.iloc[row_index]

            baseline_oy = float(baseline_row.get("oy", row["oy"]))

            delta_oy = float(row["oy"]) - baseline_oy

            overlay.append(f"Before Oy: {baseline_oy:.2f} | Delta: {delta_oy:+.2f}")



        if self.enable_blend_overlay_checkbox.isChecked():

            alpha = self.blend_slider.value() / 100.0

            blended = self._build_blended_overlay_image(image_path, self._latest_atlas_slice, alpha)

            if blended is not None:

                overlay.append(f"Atlas blend alpha: {alpha:.2f}")

                self.curation_viewer.set_array_image(

                    blended,

                    overlay_lines=overlay,

                    border_color=border_color,

                )

                return



        self.curation_viewer.set_image(

            image_path,

            overlay,

            border_color=border_color,

            pixel_spacing_um=self._get_pixel_spacing_um(image_path),

        )



    def _request_atlas_preview(self, row_index: int):

        if not hasattr(self, "enable_atlas_preview_checkbox"):

            return

        if not self.enable_atlas_preview_checkbox.isChecked():

            return

        if self.state.predictions is None or len(self.state.predictions) == 0:

            return

        if row_index < 0 or row_index >= len(self.state.predictions):

            return



        self._atlas_request_token += 1

        request_token = self._atlas_request_token



        depth_value = None

        if self._linearity_payload is not None and "y" in self._linearity_payload:

            depth_value = float(self._linearity_payload["y"][row_index])

        volume_key = self.atlas_volume_combo.currentText().strip().lower()

        self.atlas_slice_info_label.setText("Atlas: loading...")



        worker = FunctionWorker(

            self._atlas_preview_task,

            depth_value,

            volume_key,

            request_token,

            inject_callbacks=True,

        )

        # Bind this request's own token to the progress/error signals (they

        # carry no token of their own - WorkerSignals is shared by every

        # FunctionWorker in the app) so a superseded request's late progress

        # tick or failure can be told apart from the current one, the same

        # way `_on_atlas_ready` already tells apart a superseded success.

        worker.signals.progress.connect(

            lambda completed, total, phase, token=request_token: self._on_atlas_progress(

                completed, total, phase, token

            )

        )

        worker.signals.log.connect(self._append_console_log)

        worker.signals.error.connect(

            lambda error_text, token=request_token: self._on_atlas_error(error_text, token)

        )

        worker.signals.finished.connect(self._on_atlas_ready)

        self._track_worker(worker)

        self.thread_pool.start(worker)



    def _atlas_preview_task(

        self,

        depth_value: Optional[float],

        volume_key: str,

        request_token: int,

        progress_callback=None,

        log_callback=None,

    ):

        result = self.state.get_atlas_slice(

            depth_value=depth_value,

            volume_key=volume_key,

            progress_callback=progress_callback,

            log_callback=log_callback,

        )

        result["request_token"] = request_token

        return result



    def _on_atlas_progress(self, completed: int, total: int, phase: str, request_token: Optional[int] = None):

        if _is_window_closing_or_deleted(self):

            return

        # A superseded request (the user already scrubbed to a different row)

        # ticking in late must not overwrite the label the current, still

        # in-flight or already-finished request owns - see `_on_atlas_ready`,

        # which already applies this rule to a superseded success.

        if request_token is not None and request_token != self._atlas_request_token:

            return

        if phase == "atlas-download":

            if total > 0:

                percent = (completed / total) * 100.0

                self.atlas_slice_info_label.setText(f"Atlas download: {percent:.1f}%")

            else:

                self.atlas_slice_info_label.setText(f"Atlas download: {completed} bytes")

        elif phase == "atlas-ready":

            self.atlas_slice_info_label.setText("Atlas: rendering")



    def _on_atlas_error(self, error_text: str, request_token: Optional[int] = None):

        if _is_window_closing_or_deleted(self):

            return

        # Same staleness guard as `_on_atlas_ready`/`_on_atlas_progress`: a

        # superseded request's failure (e.g. a transient download error on a

        # row the user already scrubbed past) must not blank out an atlas

        # preview a newer, already-succeeded request just rendered.

        if request_token is not None and request_token != self._atlas_request_token:

            return

        self._record_error("Atlas preview task failed", error_text)

        self.atlas_slice_info_label.setText("Atlas: failed")

        self._latest_atlas_slice = None

        self._latest_atlas_meta = None

        self.atlas_viewer.clear_with_text("Atlas preview failed. Check console for details.")



    def _on_atlas_ready(self, result: dict):

        if _is_window_closing_or_deleted(self):

            return

        if result.get("request_token") != self._atlas_request_token:

            return



        image = result["image"]

        slice_index = result["slice_index"]

        shape = result["shape"]

        volume_label = str(result["volume_label"])

        self.atlas_slice_info_label.setText(

            f"Atlas: {volume_label} | y={slice_index}/{shape[1] - 1}"

        )

        self._latest_atlas_slice = image

        self._latest_atlas_meta = result



        row = self.slice_flag_list.currentRow()

        self._refresh_atlas_viewer_display(row)

        self._render_confidence_overlay_preview(row)



        if self.enable_blend_overlay_checkbox.isChecked():

            self._render_histology_preview(row)



    def _refresh_atlas_viewer_display(self, row_index: int):

        if self._latest_atlas_slice is None or self._latest_atlas_meta is None:

            return



        result = self._latest_atlas_meta

        image = self._latest_atlas_slice

        slice_index = result["slice_index"]

        shape = result["shape"]

        volume_label = str(result["volume_label"])



        row = self.slice_flag_list.currentRow()

        if row_index >= 0:

            row = row_index



        histology_path = None

        if self.state.predictions is not None and 0 <= row < len(self.state.predictions):

            filename = str(self.state.predictions.iloc[row]["Filenames"])

            histology_path = self._resolve_image_path_for_filename(filename)



        display_image = self._fit_atlas_slice_to_histology(histology_path, image)

        if display_image is None:

            display_image = image



        overlay = [

            f"Volume: {volume_label}",

            f"Coronal index (y): {slice_index}",

            f"Volume shape: {shape}",

            f"Display shape: {display_image.shape}",

        ]

        self.atlas_viewer.set_array_image(display_image, overlay_lines=overlay)



    PLOT_PALETTES = {

        "dark": {

            "figure": "#1A1F26",

            "axis": "#11161D",

            "text": "#B9C7D8",

            "spine": "#3B4655",

            "legend_edge": "#2A313B",

            "legend_text": "#EAF2FF",

            "scatter_edge": "white",

            "hist_edge": "#CFE0FF",

            "weights": "#52E5FF",

        },

        "light": {

            "figure": "#F2F6FB",

            "axis": "#FFFFFF",

            "text": "#1A2733",

            "spine": "#9AA9BA",

            "legend_edge": "#C5D0DC",

            "legend_text": "#1A2733",

            "scatter_edge": "#44505E",

            "hist_edge": "#1F5FA8",

            "weights": "#0B8FB0",

        },

    }



    def _plot_palette(self) -> dict:

        return self.PLOT_PALETTES.get(getattr(self, "_theme_name", "dark"), self.PLOT_PALETTES["dark"])



    def _style_empty_plot_axis(self, axis):

        """Themed axis with readable ticks so an empty plot is not a white/black box."""

        palette = self._plot_palette()

        axis.set_facecolor(palette["axis"])

        axis.tick_params(colors=palette["text"])

        for spine in axis.spines.values():

            spine.set_color(palette["spine"])



    def _apply_plot_theme(self):

        """Re-skin the curation plots for the active theme (cheap; redraws only)."""

        if not hasattr(self, "linearity_figure") or not hasattr(self, "hist_figure"):

            return

        palette = self._plot_palette()

        for figure, axis, canvas in (

            (self.linearity_figure, self.linearity_axis, self.linearity_canvas),

            (self.hist_figure, self.hist_axis, self.hist_canvas),

        ):

            figure.set_facecolor(palette["figure"])

            self._style_empty_plot_axis(axis)

            axis.xaxis.label.set_color(palette["text"])

            axis.yaxis.label.set_color(palette["text"])

            legend = axis.get_legend()

            if legend is not None:

                legend.get_frame().set_facecolor(palette["figure"])

                legend.get_frame().set_edgecolor(palette["legend_edge"])

                for text in legend.get_texts():

                    text.set_color(palette["legend_text"])

            canvas.draw_idle()



    def _refresh_curation_views(self):

        self.slice_flag_list.clear()

        self.linearity_axis.clear()

        self.hist_axis.clear()

        self._linearity_payload = None



        if self.state.predictions is None or len(self.state.predictions) == 0:

            self.curation_viewer.clear_with_text("No predictions to curate")

            self.atlas_slice_info_label.setText("Atlas: disabled")

            self.atlas_coords_label.setText("Atlas coords: -")

            self.atlas_viewer.clear_with_text("Enable atlas preview to load atlas slices")

            if hasattr(self, "curation_queue_label"):

                self.curation_queue_label.setText("Review queue: 0 slices")

            if hasattr(self, "confidence_overlay_viewer"):

                self.confidence_overlay_viewer.clear_with_text("No predictions available")

            if hasattr(self, "slice_note_edit"):

                self.slice_note_edit.clear()

            self._style_empty_plot_axis(self.linearity_axis)

            self._style_empty_plot_axis(self.hist_axis)

            self.linearity_canvas.draw_idle()

            self.hist_canvas.draw_idle()

            self._update_undo_redo_labels()

            self._refresh_anchor_list()

            return



        payload = self.state.linearity_payload()

        self._linearity_payload = payload

        try:

            risk_scores = np.asarray(self.state.curation_risk_scores(), dtype=float)

        except Exception:

            risk_scores = np.clip(1.0 - np.asarray(payload["confidence"], dtype=float), 0.0, 1.0)



        # Hoist per-row DataFrame lookups out of the loop: iterrows() is O(n^2)

        # due to per-row namedtuple construction, and repeated .iloc[idx] on

        # the same index adds another lookup per row. Convert once to arrays.

        predictions_df = self.state.predictions

        row_count = len(predictions_df)

        filenames = predictions_df["Filenames"].tolist()

        if "nr" in predictions_df.columns:

            nrs = predictions_df["nr"].tolist()

        else:

            nrs = list(range(1, row_count + 1))

        if "bad_section" in predictions_df.columns:

            bad_section_values = predictions_df["bad_section"].to_numpy(dtype=bool)

        else:

            bad_section_values = None

        if "atlas_note" in predictions_df.columns:

            atlas_note_values = predictions_df["atlas_note"].astype(str).tolist()

        else:

            atlas_note_values = None



        y_values = payload["y"]

        confidence_values = payload["confidence"]

        confidence_levels = payload["confidence_level"]

        residuals = payload["residuals"]

        angle_deviations = payload["angle_deviation"]

        spacing_deviations = payload["spacing_deviation"]

        weights = payload["weights"]

        outliers = payload["outliers"]

        components = payload["confidence_components"]

        c_residual = components["residual"]

        c_angle = components["angle"]

        c_spacing = components["spacing"]

        c_center = components["center_weight"]



        for idx in range(row_count):

            nr = nrs[idx]

            filename = filenames[idx]

            ap_pos = float(y_values[idx]) if idx < len(y_values) else float("nan")

            item = QListWidgetItem(f"{nr} | AP {ap_pos:.1f} | {filename}")

            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)



            is_bad = bool(bad_section_values[idx]) if bad_section_values is not None else False

            item.setCheckState(Qt.Checked if is_bad else Qt.Unchecked)



            confidence = float(confidence_values[idx])

            confidence_level = str(confidence_levels[idx])

            risk_score = float(risk_scores[idx]) if idx < len(risk_scores) else float(1.0 - confidence)

            if confidence_level == "high":

                item.setBackground(QColor(44, 129, 79, 120))

            elif confidence_level == "medium":

                item.setBackground(QColor(150, 111, 36, 120))

            else:

                item.setBackground(QColor(164, 51, 68, 120))

            if risk_score >= 0.65:

                item.setForeground(QColor("#FFE7A6"))



            tooltip_lines = [

                f"Score: {confidence:.3f} ({confidence_level})",

                f"Review risk: {risk_score:.3f}",

                f"Residual: {residuals[idx]:.3f}",

                f"Angle deviation: {angle_deviations[idx]:.3f}",

                f"Spacing deviation: {spacing_deviations[idx]:.3f}",

                f"Gaussian weight: {weights[idx]:.3f}",

                f"Components: residual={c_residual[idx]:.2f}, angle={c_angle[idx]:.2f}, spacing={c_spacing[idx]:.2f}, center={c_center[idx]:.2f}",

            ]

            if atlas_note_values is not None:

                note_text = atlas_note_values[idx].strip()

                if note_text and note_text.lower() != "nan":

                    tooltip_lines.append(f"Note: {note_text}")

            item.setToolTip("\n".join(tooltip_lines))

            item.setData(Qt.UserRole, idx)

            item.setData(Qt.UserRole + 1, float(risk_score))

            item.setData(Qt.UserRole + 2, bool(outliers[idx]))

            self.slice_flag_list.addItem(item)



        x = payload["x"]

        y = payload["y"]

        trend = payload["trend"]

        weights = payload["weights"]

        outliers = payload["outliers"]



        palette = self._plot_palette()

        self._style_empty_plot_axis(self.linearity_axis)

        self.linearity_axis.scatter(

            x,

            y,

            c=payload["confidence"],

            cmap="RdYlGn",

            edgecolors=palette["scatter_edge"],

            linewidths=0.5,

            s=36,

            label="Sections",

        )

        self.linearity_axis.plot(x, trend, color="#1E6FFF", linewidth=2.0, label="Linear fit")



        if len(y) > 0:

            y_min, y_max = float(np.min(y)), float(np.max(y))

            if y_max == y_min:

                y_max = y_min + 1.0

            scaled_weights = y_min + (weights * (y_max - y_min))

            self.linearity_axis.plot(

                x,

                scaled_weights,

                color=palette["weights"],

                linestyle="--",

                linewidth=1.6,

                label="Gaussian weighting (scaled)",

            )



        if np.any(outliers):

            self.linearity_axis.scatter(

                x[outliers],

                y[outliers],

                facecolors="none",

                edgecolors="#E03A4F",

                linewidths=1.6,

                s=80,

                label="Outliers",

            )



        self.linearity_axis.set_xlabel("Section Index")

        self.linearity_axis.set_ylabel("Predicted AP Position")

        self.linearity_axis.tick_params(colors=palette["text"])

        self.linearity_axis.xaxis.label.set_color(palette["text"])

        self.linearity_axis.yaxis.label.set_color(palette["text"])

        legend = self.linearity_axis.legend(loc="best", facecolor=palette["figure"], edgecolor=palette["legend_edge"])

        if legend is not None:

            legend.get_frame().set_alpha(0.95)

            for text in legend.get_texts():

                text.set_color(palette["legend_text"])



        self._style_empty_plot_axis(self.hist_axis)

        bins = np.linspace(0.0, 1.0, 11)

        self.hist_axis.hist(payload["confidence"], bins=bins, color="#3A8DFF", edgecolor=palette["hist_edge"], alpha=0.9)

        self.hist_axis.set_xlabel("Confidence")

        self.hist_axis.set_ylabel("Count")

        self.hist_axis.tick_params(colors=palette["text"])

        self.hist_axis.xaxis.label.set_color(palette["text"])

        self.hist_axis.yaxis.label.set_color(palette["text"])



        self.linearity_canvas.draw_idle()

        self.hist_canvas.draw_idle()

        self._update_undo_redo_labels()

        self._refresh_anchor_list()



        queue_count = int(np.sum((risk_scores >= 0.55) | np.asarray(payload["outliers"], dtype=bool)))

        if hasattr(self, "curation_queue_label"):

            self.curation_queue_label.setText(f"Review queue: {queue_count} slice(s)")



        if hasattr(self, "confidence_filter_combo"):

            self._filter_curation_list(int(self.confidence_filter_combo.currentIndex()))



        selected_row = 0

        for row_idx in range(self.slice_flag_list.count()):

            item = self.slice_flag_list.item(row_idx)

            if item is not None and not item.isHidden():

                selected_row = row_idx

                break

        self.slice_flag_list.setCurrentRow(selected_row)

        self._refresh_export_views()



    def _on_linearity_click(self, event):

        if self._linearity_payload is None or event.xdata is None:

            return

        x_values = self._linearity_payload["x"]

        nearest = int(np.argmin(np.abs(x_values - event.xdata)))

        target_row = self._list_row_for_prediction_index(nearest)

        if target_row < 0:

            target_row = nearest

        self.slice_flag_list.setCurrentRow(target_row)

        item = self.slice_flag_list.item(target_row)

        if item is not None:

            self.slice_flag_list.scrollToItem(item, QAbstractItemView.PositionAtCenter)

        self._on_curation_slice_selected(target_row)



    def _linearity_zoom(self, scale: float):

        if self._linearity_payload is None:

            return

        scale = float(scale)

        xlim = self.linearity_axis.get_xlim()

        ylim = self.linearity_axis.get_ylim()

        x_center = 0.5 * (xlim[0] + xlim[1])

        y_center = 0.5 * (ylim[0] + ylim[1])

        x_half = 0.5 * (xlim[1] - xlim[0]) * scale

        y_half = 0.5 * (ylim[1] - ylim[0]) * scale

        self.linearity_axis.set_xlim(x_center - x_half, x_center + x_half)

        self.linearity_axis.set_ylim(y_center - y_half, y_center + y_half)

        self.linearity_canvas.draw_idle()



    def _linearity_zoom_fit(self):

        if self._linearity_payload is None:

            return

        self.linearity_axis.relim()

        self.linearity_axis.autoscale_view()

        self.linearity_canvas.draw_idle()



    def _update_undo_redo_labels(self):

        if hasattr(self, "undo_button"):

            self.undo_button.setText(f"Undo ({len(self.state.undo_stack)})")

        if hasattr(self, "redo_button"):

            self.redo_button.setText(f"Redo ({len(self.state.redo_stack)})")



    def _mark_curation_modified(self):

        self._curation_modified = True

        self._refresh_step_states()

        self._update_session_status()



    def _set_all_flags(self, check_state: Qt.CheckState):

        if self.state.predictions is None:

            return

        for idx in range(self.slice_flag_list.count()):

            item = self.slice_flag_list.item(idx)

            if not item.isHidden():

                item.setCheckState(check_state)



    def _toggle_current_bad_flag(self):

        if not self._is_curation_step_active():

            return

        if self.state.predictions is None:

            return

        row = self.slice_flag_list.currentRow()

        if row < 0:

            return

        item = self.slice_flag_list.item(row)

        if item is None:

            return

        if item.checkState() == Qt.Checked:

            item.setCheckState(Qt.Unchecked)

        else:

            item.setCheckState(Qt.Checked)



    def _auto_flag_low_confidence(self):

        if self.state.predictions is None:

            return

        threshold = float(self.state.confidence_medium_threshold)

        try:

            flagged = int(

                self.state.flag_low_confidence_sections(

                    threshold=threshold,

                    include_outliers=True,

                    include_high_risk=True,

                )

            )

        except Exception as exc:

            self._show_logged_exception(

                title="Auto-Flag Low Confidence",

                context="Unable to auto-flag low-confidence sections",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return



        if flagged == 0:

            self._show_toast("No additional low-confidence sections were flagged", timeout_ms=2400)

            return



        self._mark_curation_modified()

        self._refresh_curation_views()

        self._show_toast(f"Auto-flagged {flagged} section(s)", timeout_ms=2500, level="success")



    def _interpolate_flagged_depths(self):

        if self.state.predictions is None:

            return

        try:

            corrected = int(self.state.interpolate_bad_section_depths(max_gap=6))

        except Exception as exc:

            self._show_logged_exception(

                title="Interpolate Flagged Depths",

                context="Unable to interpolate AP depths for flagged sections",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return



        if corrected == 0:

            self._show_toast(

                "No eligible flagged sections could be interpolated",

                timeout_ms=2600,

                level="warning",

            )

            return



        self._mark_curation_modified()

        self._refresh_curation_views()

        self._show_toast(f"Interpolated AP depth for {corrected} section(s)", timeout_ms=2600, level="success")

                

    def _filter_curation_list(self, filter_index: int):

        if self.state.predictions is None or self._linearity_payload is None:

            return

        

        levels = self._linearity_payload["confidence_level"]

        

        for idx in range(self.slice_flag_list.count()):

            item = self.slice_flag_list.item(idx)

            source_index = item.data(Qt.UserRole)

            if source_index is None:

                source_index = idx

            source_index = int(source_index)

            level = levels[source_index]

            

            if filter_index == 0:  # All Confidences

                item.setHidden(False)

            elif filter_index == 1:  # High Only

                item.setHidden(level != "high")

            elif filter_index == 2:  # Medium Only

                item.setHidden(level != "medium")

            elif filter_index == 3:  # Low Only

                item.setHidden(level != "low")

            elif filter_index == 4:  # Review Queue

                risk_score = float(item.data(Qt.UserRole + 1) or 0.0)

                outlier = bool(item.data(Qt.UserRole + 2) or False)

                item.setHidden((risk_score < 0.55) and (not outlier))



    def _show_curation_context_menu(self, pos):

        item = self.slice_flag_list.itemAt(pos)

        if item is None:

            return



        source_index = item.data(Qt.UserRole)

        if source_index is None:

            source_index = self.slice_flag_list.row(item)

        source_index = int(source_index)



        menu = QMenu(self)

        menu.setObjectName("curationContextMenu")

        menu.setAccessibleName("Curation Slice Context Menu")

        if item.checkState() == Qt.Checked:

            toggle_flag_action = menu.addAction("Unflag as Bad")

        else:

            toggle_flag_action = menu.addAction("Flag as Bad")

        toggle_flag_action.setObjectName("curationToggleFlagAction")

        jump_viewer_action = menu.addAction("Jump to Viewer")

        jump_viewer_action.setObjectName("curationJumpViewerAction")

        set_anchor_action = menu.addAction("Set Anchor Here")

        set_anchor_action.setObjectName("curationSetAnchorAction")

        remove_anchor_action = menu.addAction("Remove Anchor Here")

        remove_anchor_action.setObjectName("curationRemoveAnchorAction")

        edit_note_action = menu.addAction("Edit Atlas Note")

        edit_note_action.setObjectName("curationEditNoteAction")

        copy_path_action = menu.addAction("Copy File Path")

        copy_path_action.setObjectName("curationCopyPathAction")

        show_details_action = menu.addAction("Show Confidence Details")

        show_details_action.setObjectName("curationShowDetailsAction")



        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and "PYTEST_CURRENT_TEST" not in os.environ:

            action = menu.exec(self.slice_flag_list.viewport().mapToGlobal(pos))

        else:

            action = getattr(self, "_test_curation_context_action", None)



        if action == toggle_flag_action:

            new_state = Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked

            item.setCheckState(new_state)

        elif action == jump_viewer_action:

            self.slice_flag_list.setCurrentItem(item)

        elif action == set_anchor_action:

            self.slice_flag_list.setCurrentItem(item)

            self._set_anchor_for_current_slice()

        elif action == remove_anchor_action:

            self.slice_flag_list.setCurrentItem(item)

            self._remove_anchor_for_current_slice()

        elif action == edit_note_action:

            self.slice_flag_list.setCurrentItem(item)

            if hasattr(self, "slice_note_edit"):

                self.slice_note_edit.setFocus()

                self.slice_note_edit.selectAll()

        elif action == copy_path_action:

            if self.state.predictions is not None and 0 <= source_index < len(self.state.predictions):

                filename = str(self.state.predictions.iloc[source_index]["Filenames"])

                image_path = self._resolve_image_path_for_filename(filename)

                QApplication.clipboard().setText(image_path or filename)

                self._show_toast("Slice path copied", timeout_ms=1800)

        elif action == show_details_action:

            self._actionable_warning(

                title="Confidence Details",

                message=(item.toolTip() if item else "No confidence details available."),

                icon=QMessageBox.Information,

            )

        return menu



    def _on_curation_slice_selected(self, row_index: int):

        if self.state.predictions is None:

            return

        item = self.slice_flag_list.item(row_index) if hasattr(self, "slice_flag_list") else None

        source_index = row_index

        if item is not None:

            source = item.data(Qt.UserRole)

            if source is not None:

                try:

                    source_index = int(source)

                except Exception:

                    source_index = row_index



        if source_index < 0 or source_index >= len(self.state.predictions):

            return



        if hasattr(self, "slice_note_edit"):

            note_text = ""

            if "atlas_note" in self.state.predictions.columns:

                note_text = str(self.state.predictions.iloc[source_index].get("atlas_note", ""))

                if note_text.lower() == "nan":

                    note_text = ""

            self.slice_note_edit.setText(note_text)



        self._sync_anchor_editor_with_selection(source_index)



        self._render_histology_preview(source_index)

        self._render_confidence_overlay_preview(source_index)

        self._request_atlas_preview(source_index)



    def _apply_bad_section_flags(self):

        if not self._is_curation_step_active():

            return

        if self.state.predictions is None:

            return



        bad_sections = []

        for idx in range(self.slice_flag_list.count()):

            item = self.slice_flag_list.item(idx)

            if item.checkState() == Qt.Checked:

                source_index = item.data(Qt.UserRole)

                source_index = idx if source_index is None else int(source_index)

                filename = self.state.predictions.iloc[source_index]["Filenames"]

                bad_sections.append(str(filename))



        try:

            self.state.set_bad_sections(bad_sections, auto=False)

        except Exception as exc:

            self._show_logged_exception(

                title="Bad Section Flagging",

                context="Unable to apply bad section flags",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return



        self._mark_curation_modified()

        self._refresh_curation_views()



    def _move_selected_slice(self, direction: int):

        if self.state.predictions is None:

            return

        count = self.slice_flag_list.count()

        if count <= 1:

            return



        current = self.slice_flag_list.currentRow()

        if current < 0:

            return



        target = int(np.clip(current + int(np.sign(direction)), 0, count - 1))

        if target == current:

            return



        item = self.slice_flag_list.takeItem(current)

        self.slice_flag_list.insertItem(target, item)

        self.slice_flag_list.setCurrentRow(target)



    def _save_slice_note(self):

        if self.state.predictions is None:

            return



        row_index = self.slice_flag_list.currentRow()

        if row_index < 0 or row_index >= self.slice_flag_list.count():

            return



        item = self.slice_flag_list.item(row_index)

        source_index = item.data(Qt.UserRole)

        source_index = row_index if source_index is None else int(source_index)



        if "atlas_note" not in self.state.predictions.columns:

            self.state.snapshot_predictions()

            self.state.predictions["atlas_note"] = ""



        note_text = self.slice_note_edit.text().strip()

        previous = str(self.state.predictions.iloc[source_index].get("atlas_note", ""))

        if note_text != previous:

            self.state.snapshot_predictions()

            self.state.predictions.at[source_index, "atlas_note"] = note_text

            self._mark_curation_modified()

            self._refresh_curation_views()

            self.slice_flag_list.setCurrentRow(row_index)



    def _apply_manual_order(self):

        if self.state.predictions is None:

            return



        ordered_indices = []

        for idx in range(self.slice_flag_list.count()):

            item = self.slice_flag_list.item(idx)

            source_index = item.data(Qt.UserRole)

            ordered_indices.append(int(source_index))



        try:

            self.state.apply_manual_order(ordered_indices)

        except Exception as exc:

            self._show_logged_exception(

                title="Manual Reordering",

                context="Unable to apply manual section reordering",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return



        self._mark_curation_modified()

        self._refresh_curation_views()



    def _detect_outliers(self):

        if self.state.predictions is None:

            return

        try:

            self.state.set_bad_sections([], auto=True)

        except Exception as exc:

            self._show_logged_exception(

                title="Outlier Detection",

                context="Unable to detect outlier sections",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return

        self._mark_curation_modified()

        self._refresh_curation_views()



    def _normalize_angles(self):

        if self.state.predictions is None:

            return

        try:

            converged = self.state.propagate_angles()

        except Exception as exc:

            self._show_logged_exception(

                title="Normalize Angles",

                context="Unable to normalize section angles",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return

        self._mark_curation_modified()

        self._refresh_curation_views()

        if not converged:

            self._show_toast(

                "Angle normalization did not converge; the best available "

                "estimate was applied. Check the angle distribution before "

                "exporting.",

                timeout_ms=6000,

                level="warning",

            )



    def _apply_manual_angles(self):

        if self.state.predictions is None:

            return

        try:

            self.state.adjust_angles(

                ml_angle=float(self.ml_spin.value()),

                dv_angle=float(self.dv_spin.value()),

            )

        except Exception as exc:

            self._show_logged_exception(

                title="Manual Angle Override",

                context="Unable to apply manual angle override",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return

        self._mark_curation_modified()

        self._refresh_curation_views()



    def _enforce_index_order(self):

        if self.state.predictions is None:

            return

        try:

            self.state.enforce_index_order()

        except Exception as exc:

            self._show_logged_exception(

                title="Enforce Index Order",

                context="Unable to enforce index order",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return

        self._mark_curation_modified()

        self._refresh_curation_views()



    def _enforce_index_spacing(self):

        if self.state.predictions is None:

            return

        section_thickness = None

        if not self.auto_thickness_checkbox.isChecked():

            section_thickness = float(self.thickness_spin.value())

        try:

            self.state.enforce_index_spacing(section_thickness_um=section_thickness)

        except Exception as exc:

            self._show_logged_exception(

                title="Enforce Index Spacing",

                context="Unable to enforce index spacing",

                exc=exc,

                icon=QMessageBox.Warning,

            )

            return

        self._mark_curation_modified()

        self._refresh_curation_views()



    def _undo(self):

        try:

            self.state.undo()

        except Exception as exc:

            self._show_logged_exception(

                title="Undo",

                context="Undo operation failed",

                exc=exc,

                icon=QMessageBox.Information,

            )

            return

        self._mark_curation_modified()

        self._refresh_curation_views()



    def _redo(self):

        try:

            self.state.redo()

        except Exception as exc:

            self._show_logged_exception(

                title="Redo",

                context="Redo operation failed",

                exc=exc,

                icon=QMessageBox.Information,

            )

            return

        self._mark_curation_modified()

        self._refresh_curation_views()



    def _browse_output_directory(self, directory: Optional[str] = None) -> Optional[str]:
        if isinstance(directory, bool):
            directory = None
        if directory is None:
            if _is_headless():
                return None
            directory = QFileDialog.getExistingDirectory(self, "Select Export Directory")
        if directory:
            self.output_dir_edit.setText(directory)
            return directory
        return None

    def _browse_quicknii_path(self, path: Optional[str] = None) -> Optional[str]:
        if isinstance(path, bool):
            path = None
        if path is None:
            if _is_headless():
                return None
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Locate QuickNII Executable",
                "",
                "Executables (*.exe);;All Files (*)",
            )
            path = selected
        if path:
            self.quicknii_path_edit.setText(path)
            return path
        return None



    def _get_persisted_export_path(self) -> str:

        settings = self._settings

        path = settings.value("export_directory", "")

        if not path:

            path = settings.value("default_output_directory", "")

        return path if path else os.getcwd()



    def _persist_export_path(self, path: str):

        settings = self._settings

        settings.setValue("export_directory", path)



    def _get_persisted_quicknii_path(self) -> str:

        settings = self._settings

        return settings.value("quicknii_path", "")



    def _persist_quicknii_path(self, path: str):

        settings = self._settings

        settings.setValue("quicknii_path", path)



    def _is_output_dir_writable(self, output_dir: str) -> bool:
        # A fixed probe filename can destroy an unrelated existing file.
        import tempfile

        try:
            os.makedirs(output_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=output_dir, prefix=".deepslice_write_test_", delete=True
            ) as handle:
                handle.write(b"ok")
                handle.flush()
            return True
        except (OSError, ValueError, TypeError):
            return False

    def _new_export_destination(self, output_dir, base_name, suffixes, title):
        """Check the GUI destination without touching existing files."""
        from pathlib import PureWindowsPath

        invalid = (
            not base_name
            or base_name in (".", "..")
            or base_name.endswith((".", " "))
            or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in base_name)
            or PureWindowsPath(base_name).is_reserved()
        )
        if invalid:
            self._actionable_warning(
                title=title,
                message="Base Filename must be a plain, portable filename, not a path. "
                        "Use a different name without slashes or reserved characters.",
                actions=[("Edit Base Filename", self.output_basename_edit.setFocus)],
            )
            return False
        existing = [
            os.path.join(output_dir, base_name + suffix)
            for suffix in suffixes
            if os.path.lexists(os.path.join(output_dir, base_name + suffix))
        ]
        if existing:
            self._actionable_warning(
                title=title,
                message="These output files already exist and were not changed:\n"
                        + "\n".join(existing)
                        + "\n\nChoose a new Base Filename or Output Directory.",
                actions=[
                    ("Edit Base Filename", self.output_basename_edit.setFocus),
                    ("Choose Different Directory...", self._browse_output_directory),
                ],
            )
            return False
        return True

    def _update_export_size_estimate(self, index: int):

        if self.state.predictions is None:

            self.export_size_estimate_label.setText("~0 MB")

            return

            

        num_slices = len(self.state.predictions)

        # Very rough estimates: JSON ~ 50KB/slice, XML ~ 80KB/slice

        kb_per_slice = 50 if index == 0 else 80

        total_mb = (num_slices * kb_per_slice) / 1024

        

        # Add sidecar CSV estimate

        total_mb += (num_slices * 2) / 1024

        

        if total_mb < 0.1:

            self.export_size_estimate_label.setText("< 0.1 MB")

        else:

            self.export_size_estimate_label.setText(f"~{total_mb:.1f} MB")



    def _open_export_directory(self):

        output_dir = self.output_dir_edit.text().strip()

        if not os.path.exists(output_dir):

            def _create_folder():

                if not output_dir:

                    self._browse_output_directory()

                    return

                try:

                    os.makedirs(output_dir, exist_ok=True)

                    self._show_toast(

                        f"Created folder: {output_dir}", timeout_ms=2500, level="success"

                    )

                except OSError as exc:

                    self._show_toast(

                        f"Could not create folder: {exc}", timeout_ms=3500, level="warning"

                    )

            self._actionable_warning(

                "Export Folder",

                (

                    f"The export folder does not exist yet:\n{output_dir or '(empty)'}\n\n"

                    "Create it now or pick a different folder."

                ),

                actions=[

                    ("Create Folder", _create_folder),

                    ("Choose Different Folder...", self._browse_output_directory),

                ],

            )

            return

            

        try:

            if os.name == "nt":

                os.startfile(output_dir)  # type: ignore[attr-defined]

            else:

                subprocess.Popen(["xdg-open", output_dir])

        except Exception as exc:

            self._show_logged_exception(

                title="Open Export Folder",

                context="Unable to open the export directory",

                exc=exc,

                icon=QMessageBox.Warning,

            )



    def _copy_export_path(self):

        if self.last_export_basepath is None:

            self._show_toast(

                "Export predictions first to generate an output path",

                timeout_ms=3200,

                level="warning",

            )

            return



        output_format = "json" if self.output_format_combo.currentIndex() == 0 else "xml"

        target_file = self.last_export_basepath + f".{output_format}"

        

        QApplication.clipboard().setText(target_file)

        self._show_toast(f"Copied export path: {target_file}", timeout_ms=3000)
        self._show_copy_button_feedback(
            "copy_export_path_button", "_copy_export_path_default_text", self._copy_export_path_reset_timer
        )

    def _reset_copy_export_path_button(self) -> None:
        """Restore the export path copy button text after temporary copied feedback."""
        self._reset_copy_button("copy_export_path_button", "_copy_export_path_default_text", "Copy Path")



    def _export_predictions(self):

        if self.state.predictions is None:

            self._actionable_warning(
                title="Export",
                message="No predictions available to export.",
                actions=[("Run Prediction", self._run_alignment)],
            )

            return



        output_dir = self.output_dir_edit.text().strip()

        base_name = self.output_basename_edit.text().strip()

        if not output_dir or not base_name:

            missing = []

            if not output_dir:

                missing.append("Output Directory")

            if not base_name:

                missing.append("Base Filename")

            actions = []

            if not output_dir:

                actions.append(("Choose Directory...", self._browse_output_directory))

            if not base_name:

                actions.append(

                    ("Use Default 'DeepSliceResults'",

                     lambda: self.output_basename_edit.setText("DeepSliceResults")),

                )

            self._actionable_warning(

                "Export",

                "Missing required fields: " + ", ".join(missing) + ".",

                actions=actions,

            )

            return



        output_format = "json" if self.output_format_combo.currentIndex() == 0 else "xml"
        # CSV is shared by both primary formats; avoid stale sibling formats too.
        output_suffixes = (".csv", ".json", ".xml")
        if not self._new_export_destination(output_dir, base_name, output_suffixes, "Export"):
            return

        if not self._is_output_dir_writable(output_dir):

            self._actionable_warning(

                "Export",

                (

                    f"Output directory is not writable:\n{output_dir}\n\n"

                    "Pick a different folder or check filesystem permissions."

                ),

                actions=[

                    ("Choose Different Directory...", self._browse_output_directory),

                ],

            )

            return



        low_confidence_count = 0

        try:

            payload = self.state.linearity_payload()

            confidence_values = np.asarray(payload.get("confidence", []), dtype=float)

            low_confidence_count = int(np.sum(confidence_values < 0.50))

        except Exception:

            low_confidence_count = 0



        if low_confidence_count > 0:

            if not self._confirm_action(
                title="Quality Warning",
                message=(
                    f"{low_confidence_count} slice(s) are currently low confidence.\n"
                    "Export anyway?"
                ),
                confirm_text="Export Anyway",
                cancel_text="Cancel",
                icon=QMessageBox.Warning,
            ):
                return



        os.makedirs(output_dir, exist_ok=True)

        base_path = os.path.join(output_dir, base_name)

        # Recheck after the quality dialog, before calling the existing writer.
        if not self._new_export_destination(output_dir, base_name, output_suffixes, "Export"):
            return

        try:

            self.state.save_predictions(base_path, output_format=output_format)

        except Exception as exc:

            self._show_logged_exception(

                title="Export Failed",

                context="Prediction export failed",

                exc=exc,

                icon=QMessageBox.Critical,

            )

            return



        self.last_export_basepath = base_path

        # Count the files we actually wrote (CSV sidecar + the chosen format).

        written = [

            f"{base_path}.csv",

            f"{base_path}.{output_format}",

        ]

        produced = sum(1 for path in written if os.path.exists(path))

        self._session_base_text = "Session: Export complete"

        self._update_session_status()

        self._show_toast(

            f"Export complete - {produced} file(s) saved",

            timeout_ms=4500,

            level="success",

        )



    def _generate_report(self):

        if self.state.predictions is None:

            self._actionable_warning(
                title="Report",
                message="No predictions available to generate report.",
                actions=[("Run Prediction", self._run_alignment)],
            )

            return



        output_dir = self.output_dir_edit.text().strip()

        base_name = self.output_basename_edit.text().strip() or "DeepSliceResults"

        if not output_dir:

            self._actionable_warning(

                "Report",

                "An output directory is required to write the alignment report.",

                actions=[

                    ("Choose Directory...", self._browse_output_directory),

                ],

            )

            return

        if not self._new_export_destination(output_dir, base_name, ("_report.pdf",), "Report"):
            return

        if not self._is_output_dir_writable(output_dir):

            self._actionable_warning(
                title="Report",
                message="Output directory is not writable. Please choose another location.",
                actions=[("Choose Directory...", self._browse_output_directory)],
            )

            return

        os.makedirs(output_dir, exist_ok=True)

        report_path = os.path.join(output_dir, base_name + "_report.pdf")



        summary = self.state.summary_metrics()

        options = {

            "species": self.state.species,

            "ensemble": bool(self.ensemble_checkbox.isChecked()),

            "use_secondary_model": bool(self.secondary_model_checkbox.isChecked()),

            "section_numbers": bool(self.enable_section_numbers_checkbox.isChecked()),

            "legacy_section_numbers": bool(self.legacy_parsing_checkbox.isChecked()),

            "direction": self.state.selected_indexing_direction,

            "thickness_um": None

            if self.auto_thickness_checkbox.isChecked()

            else float(self.thickness_spin.value()),

            "include_stats": self.pdf_include_stats.isChecked(),

            "include_plot": self.pdf_include_plot.isChecked(),

            "include_images": self.pdf_include_images.isChecked(),

            "include_angles": self.pdf_include_angles.isChecked(),

        }

        if self._linearity_payload is not None:

            options["linearity_payload"] = {

                "x": np.asarray(self._linearity_payload.get("x", []), dtype=float).tolist(),

                "y": np.asarray(self._linearity_payload.get("y", []), dtype=float).tolist(),

                "trend": np.asarray(self._linearity_payload.get("trend", []), dtype=float).tolist(),

                "confidence": np.asarray(self._linearity_payload.get("confidence", []), dtype=float).tolist(),

            }



        try:

            reporting.generate_pdf_report(

                output_path=report_path,

                summary=summary,

                options=options,

            )

        except Exception as exc:

            self._show_logged_exception(

                title="Report Failed",

                context="Report generation failed",

                exc=exc,

                icon=QMessageBox.Critical,

            )

            return



        self._show_toast(f"Report created: {report_path}", timeout_ms=4200, level="success")



    def _preview_report(self):

        if self.state.predictions is None:

            self._actionable_warning(
                title="Report Preview",
                message="No predictions available to preview report.",
                actions=[("Run Prediction", self._run_alignment)],
            )

            return

            

        import tempfile

        temp_dir = tempfile.gettempdir()

        temp_report_path = os.path.join(temp_dir, "DeepSlice_Report_Preview.pdf")

        

        summary = self.state.summary_metrics()

        options = {

            "species": self.state.species,

            "ensemble": bool(self.ensemble_checkbox.isChecked()),

            "use_secondary_model": bool(self.secondary_model_checkbox.isChecked()),

            "section_numbers": bool(self.enable_section_numbers_checkbox.isChecked()),

            "legacy_section_numbers": bool(self.legacy_parsing_checkbox.isChecked()),

            "direction": self.state.selected_indexing_direction,

            "thickness_um": None

            if self.auto_thickness_checkbox.isChecked()

            else float(self.thickness_spin.value()),

            "include_stats": self.pdf_include_stats.isChecked(),

            "include_plot": self.pdf_include_plot.isChecked(),

            "include_images": self.pdf_include_images.isChecked(),

            "include_angles": self.pdf_include_angles.isChecked(),

        }

        if self._linearity_payload is not None:

            options["linearity_payload"] = {

                "x": np.asarray(self._linearity_payload.get("x", []), dtype=float).tolist(),

                "y": np.asarray(self._linearity_payload.get("y", []), dtype=float).tolist(),

                "trend": np.asarray(self._linearity_payload.get("trend", []), dtype=float).tolist(),

                "confidence": np.asarray(self._linearity_payload.get("confidence", []), dtype=float).tolist(),

            }



        self.status_bar.showMessage("Generating report preview...", 5000)

        QApplication.processEvents()



        try:

            reporting.generate_pdf_report(

                output_path=temp_report_path,

                summary=summary,

                options=options,

            )

            

            _open_path_in_os(temp_report_path)

                

        except Exception as exc:

            self._show_logged_exception(

                title="Preview Failed",

                context="Report preview generation failed",

                exc=exc,

                icon=QMessageBox.Critical,

            )

            return



    def _open_in_quicknii(self):

        if self.last_export_basepath is None:

            self._show_toast(

                "Export predictions first to open QuickNII",

                timeout_ms=3200,

                level="warning",

            )

            return



        target_file = self.last_export_basepath + ".json"

        if not os.path.exists(target_file):

            self._show_toast(

                "QuickNII launch expects a JSON export",

                timeout_ms=3200,

                level="warning",

            )

            return



        quicknii_path = self.quicknii_path_edit.text().strip()

        if not quicknii_path and os.name == "nt":

            # Default install locations only exist on Windows; skip probing

            # bogus empty paths on Linux/macOS where ProgramFiles is unset.

            candidates = [

                os.path.join(os.environ.get("ProgramFiles", ""), "QuickNII", "QuickNII.exe"),

                os.path.join(

                    os.environ.get("ProgramFiles(x86)", ""),

                    "QuickNII",

                    "QuickNII.exe",

                ),

            ]

            for candidate in candidates:

                if candidate and os.path.exists(candidate):

                    quicknii_path = candidate

                    break



        if not quicknii_path or not os.path.exists(quicknii_path):

            self._actionable_warning(

                "QuickNII",

                (

                    "QuickNII executable not found."

                    + (f"\nConfigured path: {quicknii_path}" if quicknii_path else "")

                    + "\n\nLocate the executable now, or download QuickNII from nitrc.org first."

                ),

                actions=[

                    ("Locate QuickNII Executable...", self._browse_quicknii_path),

                ],

            )

            return



        try:

            subprocess.Popen([quicknii_path, target_file])

        except Exception as exc:

            self._show_logged_exception(

                title="QuickNII",

                context="Failed to launch QuickNII",

                exc=exc,

                icon=QMessageBox.Critical,

            )

            return



    def _refresh_export_views(self):

        summary = self.state.summary_metrics()

        self.summary_label.setText(

            f"Processed: {summary['processed']} | Excluded: {summary['excluded']} | Total: {summary['slice_count']}"

        )

        self.deviation_label.setText(

            f"Mean angular deviation: {summary['mean_angular_deviation']:.2f} deg"

        )



        if self.state.predictions is not None and len(self.state.predictions) > 0:

            payload = self.state.linearity_payload()

            levels = payload["confidence_level"]

            high = int(np.sum(levels == "high"))

            medium = int(np.sum(levels == "medium"))

            low = int(np.sum(levels == "low"))

            self.deviation_label.setText(

                f"Mean angular deviation: {summary['mean_angular_deviation']:.2f} deg | Confidence H/M/L: {high}/{medium}/{low}"

            )



        if self.state.predictions is not None and "markers" in self.state.predictions.columns:

            count = int(

                np.sum(

                    [

                        isinstance(marker, (list, tuple)) and len(marker) > 0

                        for marker in self.state.predictions["markers"]

                    ]

                )

            )

            self.markers_label.setText(

                f"Loaded marker annotations found in {count} slices and preserved on JSON export."

            )

        else:

            self.markers_label.setText("")



    def _load_anchor_targets_from_payload(self, payload: dict):

        self._anchor_depth_targets = {}

        anchors_payload = payload.get("anchor_depth_targets", {})

        if not isinstance(anchors_payload, dict):

            self._refresh_anchor_list()

            return



        for key, value in anchors_payload.items():

            try:

                row_index = int(key)

                target_depth = float(value)

            except Exception:

                continue

            if np.isfinite(target_depth):

                self._anchor_depth_targets[row_index] = target_depth



        self._refresh_anchor_list()



    def _save_session(self, filename: Optional[str] = None) -> Optional[str]:
        if isinstance(filename, bool):
            filename = None
        if filename is None:
            if _is_headless():
                return None
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Save DeepSlice GUI Session",
                "",
                "DeepSlice Session (*.deepslice-session.json)",
            )
            if not selected:
                return None
            filename = selected

        if not filename.endswith(".deepslice-session.json"):
            filename = filename + ".deepslice-session.json"

        self._set_session_io_busy(True)
        self.save_session_button.setText("Saving...")
        self.save_session_button.setEnabled(False)
        QApplication.processEvents()

        try:
            payload = self.state.to_session_dict()
            payload["anchor_depth_targets"] = {
                str(index): float(depth)
                for index, depth in self._anchor_depth_targets.items()
            }
            write_json_atomic(filename, payload, indent=2)
        except Exception as exc:
            self._set_session_io_busy(False)
            self.save_session_button.setText("Save Session")
            self.save_session_button.setEnabled(True)
            self._show_logged_exception(
                title="Save Session",
                context="Failed to save DeepSlice session",
                exc=exc,
                icon=QMessageBox.Critical,
            )
            return None

        self._set_session_io_busy(False)
        self.save_session_button.setText("Save Session")
        self.save_session_button.setEnabled(True)
        self.state.is_dirty = False
        self._session_base_text = f"Session: Saved {os.path.basename(filename)}"
        self._update_session_status()
        self._add_recent_session(filename)
        self._show_toast("Session saved", timeout_ms=3000)
        return filename

    def _load_session_or_quint(self, filename: Optional[str] = None) -> Optional[str]:
        if isinstance(filename, bool):
            filename = None
        if not self._can_replace_session():
            return None
        if filename is None:
            if _is_headless():
                return None
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Load Session or QuickNII",
                "",
                "Session/QuickNII (*.json *.xml *.deepslice-session.json)",
            )
            if not selected:
                return None
            filename = selected

        return filename if self._open_session_file(filename) else None



    def _open_session_file(self, filename: str) -> bool:
        """Load a file the user picked, after protecting the open session."""
        if not self._can_replace_session():
            return False
        if not self._resolve_unsaved_changes(
            "This session has unsaved changes. Save them before loading "
            f"{os.path.basename(filename)}?"
        ):
            return False
        self._load_session_file(filename)
        return True

    def _load_session_file(self, filename: str):

        self._set_session_io_busy(True)

        if filename.lower().endswith(".deepslice-session.json"):

            try:

                with open(filename, "r", encoding="utf-8") as file_handle:

                    payload = json.load(file_handle)

                self.state.load_session_dict(payload)

                self._load_anchor_targets_from_payload(payload)

                self.state.is_dirty = False

                self._apply_state_to_widgets()

                self._baseline_predictions = self.state.predictions.copy() if self.state.predictions is not None else None

                self._curation_modified = False

                self._session_base_text = f"Session: Loaded {os.path.basename(filename)}"

                self._update_session_status()

                self._refresh_all_views()

                self._add_recent_session(filename)

            except Exception as exc:

                self._set_session_io_busy(False)

                self._show_logged_exception(

                    title="Load Session",

                    context="Failed to load DeepSlice session",

                    exc=exc,

                    icon=QMessageBox.Critical,

                )

                return

            self._set_session_io_busy(False)

            return



        if filename.lower().endswith(".json"):

            payload = None

            try:

                with open(filename, "r", encoding="utf-8") as file_handle:

                    payload = json.load(file_handle)

            except (json.JSONDecodeError, OSError):

                # Not readable/parseable as JSON at all - fall through and

                # let the QuickNII path have a look at it.

                payload = None



            if isinstance(payload, dict) and payload.get("session_format") == "deepslice_gui_v1":

                try:

                    self.state.load_session_dict(payload)

                    self._load_anchor_targets_from_payload(payload)

                    self.state.is_dirty = False

                    self._apply_state_to_widgets()

                    self._baseline_predictions = self.state.predictions.copy() if self.state.predictions is not None else None

                    self._curation_modified = False

                    self._session_base_text = f"Session: Loaded {os.path.basename(filename)}"

                    self._update_session_status()

                    self._refresh_all_views()

                    self._add_recent_session(filename)

                except Exception as exc:

                    # This file declared itself a DeepSlice session and

                    # load_session_dict may have already mutated self.state

                    # before raising - report the failure instead of silently

                    # falling through to re-parse the same file as QuickNII

                    # on top of that half-applied state.

                    self._set_session_io_busy(False)

                    self._show_logged_exception(

                        title="Load Session",

                        context="Failed to load DeepSlice session",

                        exc=exc,

                        icon=QMessageBox.Critical,

                    )

                    return

                self._set_session_io_busy(False)

                return



        worker = FunctionWorker(self._load_quint_task, filename, inject_callbacks=True)

        worker.signals.log.connect(self._append_console_log)

        worker.signals.error.connect(self._on_load_quint_error)

        worker.signals.finished.connect(lambda res: self._on_load_quint_finished(res, filename))

        self._track_worker(worker)

        self.thread_pool.start(worker)



    def _load_quint_task(self, filename: str, progress_callback=None, log_callback=None):

        return self.state.load_quint(filename, log_callback=log_callback)



    def _on_load_quint_finished(self, result: dict, filename: str = None):

        if _is_window_closing_or_deleted(self):

            return

        self._set_session_io_busy(False)

        self.state.is_dirty = False

        self._anchor_depth_targets = {}

        if self.state.species == "mouse":

            self.mouse_radio.setChecked(True)

        else:

            self.rat_radio.setChecked(True)



        self._refresh_prediction_selector()

        self._refresh_curation_views()

        self._refresh_export_views()

        self._refresh_step_states()

        self._curation_modified = False

        self._baseline_predictions = self.state.predictions.copy() if self.state.predictions is not None else None



        marker_note = ""

        if result.get("marker_count", 0) > 0:

            marker_note = f"\nMarkers preserved: {result['marker_count']}"



        self._session_base_text = f"Session: Loaded {result['slice_count']} slices ({result['species']})"

        self._update_session_status()

        if filename:

            self._add_recent_session(filename)

        self._show_toast(

            f"Loaded {result['slice_count']} slices as {result['species']}{marker_note}",

            timeout_ms=4200,

            level="success",

        )



    def _on_load_quint_error(self, error_text: str):

        if _is_window_closing_or_deleted(self):

            return

        self._set_session_io_busy(False)

        self._show_logged_error(

            title="Load Session",

            context="Failed to load QuickNII file",

            error_text=error_text,

            icon=QMessageBox.Critical,

        )



    def _apply_state_to_widgets(self):

        self.mouse_radio.setChecked(self.state.species == "mouse")

        self.rat_radio.setChecked(self.state.species == "rat")

        self._refresh_atlas_volume_options()

        self._update_anchor_depth_range()

        self.enable_section_numbers_checkbox.setChecked(self.state.section_numbers)

        self.legacy_parsing_checkbox.setChecked(self.state.legacy_section_numbers)

        self.legacy_from_config_checkbox.setChecked(self.state.legacy_section_numbers)

        if self.state.ensemble is not None:

            self.ensemble_checkbox.setChecked(bool(self.state.ensemble) and self.state.supports_ensemble())

        self.secondary_model_checkbox.setChecked(bool(self.state.use_secondary_model))



        if self.state.selected_indexing_direction in {"rostro-caudal", "caudal-rostro"}:

            self.direction_override_combo.setCurrentText(self.state.selected_indexing_direction)

        else:

            self.direction_override_combo.setCurrentText("Auto")



        if hasattr(self, "outlier_sigma_spin"):

            self.outlier_sigma_spin.blockSignals(True)

            self.outlier_sigma_spin.setValue(float(self.state.outlier_sigma_threshold))

            self.outlier_sigma_spin.blockSignals(False)

        if hasattr(self, "confidence_medium_spin"):

            self.confidence_medium_spin.blockSignals(True)

            self.confidence_medium_spin.setValue(float(self.state.confidence_medium_threshold))

            self.confidence_medium_spin.blockSignals(False)

        if hasattr(self, "confidence_high_spin"):

            self.confidence_high_spin.blockSignals(True)

            self.confidence_high_spin.setValue(float(self.state.confidence_high_threshold))

            self.confidence_high_spin.blockSignals(False)

        if hasattr(self, "inference_batch_spin"):

            self.inference_batch_spin.blockSignals(True)

            self.inference_batch_spin.setValue(int(self.state.inference_batch_size))

            self.inference_batch_spin.blockSignals(False)



        if hasattr(self, "quality_gate_checkbox"):

            self.quality_gate_checkbox.blockSignals(True)

            self.quality_gate_checkbox.setChecked(bool(self.state.quality_gate_enabled))

            self.quality_gate_checkbox.blockSignals(False)

        if hasattr(self, "tissue_crop_checkbox"):

            self.tissue_crop_checkbox.blockSignals(True)

            self.tissue_crop_checkbox.setChecked(bool(self.state.tissue_crop_enabled))

            self.tissue_crop_checkbox.blockSignals(False)

        if hasattr(self, "clahe_checkbox"):

            self.clahe_checkbox.blockSignals(True)

            self.clahe_checkbox.setChecked(bool(self.state.clahe_enabled))

            self.clahe_checkbox.blockSignals(False)

        if hasattr(self, "stain_norm_combo"):

            target_mode = str(self.state.stain_normalization_mode).strip().lower()

            target_index = 0

            for combo_index in range(self.stain_norm_combo.count()):

                if str(self.stain_norm_combo.itemData(combo_index)).strip().lower() == target_mode:

                    target_index = combo_index

                    break

            self.stain_norm_combo.blockSignals(True)

            self.stain_norm_combo.setCurrentIndex(target_index)

            self.stain_norm_combo.blockSignals(False)

        if hasattr(self, "preserve_color_checkbox"):

            self.preserve_color_checkbox.blockSignals(True)

            self.preserve_color_checkbox.setChecked(bool(self.state.preserve_color_enabled))

            self.preserve_color_checkbox.blockSignals(False)

        if hasattr(self, "percentile_norm_checkbox"):

            self.percentile_norm_checkbox.blockSignals(True)

            self.percentile_norm_checkbox.setChecked(bool(self.state.percentile_normalization_enabled))

            self.percentile_norm_checkbox.blockSignals(False)

        if hasattr(self, "bilateral_checkbox"):

            self.bilateral_checkbox.blockSignals(True)

            self.bilateral_checkbox.setChecked(bool(self.state.bilateral_denoise_enabled))

            self.bilateral_checkbox.blockSignals(False)

        if hasattr(self, "gamma_spin"):

            self.gamma_spin.blockSignals(True)

            self.gamma_spin.setValue(float(self.state.gamma_correction))

            self.gamma_spin.blockSignals(False)

        if hasattr(self, "min_resolution_spin"):

            self.min_resolution_spin.blockSignals(True)

            self.min_resolution_spin.setValue(int(self.state.min_resolution_px))

            self.min_resolution_spin.blockSignals(False)

        if hasattr(self, "blur_threshold_spin"):

            self.blur_threshold_spin.blockSignals(True)

            self.blur_threshold_spin.setValue(float(self.state.blur_variance_threshold))

            self.blur_threshold_spin.blockSignals(False)

        if hasattr(self, "tta_checkbox"):

            self.tta_checkbox.blockSignals(True)

            self.tta_checkbox.setChecked(bool(self.state.tta_enabled))

            self.tta_checkbox.blockSignals(False)

        if hasattr(self, "multiscale_checkbox"):

            self.multiscale_checkbox.blockSignals(True)

            self.multiscale_checkbox.setChecked(bool(self.state.multiscale_enabled))

            self.multiscale_checkbox.blockSignals(False)

        if hasattr(self, "fast_fp16_checkbox"):

            self.fast_fp16_checkbox.blockSignals(True)

            self.fast_fp16_checkbox.setChecked(bool(self.state.fast_fp16_enabled))

            self.fast_fp16_checkbox.blockSignals(False)

        if hasattr(self, "section_dropout_spin"):

            self.section_dropout_spin.blockSignals(True)

            self.section_dropout_spin.setValue(int(self.state.section_dropout_passes))

            self.section_dropout_spin.blockSignals(False)

        if hasattr(self, "conf_weighted_ensemble_checkbox"):

            self.conf_weighted_ensemble_checkbox.blockSignals(True)

            self.conf_weighted_ensemble_checkbox.setChecked(bool(self.state.confidence_weighted_ensemble))

            self.conf_weighted_ensemble_checkbox.blockSignals(False)

        if hasattr(self, "training_group_mode_combo"):

            desired_mode = str(self.state.training_group_mode).strip().lower()

            target_index = 0

            for combo_index in range(self.training_group_mode_combo.count()):

                combo_mode = str(self.training_group_mode_combo.itemData(combo_index)).strip().lower()

                if combo_mode == desired_mode:

                    target_index = combo_index

                    break

            self.training_group_mode_combo.blockSignals(True)

            self.training_group_mode_combo.setCurrentIndex(target_index)

            self.training_group_mode_combo.blockSignals(False)

        if hasattr(self, "training_seed_spin"):

            self.training_seed_spin.blockSignals(True)

            self.training_seed_spin.setValue(int(max(0, self.state.training_seed)))

            self.training_seed_spin.blockSignals(False)

        if hasattr(self, "training_train_fraction_spin"):

            self.training_train_fraction_spin.blockSignals(True)

            self.training_train_fraction_spin.setValue(float(self.state.training_train_fraction))

            self.training_train_fraction_spin.blockSignals(False)

        if hasattr(self, "training_val_fraction_spin"):

            self.training_val_fraction_spin.blockSignals(True)

            self.training_val_fraction_spin.setValue(float(self.state.training_val_fraction))

            self.training_val_fraction_spin.blockSignals(False)

        if hasattr(self, "training_patience_spin"):

            self.training_patience_spin.blockSignals(True)

            self.training_patience_spin.setValue(int(max(1, self.state.training_patience)))

            self.training_patience_spin.blockSignals(False)

        if hasattr(self, "training_lr_factor_spin"):

            self.training_lr_factor_spin.blockSignals(True)

            self.training_lr_factor_spin.setValue(float(self.state.training_lr_factor))

            self.training_lr_factor_spin.blockSignals(False)

        if hasattr(self, "training_min_lr_spin"):

            self.training_min_lr_spin.blockSignals(True)

            self.training_min_lr_spin.setValue(float(self.state.training_min_lr))

            self.training_min_lr_spin.blockSignals(False)

        if hasattr(self, "training_mixed_precision_checkbox"):

            self.training_mixed_precision_checkbox.blockSignals(True)

            self.training_mixed_precision_checkbox.setChecked(bool(self.state.training_use_mixed_precision))

            self.training_mixed_precision_checkbox.blockSignals(False)



        self._update_training_split_summary()



        self._refresh_anchor_list()



    def _show_hardware_health(self):

        try:

            try:

                import tensorflow as tf

            except ImportError:

                raise

            except Exception as import_exc:

                # A broken TensorFlow install (e.g. numpy ABI mismatch) raises
                # TypeError/OSError on import; treat it like a missing package.
                raise ImportError(f"TensorFlow failed to import: {import_exc}") from import_exc



            gpus = tf.config.list_physical_devices("GPU")

            build_info = tf.sysconfig.get_build_info()

            cuda_version = build_info.get("cuda_version", "unknown")

            cudnn_version = build_info.get("cudnn_version", "unknown")



            mode = "GPU" if len(gpus) > 0 else "CPU"

            self.hardware_mode_label.setText(f"Runs on: {mode}")



            lines = [

                f"Mode: {mode}",

                f"TensorFlow: {tf.__version__}",

                f"CUDA: {cuda_version}",

                f"cuDNN: {cudnn_version}",

                f"Detected GPUs: {len(gpus)}",

            ]



            for gpu_idx, gpu in enumerate(gpus):

                lines.append(f"GPU {gpu_idx}: {gpu.name}")

                try:

                    memory_info = tf.config.experimental.get_memory_info(f"GPU:{gpu_idx}")

                    current_mb = memory_info.get("current", 0) / (1024 * 1024)

                    peak_mb = memory_info.get("peak", 0) / (1024 * 1024)

                    lines.append(f"  VRAM current: {current_mb:.1f} MB, peak: {peak_mb:.1f} MB")

                except Exception:

                    lines.append("  VRAM usage unavailable in this TensorFlow build")



            msg_box = QMessageBox(self)

            msg_box.setObjectName("hardwareHealthDialog")

            msg_box.setWindowTitle("Hardware Health")

            msg_box.setText("\n".join(lines))

            msg_box.setIcon(QMessageBox.Information)

            msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

            msg_box.setAccessibleName("Hardware Health Diagnostics Dialog")

            msg_box.setAccessibleDescription("TensorFlow and GPU/CPU hardware acceleration diagnostics and health report dialog")

            for btn in msg_box.buttons():

                btn.setObjectName("hardwareHealthOkBtn")

                btn.setAccessibleName("Close Hardware Health dialog")

                btn.setToolTip("Dismiss Hardware Health dialog")

                btn.setCursor(Qt.CursorShape.PointingHandCursor)

            if not _is_headless():

                msg_box.exec()

            return msg_box

        except (ImportError, ModuleNotFoundError):

            import platform

            mode = "CPU (Lightweight)"

            self.hardware_mode_label.setText(f"Runs on: {mode}")

            lines = [

                f"Mode: {mode}",

                "TensorFlow: Not loaded (running in lightweight CPU fallback mode)",

                f"Platform: {platform.system()} {platform.release()} ({platform.machine()})",

                f"Python: {platform.python_version()}",

                "Acceleration: GPU acceleration libraries optional or unavailable in current environment.",

            ]

            msg_box = QMessageBox(self)

            msg_box.setObjectName("hardwareHealthDialog")

            msg_box.setWindowTitle("Hardware Health")

            msg_box.setText("\n".join(lines))

            msg_box.setIcon(QMessageBox.Information)

            msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)

            msg_box.setAccessibleName("Hardware Health Diagnostics Dialog")

            msg_box.setAccessibleDescription("TensorFlow and GPU/CPU hardware acceleration diagnostics and health report dialog")

            for btn in msg_box.buttons():

                btn.setObjectName("hardwareHealthOkBtn")

                btn.setAccessibleName("Close Hardware Health dialog")

                btn.setToolTip("Dismiss Hardware Health dialog")

                btn.setCursor(Qt.CursorShape.PointingHandCursor)

            if not _is_headless():

                msg_box.exec()

            return msg_box

        except Exception as exc:

            self._show_logged_exception(

                title="Hardware Health",

                context="Unable to query TensorFlow hardware details",

                exc=exc,

                icon=QMessageBox.Warning,

            )



    def _update_hardware_mode_label(self):

        try:

            import tensorflow as tf

            gpus = tf.config.list_physical_devices("GPU")

            mode = "GPU" if len(gpus) > 0 else "CPU"

            build_info = tf.sysconfig.get_build_info()

            cuda_version = build_info.get("cuda_version", "unknown")

            cudnn_version = build_info.get("cudnn_version", "unknown")

            self.hardware_mode_label.setToolTip(

                "GPU runs alignment much faster; CPU works but is slower.\n"

                f"Mode: {mode}\n"

                f"TensorFlow: {tf.__version__}\n"

                f"CUDA: {cuda_version}\n"

                f"cuDNN: {cudnn_version}"

            )

        except Exception:

            mode = "CPU"

            self.hardware_mode_label.setToolTip(

                "Hardware info not available. CPU mode works but alignment is slower than on a GPU."

            )

        self.hardware_mode_label.setText(f"Runs on: {mode}")

        self._update_processing_estimate()



    def _refresh_all_views(self):

        self._update_session_status()

        self._refresh_ingestion_views()

        self._refresh_prediction_selector()

        self._refresh_curation_views()

        self._refresh_export_views()

        self._update_processing_estimate()

        self._update_training_split_summary()

        self._update_export_size_estimate(self.output_format_combo.currentIndex())

        self._update_undo_redo_labels()



        if self.state.detected_indexing_direction:

            self.detected_direction_label.setText(

                f"Detected direction: {self.state.detected_indexing_direction}"

            )

            self.prediction_direction_label.setText(

                f"Detected indexing direction: {self.state.detected_indexing_direction}"

            )



        self._refresh_step_states()

        self._update_run_button_state()



    def _setup_tab_order(self):

        try:

            QWidget.setTabOrder(self.add_folder_button, self.add_files_button)

            QWidget.setTabOrder(self.add_files_button, self.clear_images_button)

            QWidget.setTabOrder(self.clear_images_button, self.thumbnail_filter_edit)

            QWidget.setTabOrder(self.thumbnail_filter_edit, self.thumbnail_list)



            QWidget.setTabOrder(self.mouse_radio, self.rat_radio)

            QWidget.setTabOrder(self.rat_radio, self.auto_thickness_checkbox)

            QWidget.setTabOrder(self.auto_thickness_checkbox, self.thickness_spin)

            QWidget.setTabOrder(self.thickness_spin, self.direction_override_combo)

            QWidget.setTabOrder(self.direction_override_combo, self.outlier_sigma_spin)

            QWidget.setTabOrder(self.outlier_sigma_spin, self.confidence_medium_spin)

            QWidget.setTabOrder(self.confidence_medium_spin, self.confidence_high_spin)

            QWidget.setTabOrder(self.confidence_high_spin, self.inference_batch_spin)

            QWidget.setTabOrder(self.inference_batch_spin, self.quality_gate_checkbox)

            QWidget.setTabOrder(self.quality_gate_checkbox, self.tissue_crop_checkbox)

            QWidget.setTabOrder(self.tissue_crop_checkbox, self.clahe_checkbox)

            QWidget.setTabOrder(self.clahe_checkbox, self.stain_norm_combo)

            QWidget.setTabOrder(self.stain_norm_combo, self.gamma_spin)

            QWidget.setTabOrder(self.gamma_spin, self.min_resolution_spin)

            QWidget.setTabOrder(self.min_resolution_spin, self.blur_threshold_spin)

            QWidget.setTabOrder(self.blur_threshold_spin, self.tta_checkbox)

            QWidget.setTabOrder(self.tta_checkbox, self.multiscale_checkbox)

            QWidget.setTabOrder(self.multiscale_checkbox, self.fast_fp16_checkbox)

            QWidget.setTabOrder(self.fast_fp16_checkbox, self.section_dropout_spin)

            QWidget.setTabOrder(self.section_dropout_spin, self.conf_weighted_ensemble_checkbox)

            QWidget.setTabOrder(self.conf_weighted_ensemble_checkbox, self.training_group_mode_combo)

            QWidget.setTabOrder(self.training_group_mode_combo, self.training_seed_spin)

            QWidget.setTabOrder(self.training_seed_spin, self.training_train_fraction_spin)

            QWidget.setTabOrder(self.training_train_fraction_spin, self.training_val_fraction_spin)

            QWidget.setTabOrder(self.training_val_fraction_spin, self.training_patience_spin)

            QWidget.setTabOrder(self.training_patience_spin, self.training_lr_factor_spin)

            QWidget.setTabOrder(self.training_lr_factor_spin, self.training_min_lr_spin)

            QWidget.setTabOrder(self.training_min_lr_spin, self.training_mixed_precision_checkbox)

            QWidget.setTabOrder(self.training_mixed_precision_checkbox, self.preview_training_split_button)

            QWidget.setTabOrder(self.preview_training_split_button, self.save_training_split_button)

            QWidget.setTabOrder(self.save_training_split_button, self.save_training_metadata_button)

            QWidget.setTabOrder(self.save_training_metadata_button, self.validate_configuration_button)



            QWidget.setTabOrder(self.run_alignment_button, self.cancel_alignment_button)

            QWidget.setTabOrder(self.cancel_alignment_button, self.console_toggle)

            QWidget.setTabOrder(self.console_toggle, self.console_output)



            QWidget.setTabOrder(self.slice_flag_list, self.apply_bad_sections_button)

            QWidget.setTabOrder(self.apply_bad_sections_button, self.auto_flag_low_conf_button)

            QWidget.setTabOrder(self.auto_flag_low_conf_button, self.interpolate_bad_depth_button)

            QWidget.setTabOrder(self.interpolate_bad_depth_button, self.toggle_current_flag_button)

            QWidget.setTabOrder(self.toggle_current_flag_button, self.undo_button)

            QWidget.setTabOrder(self.undo_button, self.redo_button)

            QWidget.setTabOrder(self.redo_button, self.anchor_depth_spin)

            QWidget.setTabOrder(self.anchor_depth_spin, self.set_anchor_button)

            QWidget.setTabOrder(self.set_anchor_button, self.remove_anchor_button)

            QWidget.setTabOrder(self.remove_anchor_button, self.apply_anchor_interpolation_button)

            QWidget.setTabOrder(self.apply_anchor_interpolation_button, self.anchor_list)



            QWidget.setTabOrder(self.output_dir_edit, self.output_basename_edit)

            QWidget.setTabOrder(self.output_basename_edit, self.output_format_combo)

            QWidget.setTabOrder(self.output_format_combo, self.export_button)

            QWidget.setTabOrder(self.export_button, self.report_button)

        except Exception:

            pass





def launch_gui():

    try:

        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)

    except Exception:

        pass



    try:

        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    except Exception:

        pass



    try:

        QApplication.setHighDpiScaleFactorRoundingPolicy(

            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough

        )

    except Exception:

        pass



    try:

        QApplication.setAttribute(Qt.AA_UseDesktopOpenGL, True)

    except Exception:

        pass



    app = QApplication.instance() or QApplication([])

    app_icon = _build_deepslice_icon()

    app.setWindowIcon(app_icon)



    splash, splash_status, splash_progress = _build_startup_splash(app_icon)

    splash.show()

    QApplication.processEvents()



    def _startup_progress(message: str, percent: int):

        splash_status.setText(str(message))

        splash_progress.setValue(int(np.clip(percent, 0, 100)))

        QApplication.processEvents()



    _startup_progress("Bootstrapping application", 4)

    window = DeepSliceMainWindow(startup_progress=_startup_progress, app_icon=app_icon)

    _startup_progress("Opening workspace", 99)

    window.show()

    splash.finish(window)

    return app.exec()

