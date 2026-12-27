"""Smoke the installed desktop on Windows without downloading model weights.

The alignment is synthetic, and verifies GUI startup, export wiring and
QuickNII file serialization only; it is not an inference or accuracy test.
"""
import os
from pathlib import Path
import tempfile
import traceback

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pandas as pd
import tensorflow as tf
from create_synthetic_demo import create_demo
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication

import DeepSlice
from DeepSlice.gui.app import main
from DeepSlice.gui.main_window import DeepSliceMainWindow
from DeepSlice.read_and_write.QuickNII_functions import read_QUINT_JSON, read_QuickNII_XML


def capture_screen(window, filename):
    output = os.environ.get("DEEPSLICE_SMOKE_SCREENSHOTS")
    if output:
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        pixmap = window.grab()
        assert not pixmap.isNull() and pixmap.save(str(directory / filename))
        print("Saved offscreen synthetic screenshot:", filename, flush=True)


def run_smoke():
    assert "site-packages" in Path(DeepSlice.__file__).parts, DeepSlice.__file__
    print("Installed package:", DeepSlice.__file__, flush=True)
    print("TensorFlow:", tf.__version__, flush=True)
    app = QApplication([])
    with tempfile.TemporaryDirectory(prefix="deepslice-smoke-") as directory:
        root = Path(directory)
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(root))
        poll = QTimer()
        poll.setInterval(100)
        result = {"finished": False}

        def verify_window():
            windows = [w for w in app.topLevelWidgets()
                       if isinstance(w, DeepSliceMainWindow) and w.isVisible()]
            if not windows:
                return
            poll.stop()
            try:
                window = windows[0]
                assert window.select_species("mouse")
                assert window.page_count == 5
                session, expected = create_demo(root / "practice")
                names = expected["Filenames"].tolist()
                assert window.trigger_load_session(str(session)) == str(session)
                assert window.state.predictions is not None
                assert window.state.predictions["Filenames"].tolist() == names
                assert len(window.state.image_paths) == 3
                assert all(Path(path).is_file() for path in window.state.image_paths)
                window.stack.setCurrentIndex(0)
                QApplication.processEvents()
                capture_screen(window, "01-synthetic-ingestion-offscreen.png")
                window.stack.setCurrentIndex(4)
                QApplication.processEvents()
                columns = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]
                window.output_dir_edit.setText(str(root))
                for index, suffix in [(0, "json"), (1, "xml")]:
                    window.output_basename_edit.setText("alignment_" + suffix)
                    window.output_format_combo.setCurrentIndex(index)
                    window.export_button.click()
                    base = root / ("alignment_" + suffix)
                    csv = pd.read_csv(base.with_suffix(".csv"))
                    assert csv["Filenames"].tolist() == names
                    data_path = base.with_suffix("." + suffix)
                    assert data_path.stat().st_size > 0
                    if suffix == "json":
                        parsed, target = read_QUINT_JSON(str(data_path))
                        assert target == "ABA_Mouse_CCFv3_2017_25um.cutlas"
                    else:
                        parsed = read_QuickNII_XML(str(data_path))
                    assert parsed["Filenames"].tolist() == names
                    np.testing.assert_allclose(parsed[columns], expected[columns], rtol=1e-6, atol=1e-6)
                    assert parsed["nr"].astype(int).tolist() == [1, 2, 3]
                    print("Verified GUI export:", suffix, "and CSV, 3 aligned sections", flush=True)
                    previous = {p: p.read_bytes() for p in (base.with_suffix(".csv"), data_path)}
                    # Attempt the same export via the actual button again;
                    # inspect its headless warning while keeping both files.
                    warnings = []
                    original_warning = window._actionable_warning
                    window._actionable_warning = lambda *a, **k: warnings.append(k.get("message", ""))
                    try:
                        window.export_button.click()
                    finally:
                        window._actionable_warning = original_warning
                    assert warnings and "already exist" in warnings[-1]
                    assert all(p.read_bytes() == before for p, before in previous.items())
                    print("Verified existing pair preserved:", suffix, flush=True)
                QApplication.processEvents()
                capture_screen(window, "02-synthetic-export-offscreen.png")
                result["finished"] = True
                app.exit(0)
            except Exception:
                traceback.print_exc()
                app.exit(1)

        poll.timeout.connect(verify_window)
        poll.start()
        QTimer.singleShot(90000, lambda: app.exit(2))
        code = main()
        assert code == 0 and result["finished"], f"Desktop smoke exited {code}"


if __name__ == "__main__":
    run_smoke()
