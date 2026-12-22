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
from PIL import Image
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication

import DeepSlice
from DeepSlice.gui.app import main
from DeepSlice.gui.main_window import DeepSliceMainWindow
from DeepSlice.read_and_write.QuickNII_functions import read_QUINT_JSON, read_QuickNII_XML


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
                names = ["section_s001.png", "section_s002.png", "section_s003.png"]
                for name in names:
                    Image.new("RGB", (1024, 640), "white").save(root / name)
                window.state.set_images([str(root / name) for name in names])
                window.state.predictions = pd.DataFrame({
                    "Filenames": names, "nr": [1, 2, 3],
                    "height": [640] * 3, "width": [1024] * 3,
                    "ox": [481.1, 482.2, 483.3], "oy": [310., 300., 290.],
                    "oz": [333., 334., 335.],
                    "ux": [-502., -501.5, -503.1], "uy": [.70, .72, .71],
                    "uz": [9.8, 10.1, 9.6],
                    "vx": [-8.1, -8., -8.3], "vy": [1.30, 1.31, 1.29],
                    "vz": [-381., -380.5, -381.4],
                })
                expected = window.state.predictions.copy()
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
