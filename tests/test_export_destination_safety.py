"""Real Export button tests with artificial, prealigned sections."""
from pathlib import Path
import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication
from DeepSlice.gui.main_window import DeepSliceMainWindow
from scripts.create_synthetic_demo import create_demo


@pytest.fixture
def workspace(qapp, tmp_path, monkeypatch):
    session, expected = create_demo(tmp_path / "practice")
    win = DeepSliceMainWindow()
    warnings = []
    monkeypatch.setattr(win, "_actionable_warning",
                        lambda *args, **kwargs: warnings.append(kwargs.get("message", args[1] if len(args) > 1 else "")))
    win.trigger_load_session(str(session))
    win.stack.setCurrentIndex(4)
    output = tmp_path / "results"
    output.mkdir()
    win.output_dir_edit.setText(str(output))
    win.output_basename_edit.setText("alignment")
    yield win, output, expected, warnings
    win.close()
    win.deleteLater()


@pytest.mark.parametrize("filename", ["../outside", r"C:\\other", "path/sub", ".", "..", "NUL", "a?", "trailing."])
def test_export_rejects_nonportable_basename(workspace, filename, monkeypatch):
    win, output, _, warnings = workspace
    monkeypatch.setattr(win.state, "save_predictions", lambda *a, **k: pytest.fail("Unsafe export invoked"))
    win.output_basename_edit.setText(filename)
    win.export_button.click()
    assert "plain, portable filename" in warnings[-1]
    assert not list(output.iterdir())


@pytest.mark.parametrize("extension", [".csv", ".json", ".xml"])
def test_preexisting_result_keeps_bytes_and_no_other_output(workspace, extension, monkeypatch):
    win, output, _, warnings = workspace
    prior = output / ("alignment" + extension)
    prior.write_bytes(b"keep this existing result")
    monkeypatch.setattr(win.state, "save_predictions", lambda *a, **k: pytest.fail("Collision reached writer"))
    win.export_button.click()
    assert str(prior) in warnings[-1]
    assert prior.read_bytes() == b"keep this existing result"
    assert list(output.iterdir()) == [prior]


def test_real_retry_writes_new_pair_and_preserves_probe_file(workspace):
    win, output, expected, warnings = workspace
    probe = output / ".deepslice_write_test"
    probe.write_bytes(b"unrelated file")
    old = output / "alignment.csv"
    old.write_bytes(b"previous output")
    win.export_button.click()
    assert warnings and old.read_bytes() == b"previous output"
    win.output_basename_edit.setText("fresh")
    win.export_button.click()
    assert win.last_export_basepath == str(output / "fresh")
    actual = pd.read_csv(output / "fresh.csv")
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)
    assert (output / "fresh.json").is_file()
    assert probe.read_bytes() == b"unrelated file"
    assert old.read_bytes() == b"previous output"
    assert sorted(p.name for p in output.iterdir()) == [
        ".deepslice_write_test", "alignment.csv", "fresh.csv", "fresh.json"
    ]


def test_pdf_collision_stops_before_generation(workspace, monkeypatch):
    from DeepSlice.gui import reporting
    win, output, _, warnings = workspace
    old = output / "alignment_report.pdf"
    old.write_bytes(b"prior report")
    monkeypatch.setattr(reporting, "generate_pdf_report", lambda *a, **k: pytest.fail("Collision reached report writer"))
    win.report_button.click()
    assert str(old) in warnings[-1]
    assert old.read_bytes() == b"prior report"


def test_collision_during_quality_confirmation_preserves_new_file(workspace, monkeypatch):
    win, output, _, warnings = workspace
    monkeypatch.setattr(win.state, "linearity_payload", lambda: {"confidence": [0.2]})
    def confirm(**kwargs):
        (output / "alignment.csv").write_bytes(b"arrived during confirmation")
        return True
    monkeypatch.setattr(win, "_confirm_action", confirm)
    monkeypatch.setattr(win.state, "save_predictions", lambda *a, **k: pytest.fail("Collision reached writer"))
    win.export_button.click()
    assert "already exist" in warnings[-1]
    assert (output / "alignment.csv").read_bytes() == b"arrived during confirmation"
    assert not (output / "alignment.json").exists()
