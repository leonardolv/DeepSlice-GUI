# Agent Task Log — Continuous Improvement

Shared continuity file for automated maintenance runs. Multiple agents may

work this file; always append, never overwrite another agent's entries.



This file is the coordination point for the recurring maintenance task only.

`CHANGELOG.md` remains the repo's own release log — record new maintenance work

here.



## In Progress
- 2027-01-02T20:50Z | Claude | SCI-20270102-mouse-center | claude/bold-cray-x2sxze | base fed0ff8 | RUN-20270102T2032Z-claude. Mouse section depths are read at the wrong point of the atlas.
  - **Problem**: depths of mouse sections were read at x = 264, z = 228. QuickNII's axes are left-right (456), front-back (528) and up-down (320), so the middle is x = 228, z = 160. For a section tilted 10 degrees from top to bottom the depth was about 300 um off. Flat sections were right.
  - **Root cause**: commit bdd226ea (2026-04-15) replaced (456, 0, 320) with a table that lists the mouse axes in the wrong order.
  - **Affected**: the depth shown, anchors, Interpolate Flagged Depths, Enforce Index Order and Spacing, and the weights in Normalize Angles. Rat is not affected.
  - **Fix**: the order in `ATLAS_DIMS` in `depth_estimation.py`. File formats do not change.
  - **Verification**: `tests/test_brain_center_depth.py` solves the image corners directly, for tilted sections and for the example brain. Equal to published DeepSlice 1.3.1 for 2,000 random planes. Full suite: see the PR.
  - **Not checked**: real predictions, Windows.
<!-- RESUME: a run other than RUN-20270102T2032Z-claude reviews the PR, because it changes depths. -->


## Completed

- 2027-01-02T00:20Z | Claude | GUI-20270102-depth-by-number | claude/bold-cray-pg0v31 | base f453ff8 | Filling depths ignores missing section numbers and gives wrong positions. See GUI log. [Reconciled 2027-01-02 by Claude: PR #90 reviewed by a second run and merged]

### 2026-12-30T15:14:00Z - Clean up unused imports and variables across training utilities and tests (Antigravity)
- **Problem**: `DeepSlice/training/training_utils.py` and 10 test files contained 49 unused imports and unused local variables (`F401`, `F841`), including an unasserted `initial_theme` variable in `tests/test_ui_accessibility_and_startup.py`.
- **Changes**: Removed the unused imports/assignments and turned `initial_theme` into a theme-toggle round-trip assertion. See `GUI_UX_TASK_LOG.md`.
- **Validation**: `ruff check DeepSlice tests --select F401,F841,F821,F822,F823,E9,F63,F7,B023,F811` passed (`All checks passed!`); `pytest` across all 8 runnable affected test files -> `154 passed, 1 skipped` (`QT_QPA_PLATFORM=offscreen`).

### 2026-12-28T20:21:00Z - Guard OS file/folder openers in headless runs and unify export directory launch (Antigravity)
- **Problem**: `_open_path_in_os()` and `_open_export_directory()` in `DeepSlice/gui/main_window.py` lacked `_is_headless()` guards, and `_open_export_directory()` duplicated Windows/Linux launcher code without macOS support.
- **Changes**: Added `_is_headless()` guard in `_open_path_in_os()`, routed `_open_export_directory()` through `_open_path_in_os()`, and added `test_open_path_in_os_and_export_directory_headless_guards` in `tests/test_ui_accessibility_and_startup.py`. See `GUI_UX_TASK_LOG.md`.
- **Validation**: `ruff` (`F821,F822,F823,E9,F63,F7,B023,F811`) passed; `pytest tests/test_ui_accessibility_and_startup.py` -> `41 passed`; full `pytest tests/` -> `673 passed, 10 skipped`.

- 2026-12-22 UTC | Dot | GUI-20261222-export-destination | base 7fe6e0ce | Implementation and local validation complete (668 passed, 9 skipped; late collision separately passed). Exact remote CI pending; see GUI log.
### 2026-12-23T22:28:00Z - Fit Add Images ingestion page to 1280x650 viewport without horizontal overflow (Antigravity)
- **Problem**: `test_page_fits_a_laptop_and_shows_the_table` failed under Windows offscreen Qt (`418 == 0`) because wide ingestion checkboxes, content-sized combos, and thumbnail header controls forced the splitter wider than 1280 px.
- **Changes**: Updated `DropArea` and `_build_ingestion_page()` in `DeepSlice/gui/main_window.py` (inline drop icon + wrapped title, concise checkbox text with full tooltips, `AdjustToMinimumContentsLengthWithIcon` on orientation/sort combos, dedicated filter row below `Thumbnails`, and hiding empty `ingestion_warning_label`). See `GUI_UX_TASK_LOG.md`.
- **Validation**: `ruff` (`F821,F822,F823,E9,F63,F7,B023,F811`) passed; `pytest tests/test_add_images_page.py tests/test_top_bar_min_width.py` -> `12 passed`; full `pytest tests/` -> `656 passed, 9 skipped`.

### 2026-11-07 UTC - set_global_seed no longer swallows TensorFlow/Keras seeding failures
Status: **done** (Claude)
- Root cause: `training_utils.set_global_seed` wrapped both TF seeding calls in bare `except Exception: pass`, so a failure to seed (not just TF being absent) silently produced non-reproducible training while the function still returned the seed.
- Fix: only `ImportError` (TF optional) is silent; any other failure logs a warning naming the seed and error. Added two tests in `tests/test_training_utils.py` (warning logged on Keras failure; silent when TF missing); the first failed before the fix.
- Validation: `pytest tests/test_training_utils.py tests/test_training_pipeline.py` 47 passed. Full suite: 3 pre-existing failures in `test_neural_network_utils.py` caused by scikit-image missing in this sandbox (unrelated). Ruff findings (67) are pre-existing, none introduced.

### 2026-12-22T00:45Z - GUI-20261222-DS1 (Claude): Add images table no longer mixes up section numbers. Details in GUI_UX_TASK_LOG.md. PR open, not merged.
- 2026-12-21 UTC (Claude): GUI-20261221-DS1, unsaved-work guard, QuickNII review unlock and top-bar wrapping - see `GUI_UX_TASK_LOG.md`.

### 2026-12-21 UTC - QUINT JSON/QuickNII XML readers crashed on null or malformed anchoring and on empty files
Status: **done** (Claude)

**Root cause.** `read_QUINT_JSON` passed `anchoring` through verbatim, so `null`, a short/empty list or a non-list made the frame construction raise (`inhomogeneous shape` / `Columns must be same length as key`); a file with no slices, or a QuickNII XML `<series>` without `<slice>` children, also raised.

**Fix.** `_anchoring_or_nan` turns anything but nine numbers into nine NaN (unaligned); both readers assign the vector columns through a fixed-shape float array so empty inputs yield an empty frame.

**Validation.** New `tests/test_quint_json_malformed_anchoring.py` (5 tests red before); full suite 609 passed, 12 skipped (7 qtbot errors: libEGL missing in sandbox).

### 2026-12-20 UTC - QUINT JSON without height/width broke re-export
Status: **done** (Claude)

**Root cause.** `read_QUINT_JSON` filled absent optional `height`/`width` with `[]`. `write_QuickNII_XML` then raised `ValueError` (truth value of an empty array) on `pd.isna`, and `write_QUINT_JSON` wrote `"height": []`.

**Fix.** Missing sizes load as NaN, which both writers already omit.

**Validation.** New `tests/test_quint_json_missing_size.py` (3 tests, red before); full suite 606 passed, 9 skipped (7 qtbot errors only because Qt libs are unavailable in the sandbox). PR: branch `claude/bold-cray-y4cj8t`.


### 2026-12-20 UTC - QUINT JSON slices without `nr` were read as `[]`
Status: **done** (Claude)

**Root cause.** `read_QUINT_JSON` defaulted a missing `nr` to `[]`, which showed up as `nr="[]"` in the XML export. The height/width half of this was fixed concurrently in #78 and is not claimed here.

**Fix.** A missing `nr` falls back to the 1-based position.

**Validation.** New `tests/test_quint_json_missing_nr.py`; full suite run offscreen.

### 2026-12-18 UTC - Auto bad-section detection ignored outliers when any section was unaligned
Status: **done** (Claude)

**Audit.** Checked every reader of anchoring columns (`set_bad_sections_util`, angle propagation incl. the convergence loop, QuickNII/QUINT exporters, `main.py`, GUI state). Only the auto bad-section path was still broken; the rest already handle NaN (#74-#76).

**Root cause.** `set_bad_sections_util(auto=True)` fitted `np.polyfit` over depths that were NaN for unaligned sections, so every residual was NaN and real outliers were silently never flagged.

**Fix.** The fit and outlier test run on aligned rows only (reusing `_aligned_mask`); unaligned sections are not flagged.

**Validation.** New `tests/test_auto_bad_sections_unaligned.py` (outlier test fails before the fix); full suite 607 passed, 12 skipped.


### 2026-12-18 UTC - Index ordering/spacing broke on unaligned sections (Claude)
Status: **done**

**Root cause.** `enforce_section_ordering` sorted by depth including unaligned sections (NaN anchoring), so the NaN depth sorted last and the unaligned section's NaN `oy` was written onto an aligned section; the NaN also made the indexing direction come out wrong. `space_according_to_index` raised `cannot convert float NaN to integer` in the depth weighting.

**Fix.** Both functions now work on aligned sections only; unaligned sections keep their NaN position. Fewer than two aligned sections gives a clear error.

**Validation.** New `tests/test_spacing_unaligned_sections.py` (8 tests, all red before, green after). Full suite offscreen: 605 passed, 12 skipped. PR: https://github.com/leonardolv/DeepSlice-GUI/pulls (branch `claude/bold-cray-j27oxv`).


### 2026-12-17 UTC - Propagating angles wiped the whole series when one section was unaligned (Claude)
Status: **done**

**Root cause.** `angle_methods.propagate_angles` excluded bad sections but not unaligned ones (NaN anchoring, e.g. from a partially aligned QuickNII/QUINT file). With `mean`, the NaN angles made the mean NaN and `set_angles` wrote NaN over every section; with `weighted_mean` it raised `cannot convert float NaN to integer`. `DSModel.propagate_angles` also compared coordinates with `np.allclose` without `equal_nan`, so a series with an unaligned section always reported non-convergence (DS-008).

**Fix.** Unaligned sections are left out of the angle fit (and stay unaligned); the convergence check uses `equal_nan=True`; the no-usable-sections error mentions unaligned sections.

**Validation.** New `tests/test_propagate_angles_unaligned_sections.py` (6 tests, all red before, green after). Full suite with PySide6 installed (offscreen): 600 passed, 9 skipped. Not fixed: `space_according_to_index` still raises on unaligned sections (backlog). PR: see branch `claude/bold-cray-cdrkve`.

### 2026-12-10 UTC - QuickNII XML/QUINT JSON exporters crashed when the frame had no height/width columns (Claude)
Status: **done**

**Root cause.** Both writers read `df.height`/`df.width` unconditionally, so a predictions frame without image-size columns raised `AttributeError` instead of exporting.

**Fix.** Missing size columns are treated as unknown and omitted from the output (as already done for NaN values).

**Validation.** New `tests/test_quicknii_missing_size_columns.py` (red before, green after); with the other QuickNII/QUINT tests 10 passed (`-p no:pytest-qt`, Qt unavailable in sandbox).


### 2026-12-09 UTC - QuickNII XML export wrote `ox=nan&...` anchoring for unaligned sections (Claude)
Status: **done**

**Root cause.** `write_QuickNII_XML` stringified NaN anchoring/height/width, producing `anchoring="ox=nan&..."` that QuickNII cannot use (the JSON exporter was fixed on 2026-12-07, the XML twin was not). A file where every section was unaligned also could not be re-read (`missing 'anchoring'`).

**Fix.** Omit `anchoring` (and NaN height/width) for unaligned sections; the reader tolerates missing/NaN anchoring, including all-unaligned files.

**Validation.** New `tests/test_quicknii_xml_unaligned.py`; non-Qt suite 508 passed (remaining errors/failure are PySide6/libEGL absent in sandbox, same on clean tree).

### 2026-12-07 UTC - QUINT JSON export wrote invalid `NaN` tokens for unaligned sections (Claude)
Status: **done**

**Root cause.** `write_QUINT_JSON` serialised NaN anchoring of unaligned sections with `json.dumps`, which emits the bare token `NaN` (not valid JSON); strict readers (QuickNII/Nutil) reject the whole file. `read_QUINT_JSON` already treats a missing `anchoring` key as unaligned.

**Fix.** Omit `anchoring` (and NaN `height`/`width`) for such sections and write with `allow_nan=False` so any future NaN fails loudly instead of corrupting the file.

**Validation.** New `tests/test_quint_json_unaligned.py` (strict-parse + round-trip); 590 passed, 9 skipped (Qt unavailable in sandbox, GUI tests error on qtbot fixture as before). PR: branch `claude/bold-cray-dp0cse`.


### 2026-12-04 UTC - Missing scikit-image was reported as "unreadable image" (4 env-dependent test failures)
Status: **done** (Claude)

**Root cause.** The 4 failures only occur when a required dependency is absent. With scikit-image missing, `neural_network.py` set `rgb2gray`/`transform`/... to `None`, so preprocessing died with `TypeError: 'NoneType' object is not callable`; `inspect_image_batch` caught that with a broad `except Exception` and listed every good image as unreadable (3 tests in `test_neural_network_utils.py`). The 4th (`test_pdf_reporting.py::TestMainWindowPdfDefaults`) imported PySide6 without a guard.

**Fix.** Missing scikit-image now yields stand-ins raising `ImportError` with the install command; `inspect_image_batch` re-raises `ImportError`. Tests that truly need scikit-image/PySide6 use `importorskip` with a reason; new regression test for the ImportError path. CI already exists (`.github/workflows/DeepSliceTests.yml`), so none added.

**Validation.** Full env (`python -m pip install` of all deps, offscreen): 588 passed, 9 skipped (tensorflow only). Venv without scikit-image/PySide6: reproduced exactly 4 failures before, 0 after. PR: see GitHub branch `claude/bold-cray-88h676`.


### 2026-12-01 UTC - Bad-section identifiers that match no file were silently ignored (Claude)
Status: **done**
- Root cause: `set_bad_sections_util` flagged only identifiers that matched; a typo matched nothing and was dropped without a message, so a section the user meant to exclude stayed in the angle/spacing fit. `auto=True` without an `nr` column raised a bare `KeyError('nr')`.
- Fix: validate identifiers (and `nr` for auto) before touching the frame; raise `ValueError` naming the unmatched identifiers. The GUI passes exact filenames, so it is unaffected.
- Validation: new `tests/test_bad_sections_unmatched.py` (2 of 3 fail before the fix); full non-Qt suite 496 passed, the 4 failures are pre-existing (missing deps in sandbox, same on clean tree).

### 2026-11-30 UTC - QUINT JSON export added a fabricated `nr` column to the caller's predictions (Claude)
Status: **done**
- Root cause: `write_QUINT_JSON` did `df["nr"] = arange(...)` on the frame it was given, and `save_predictions` passes `self.predictions`. After a JSON export, index-based spacing no longer raised "No section indexes found" and silently used the made-up 1..N numbers.
- Fix: the exporter works on a copy when it has to synthesise `nr`.
- Validation: new `tests/test_quint_export_no_mutation.py` (mutation test fails before the fix); with the QUINT/QuickNII/save_predictions tests 12 passed (python3.13, Qt plugin disabled: PySide6 unavailable). PR: see GitHub branch `claude/bold-cray-hjfalk`.


### 2026-11-27 UTC - save_predictions wrote a stray CSV before rejecting a bad format, and wrote it non-atomically (Claude)
Status: **done**
- Root cause: `DSModel.save_predictions` wrote `<name>.csv` first and validated `output_format` afterwards, so an invalid format raised `ValueError` but left a CSV behind; the CSV was also written in place (truncate-then-write).
- Fix: validate the format first; write the CSV through `atomic_io.write_file_atomic`.
- Validation: new `tests/test_save_predictions_csv.py` (invalid-format test fails before the fix); with `test_quint_export_atomic.py` 6 passed (python3.13, pytest-qt plugin disabled: PySide6 unavailable in sandbox). PR: see GitHub branch `claude/bold-cray-e1xpw1`.


### 2026-11-26 UTC - Training metadata/split manifest/history JSON written atomically (Claude)
Status: **done**
- Root cause: `save_training_run_metadata`, the split manifest and `training_history.json` opened the target with "w" and streamed `json.dump`, so a failure left a truncated file over the previous one (same shape as the QUINT export fix).
- Fix: all three use `atomic_io.write_json_atomic`.
- Validation: new `tests/test_training_json_atomic.py` (previous file survives a failing write, no temp left); 58 training tests passed, 1 skipped (system python; the default python lacks pandas).


### 2026-12-08 UTC - Fix PySide6/matplotlib Qt Backend Import Order Startup Crash
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Set `os.environ.setdefault("QT_API", "pyside6")` and moved `PySide6` imports before `matplotlib.backends.backend_qtagg` to prevent `ImportError: DLL load failed while importing QtCore` when competing Qt bindings are installed.
- `tests/test_ui_accessibility_and_startup.py`: Added `test_main_window_imports_pyside6_before_matplotlib` verifying fresh-process import with `QT_API` unset.
- Validation: `ruff check DeepSlice/gui/main_window.py tests/test_ui_accessibility_and_startup.py --select F821,F822,F823,E9,F63,F7,B023` clean (`All checks passed!`); `QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q --tb=short` (581 passed, 9 skipped, 0 errors).

### 2026-12-05 UTC - Replace unparented QTimer.singleShot callbacks, fix double-click copy button label lockup, and stop transient timers on close
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Replaced unparented `QTimer.singleShot` calls in `_copy_console`, `_copy_export_path`, and `_refresh_step_states` with parented `QTimer(self)` instances (`_copy_console_reset_timer`, `_copy_export_path_reset_timer`, `_step_highlight_timer`) stopped in `_stop_window_timers()`; extracted shared `_show_copy_button_feedback()` and `_reset_copy_button()` helpers so repeated rapid clicks preserve the original button label instead of locking on `"✓ Copied!"`; added `_clear_step_highlight()` with `RuntimeError` guards.
- `tests/test_ui_accessibility_and_startup.py`: Added `test_transient_timers_double_click_copy_reset_and_close_cleanup` verifying rapid double-click label preservation, step highlight clearing, and closeEvent timer shutdown.
- Validation: `ruff check DeepSlice/gui/main_window.py tests/test_ui_accessibility_and_startup.py --select F821,F822,F823,E9,F63,F7,B023` clean; `QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q --tb=short` (580 passed, 9 skipped, 0 errors).

### 2026-12-05 UTC - Fix QStatusBar undefined annotation, closeEvent timer cleanup, and onboarding QSettings bool parsing
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Imported `QStatusBar` from `PySide6.QtWidgets` (fixing ruff `F821`); replaced unparented `QTimer.singleShot` with `self._startup_dialogs_timer`; added `_stop_window_timers()` invoked on accepted `closeEvent` to stop `_startup_dialogs_timer`, `_prediction_clock_timer`, `_run_animation_timer`, and `toast_overlay._dismiss_timer`; parsed `onboarding_complete` via `_setting_to_bool()`.
- `tests/test_ui_accessibility_and_startup.py`: Added `test_status_bar_type_hint_timer_cleanup_and_onboarding_bool_setting` covering type hint resolution, timer cleanup on close, and `"false"` QSettings parsing.
- Validation: `ruff check DeepSlice/gui/main_window.py tests/test_ui_accessibility_and_startup.py --select F821,F822,F823,E9,F63,F7,B023` clean; `QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q --tb=short` (579 passed, 9 skipped, 0 errors).

### 2026-11-23 UTC - Confirmation dialogs action-verb modernization, dialog accessible descriptions, fullscreen preview and validation triggers, and deprecation remediation
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added `_create_confirm_dialog`, `_confirm_action`, and `trigger_confirm_dialog` on `DeepSliceMainWindow` implementing human-centered action-verb buttons ("Start New Session", "Exit Without Saving", "Discard Curation & Re-run", "Proceed Anyway", "Skip Gate & Predict", "Proceed With Prediction", "Use Partial Result", "Export Anyway") with pointing hand cursors, accessible descriptions, and non-blocking headless execution; modernized confirmations across `_reset_session()`, `closeEvent()`, `_on_run_prediction_clicked()`, `_on_quality_gate_error()`, `_on_quality_gate_finished()`, `_on_prediction_ensemble_worker_finished()`, and `_export_predictions()`; standardized accessible descriptions across helper/informational dialogs; enhanced `_open_fullscreen_thumbnail_preview` with item/string path polymorphism, public widget properties (`viewer`, `info`, `controls`, `close_btn`), and ergonomic query/triggers (`previewed_path()`, `trigger_close()`); added programmatic action triggers: `trigger_fullscreen_thumbnail_preview(item_or_path=None)`, `trigger_validate_configuration()`, `trigger_direction_guide_dialog()`, `trigger_ensemble_help_dialog()`, `trigger_export_format_help_dialog()`, and `trigger_training_split_preview_dialog()`.
- `DeepSlice/neural_network/neural_network.py`: Dynamically call `morphology.remove_small_objects(mask, max_size=min_size)` with fallback to `min_size=min_size` on older skimage versions, eliminating `FutureWarning`.
- `tests/test_ui_accessibility_and_startup.py`: Added comprehensive unit test `test_action_verb_confirmations_and_dialog_accessible_descriptions` verifying action-verb confirmations, helper dialog descriptions, fullscreen preview ergonomics, and headless execution.
- Validation: Verified headlessly with `python -m pytest tests/ -v` (573 passed, 9 skipped, 0 errors).

### 2026-11-22 UTC - Weight/atlas download wrote straight to the final path (Claude)
Status: **done**
- Root cause: `metadata_loader.download_file` streamed into the destination itself, so a retry failure removed a previously good file and a killed process left a truncated file that `get_data_path` later treated as present (no sha256 for some entries).
- Fix: stream into `<path>.<pid>.part`, `os.replace` into place only after completion and checksum; cleanup targets the part file; `makedirs` handles bare filenames.
- Validation: new `tests/test_download_file_atomic.py` (interrupted-download test red before, 4 green after); run with `-p no:pytest-qt` since libEGL is missing in the sandbox. PR: see merge commit.

### 2026-11-21 UTC - Hardware Health dialog returned None when TensorFlow import failed with a non-ImportError (Claude)
Status: **done**
- Root cause: `_show_hardware_health` only fell back to the lightweight CPU report on ImportError; a broken TensorFlow install (numpy ABI mismatch raises TypeError) hit the generic handler, which returned None, so callers and two existing tests crashed with AttributeError.
- Fix: `DeepSlice/gui/main_window.py` converts any import-time failure of tensorflow into the existing lightweight fallback.
- Validation: new test `test_hardware_health_survives_broken_tensorflow_import` (red before, green after); full suite 566 passed, 1 skipped; remaining failure `test_training_utils::test_build_training_callbacks_creates_checkpoint_template` and 8 errors are the same broken TF/numpy environment, unrelated.

### 2026-11-18 UTC - Dialog accessible descriptions, theme toggle trigger, and walkthrough/export action triggers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Standardized accessible descriptions across `_show_about_dialog`, `_show_shortcuts_help`, `_show_onboarding_dialog`, and `_show_whats_new_dialog`; added programmatic action triggers to `DeepSliceMainWindow`: `trigger_onboarding_dialog()`, `trigger_whats_new_dialog(previous_version=None)`, `trigger_theme_toggle()`, `trigger_export_predictions()`, and `trigger_generate_report()`.
- `tests/test_ui_accessibility_and_startup.py`: Added unit test `test_dialog_accessible_descriptions_and_triggers` verifying dialog accessible descriptions, theme toggle trigger, and walkthrough/export action triggers.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py tests/test_drop_event_toast.py -v` (44 passed in 11.35s, 0 errors).

### 2026-11-17 UTC - File I/O and session action triggers, headless dialog safety guards, and training manifest export helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added module-level `_is_headless()` utility checking offscreen and pytest runtime environments; added headless execution safety guards and optional path parameters to file and directory dialog methods: `_add_folder(folder=None)`, `_add_files(files=None)`, `_save_training_split_manifest(filename=None)`, `_save_training_metadata_manifest(filename=None)`, `_browse_output_directory(directory=None)`, `_browse_quicknii_path(path=None)`, `_save_session(filename=None)`, `_load_session_or_quint(filename=None)`; exposed 9 programmatic action triggers on `DeepSliceMainWindow`: `trigger_new_session()`, `trigger_save_session(filename=None)`, `trigger_load_session(filename=None)`, `trigger_add_folder(folder=None)`, `trigger_add_files(files=None)`, `trigger_save_training_split(filename=None)`, `trigger_save_training_metadata(filename=None)`, `trigger_browse_export_dir(directory=None)`, and `trigger_browse_quicknii_path(path=None)`.
- `tests/test_ui_accessibility_and_startup.py`: Added comprehensive unit test `test_file_io_session_actions_and_training_manifest_triggers` asserting headless execution safety, path parameter injection, session serialization/deserialization roundtrip, image ingestion, and training manifest exports.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (43 passed in 11.62s, 0 errors).

### 2026-11-17 UTC - PreferencesDialog Accessible Description, Headless Guards, and Ergonomics Helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Configured explicit accessible description on `PreferencesDialog` (`preferencesDialog`); added headless execution safety guards in `_browse_default_output_dir` and `_browse_default_quicknii_path` preventing blocking modal dialog popups during offscreen testing; added 10 ergonomic state queries and setters (`selected_species()`, `set_selected_species()`, `selected_theme()`, `set_selected_theme()`, `output_directory()`, `set_output_directory()`, `quicknii_path()`, `set_quicknii_path()`, `is_console_always_visible()`, `set_console_always_visible()`); added 5 programmatic action triggers (`trigger_reset_defaults()`, `trigger_save()`, `trigger_cancel()`, `trigger_browse_output_dir()`, `trigger_browse_quicknii()`).
- `tests/test_ui_accessibility_and_startup.py`: Expanded `test_preferences_dialog_accessibility_and_reset_to_defaults` verifying accessible descriptions, ergonomic setters and getters, headless browse safety, and programmatic save/cancel triggers.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py -k test_preferences_dialog_accessibility_and_reset_to_defaults -v` (1 passed in 2.24s, 0 errors).

### 2026-11-08 UTC - TopBar, Sidebar, GuideBanner, and StatusBar explicit object names, public properties, and ergonomics helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Standardized explicit object names across TopBar, Sidebar, GuideBanner, and StatusBar controls: `TopBar`, `ProjectLabel`, `SessionLabel`, `HardwareLabel`, `hardwareHealthBtn`, `themeToggleBtn`, `newSessionBtn`, `saveSessionBtn`, `loadSessionBtn`, `sessionIoSpinner`, `shortcutHelpBtn`, `preferencesBtn`, `aboutBtn`, `ErrorMenuButton`, `sidebarContainer`, `CompletionLabel`, `CollapseButton`, `StepNavigator`, `GuideBanner`, `GuideTitle`, `GuideText`, `GuideNextButton`, `mainStatusBar`, and `globalProgressBar`; added pointing hand cursor affordances; exposed 24 public widget properties on `DeepSliceMainWindow` (`top_bar_widget`, `project_title_label`, `session_status_lbl`, `hardware_mode_lbl`, `hardware_health_btn`, `theme_toggle_btn`, `new_session_btn`, `save_session_btn`, `load_session_btn`, `session_io_spinner_widget`, `shortcut_help_btn`, `preferences_btn`, `about_btn`, `error_menu_btn`, `sidebar_container_widget`, `completion_lbl`, `collapse_sidebar_btn`, `step_list_widget`, `guide_banner_frame`, `guide_title_lbl`, `guide_text_lbl`, `guide_next_btn`, `status_bar_widget`, `global_progress_bar`); added 17 ergonomic state queries, setters, and programmatic action triggers (`project_title_text()`, `session_status_text()`, `hardware_mode_text()`, `is_sidebar_collapsed()`, `set_sidebar_collapsed()`, `completion_percentage_text()`, `guide_title_text()`, `guide_body_text()`, `is_guide_next_visible()`, `status_bar_message()`, `is_global_progress_visible()`, `trigger_hardware_health()`, `trigger_shortcuts_help()`, `trigger_about_dialog()`, `trigger_open_preferences()`, `trigger_toggle_sidebar()`, `trigger_guide_next()`).
- `tests/test_ui_accessibility_and_startup.py`: Added comprehensive unit test `test_top_bar_sidebar_guide_banner_and_status_bar_accessibility_and_ergonomics` validating control object names, accessible metadata, cursor affordances, public property accessors, ergonomic queries, sidebar toggling, step navigation, and modal-safe helper dialog triggers.
- Validation: Verified headlessly with `pytest tests/test_ui_accessibility_and_startup.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py tests/test_drop_event_toast.py -v` (42 passed in 11.39s, 0 errors).


### Task: Curation Page accessibility, pointer affordances, object names, properties, and ergonomics helpers
- **Completed**: 2026-11-08
- **Changes**:
  - `DeepSlice/gui/main_window.py`:
    - Standardized explicit object names across Curation Page controls: `curationPrevBtn`, `curationNextBtn`, `curationSelectAllBtn`, `curationDeselectAllBtn`, `confidenceFilterCombo`, `sliceFlagList`, `applyBadSectionsBtn`, `applyManualOrderBtn`, `moveSliceUpBtn`, `moveSliceDownBtn`, `detectOutliersBtn`, `resetFlagsBtn`, `autoFlagLowConfBtn`, `interpolateBadDepthBtn`, `toggleCurrentFlagBtn`, `sliceNoteEdit`, `saveSliceNoteBtn`, `curationQueueLabel`, `controlsGroupBox`, `normalizeAnglesBtn`, `enforceOrderBtn`, `enforceSpacingBtn`, `mlSpin`, `dvSpin`, `applyManualAnglesBtn`, `undoBtn`, `redoBtn`, `anchorGroupBox`, `anchorSummaryLabel`, `anchorDepthSpin`, `setAnchorBtn`, `removeAnchorBtn`, `applyAnchorInterpolationBtn`, `clearAnchorBtn`, `anchorList`, `linearityCanvas`, `zoomFitBtn`, `zoomInBtn`, `zoomOutBtn`, `histCanvas`, `enableAtlasPreviewCheck`, `atlasVolumeCombo`, `enableBlendOverlayCheck`, `blendSlider`, `blendPercentLabel`, `atlasSliceInfoLabel`, `beforeAfterToggle`, `loupeToggle`, `atlasCoordsLabel`, `atlasFlipXCheck`, `atlasFlipYCheck`, `atlasRotateCombo`, `atlasScaleSlider`, `atlasScaleLabel`, `atlasOffsetXSlider`, `atlasOffsetXLabel`, `atlasOffsetYSlider`, `atlasOffsetYLabel`, `confidencePanelToggle`, `confidencePanel`, `confidenceOverlayViewer`, `curationViewer`, `atlasViewer`.
    - Standardized accessible names, descriptions, tooltips, and pointing hand cursor affordances across left panel list navigation, outlier detection, angle propagation, anchor alignment, linearity plot zoom toolbar, volume selection, blend overlays, and synchronized slice/atlas viewers.
    - Exposed 65 public widget properties on `DeepSliceMainWindow` and added 46 ergonomic state queries, setters, and action triggers.
  - `tests/test_ui_accessibility_and_startup.py`:
    - Added unit test `test_curation_page_accessibility_properties_and_ergonomics` verifying object names, accessible metadata, cursor affordances, properties, and ergonomic setters, getters, and action triggers.
- **Verification**: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (41 passed in 10.73s, 0 errors).
- **Status**: Completed

### 2026-11-08 - Atomic QUINT JSON / QuickNII XML export (Claude Sonnet 5.5)
Status: **done** (PR left open for review, not merged, per coordinator)
- Root cause: `write_QUINT_JSON` opened the target with `"w"` and streamed `json.dump`, so a serialisation error (reproduced with an ndarray in `markers`) left truncated invalid JSON over the user's previous alignment; `write_QuickNII_XML` had the same truncate-first shape.
- Fix: new `DeepSlice/read_and_write/atomic_io.py` (`write_json_atomic` moved there, re-exported from `gui/state.py`; new `write_file_atomic`); both exporters use it; ndarray markers are converted with `tolist()`.
- Validation: `tests/test_quint_export_atomic.py` (3 tests, all red before the fix); full suite 564 passed, 9 skipped; ruff clean on new files.
- PR: https://github.com/leonardolv/DeepSlice-GUI/pull/64 (draft, not merged)

### Task: Ingestion Page accessibility, pointer affordances, object names, properties, and ergonomics helpers
- **Completed**: 2026-11-08
- **Changes**:
  - `DeepSlice/gui/main_window.py`:
    - Standardized explicit object names across Ingestion Page controls: `drop_area` (`ingestionDropArea`), `add_folder_button` (`addFolderBtn`), `add_files_button` (`addFilesBtn`), `clear_images_button` (`clearImagesBtn`), `enable_section_numbers_checkbox` (`enableSectionNumbersCheck`), `naming_helper_button` (`namingHelperBtn`), `legacy_parsing_checkbox` (`legacyParsingCheck`), `orientation_combo` (`orientationCombo`), `orientation_guide_button` (`orientationGuideBtn`), `slice_count_label` (`sliceCountLabel`), `file_size_summary_label` (`fileSizeSummaryLabel`), `index_table` (`indexTable`), `thumbnail_sort_combo` (`thumbnailSortCombo`), `thumbnail_filter_edit` (`thumbnailFilterEdit`), `thumbnail_list` (`ingestionThumbnailList`), `thumbnail_progress` (`thumbnailProgress`), `ingestion_preview` (`ingestionPreview`).
    - Standardized accessible names, descriptions, tooltips, and pointing hand cursor affordances across file addition, option configuration, sorting, filtering, and preview controls.
    - Exposed 19 public widget properties on `DeepSliceMainWindow`: `drop_area_widget`, `add_folder_btn`, `add_files_btn`, `clear_images_btn`, `enable_section_numbers_check`, `naming_helper_btn`, `legacy_parsing_check`, `orientation_combobox`, `orientation_guide_btn`, `slice_count_lbl`, `file_size_summary_lbl`, `ingestion_summary_banner_lbl`, `ingestion_warning_lbl`, `index_table_widget`, `thumbnail_sort_combobox`, `thumbnail_filter_input`, `thumbnail_list_widget`, `thumbnail_progress_bar`, `ingestion_preview_view`.
    - Added 19 ergonomic state queries and triggers: `slice_count_text()`, `file_size_summary_text()`, `ingestion_summary_banner_text()`, `ingestion_warning_text()`, `is_section_number_detection_enabled()`, `set_section_number_detection_enabled()`, `is_legacy_parsing_enabled()`, `set_legacy_parsing_enabled()`, `cutting_plane_orientation()`, `set_cutting_plane_orientation()`, `thumbnail_sort_order()`, `set_thumbnail_sort_order()`, `thumbnail_filter_query()`, `set_thumbnail_filter_query()`, `clear_thumbnail_filter()`, `index_table_row_count()`, `trigger_clear_images()`, `trigger_naming_helper()`, `trigger_orientation_guide()`.
  - `tests/test_ui_accessibility_and_startup.py`:
    - Added unit test `test_ingestion_page_accessibility_properties_and_ergonomics` verifying object names, accessible metadata, cursor affordances, properties, and ergonomic setters, getters, and action triggers.
- **Verification**: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (40 passed in 11.89s, 0 errors).
- **Status**: Completed


### 2026-11-08 - Export Page Accessibility, Pointer Affordances, Object Names, Properties, and Ergonomics Helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Standardized explicit object names across Export Page controls: `output_dir_edit` (`outputDirEdit`), `browse_output_dir_button` (`browseOutputDirBtn`), `output_basename_edit` (`outputBasenameEdit`), `output_format_combo` (`outputFormatCombo`), `output_format_help_button` (`outputFormatHelpBtn`), `export_size_estimate_label` (`exportSizeEstimateLabel`), `export_button` (`exportBtn`), `open_export_dir_button` (`openExportDirBtn`), `copy_export_path_button` (`copyExportPathBtn`), `report_button` (`reportBtn`), `preview_report_button` (`previewReportBtn`), `pdf_content_group` (`pdfContentGroup`), `pdf_include_stats` (`pdfIncludeStatsCheck`), `pdf_include_plot` (`pdfIncludePlotCheck`), `pdf_include_images` (`pdfIncludeImagesCheck`), `pdf_include_angles` (`pdfIncludeAnglesCheck`), `quicknii_path_edit` (`quickniiPathEdit`), `quicknii_browse_button` (`quickniiBrowseBtn`), `open_quicknii_button` (`openQuickniiBtn`), `summary_label` (`exportSummaryLabel`), `deviation_label` (`exportDeviationLabel`). Exposed public widget properties on `DeepSliceMainWindow` (`output_dir_line_edit`, `browse_output_dir_btn`, `output_basename_line_edit`, `output_format_combobox`, `output_format_help_btn`, `export_size_estimate_lbl`, `export_btn`, `open_export_dir_btn`, `copy_export_path_btn`, `report_btn`, `preview_report_btn`, `pdf_content_group_box`, `pdf_include_stats_check`, `pdf_include_plot_check`, `pdf_include_images_check`, `pdf_include_angles_check`, `quicknii_path_line_edit`, `quicknii_browse_btn`, `open_quicknii_btn`, `export_summary_label`, `export_deviation_label`). Added ergonomic state queries and triggers (`export_output_dir()`, `set_export_output_dir(path)`, `export_base_filename()`, `set_export_base_filename(name)`, `export_format_name()`, `set_export_format_name(format_name)`, `is_pdf_stats_included()`, `set_pdf_stats_included(enabled)`, `is_pdf_plot_included()`, `set_pdf_plot_included(enabled)`, `is_pdf_images_included()`, `set_pdf_images_included(enabled)`, `is_pdf_angles_included()`, `set_pdf_angles_included(enabled)`, `export_summary_text()`, `export_deviation_text()`, `trigger_export_format_help()`, `trigger_copy_export_path()`, `trigger_preview_report()`).
- `tests/test_ui_accessibility_and_startup.py`: Added unit test `test_export_page_accessibility_properties_and_ergonomics` validating object names, cursor affordances, properties, and ergonomic setters/getters/triggers.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (38 passed in 15.09s, 0 errors).

### 2026-11-08 - Configuration Page Accessibility, Pointer Affordances, Object Names, Properties, and Ergonomics Helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Configured explicit object names, accessible descriptions, tooltips, and pointing hand cursors across Configuration Page controls: `mouse_radio` (`mouseRadio`), `rat_radio` (`ratRadio`), `auto_thickness_checkbox` (`autoThicknessCheck`), `thickness_spin` (`thicknessSpin`), `suggest_thickness_button` (`suggestThicknessBtn`), `direction_override_combo` (`directionOverrideCombo`), `direction_guide_button` (`directionGuideBtn`), `advanced_options_toggle` (`advancedOptionsToggle`), `ensemble_checkbox` (`ensembleCheck`), `ensemble_help_button` (`ensembleHelpBtn`), `secondary_model_checkbox` (`secondaryModelCheck`), `legacy_from_config_checkbox` (`legacyParserCheck`), `outlier_sigma_spin` (`outlierSigmaSpin`), `confidence_high_spin` (`confidenceHighSpin`), `confidence_medium_spin` (`confidenceMediumSpin`), `inference_batch_spin` (`inferenceBatchSpin`), `quality_gate_checkbox` (`qualityGateCheck`), `tissue_crop_checkbox` (`tissueCropCheck`), `clahe_checkbox` (`claheCheck`), `stain_norm_combo` (`stainNormCombo`), `preserve_color_checkbox` (`preserveColorCheck`), `percentile_norm_checkbox` (`percentileNormCheck`), `bilateral_checkbox` (`bilateralCheck`), `gamma_spin` (`gammaSpin`), `min_resolution_spin` (`minResolutionSpin`), `blur_threshold_spin` (`blurThresholdSpin`), `tta_checkbox` (`ttaCheck`), `multiscale_checkbox` (`multiscaleCheck`), `fast_fp16_checkbox` (`fastFp16Check`), `section_dropout_spin` (`sectionDropoutSpin`), `conf_weighted_ensemble_checkbox` (`confWeightedEnsembleCheck`), `training_group_mode_combo` (`trainingGroupModeCombo`), `training_seed_spin` (`trainingSeedSpin`), `training_train_fraction_spin` (`trainingTrainFractionSpin`), `training_val_fraction_spin` (`trainingValFractionSpin`), `training_patience_spin` (`trainingPatienceSpin`), `training_lr_factor_spin` (`trainingLrFactorSpin`), `training_min_lr_spin` (`trainingMinLrSpin`), `training_mixed_precision_checkbox` (`trainingMixedPrecisionCheck`). Exposed public widget properties on `DeepSliceMainWindow` (`mouse_atlas_radio`, `rat_atlas_radio`, `auto_thickness_check`, `thickness_spin_box`, `suggest_thickness_btn`, `direction_override_combobox`, `direction_guide_btn`, `advanced_options_toggle_btn`, `ensemble_check`, `ensemble_help_btn`, `secondary_model_check`, `legacy_parser_check`, `outlier_sigma_spin_box`, `confidence_high_spin_box`, `confidence_medium_spin_box`, `inference_batch_spin_box`, `quality_gate_check`, `tissue_crop_check`, `clahe_check`, `stain_norm_combobox`, `preserve_color_check`, `percentile_norm_check`, `bilateral_check`, `gamma_spin_box`, `min_resolution_spin_box`, `blur_threshold_spin_box`, `tta_check`, `multiscale_check`, `fast_fp16_check`, `section_dropout_spin_box`, `conf_weighted_ensemble_check`, `training_group_mode_combobox`, `preview_training_split_btn`, `save_training_split_btn`, `save_training_metadata_btn`). Added ergonomic state queries and triggers (`is_auto_thickness_enabled()`, `set_auto_thickness_enabled()`, `section_thickness_um()`, `set_section_thickness_um()`, `direction_override_text()`, `set_direction_override()`, `is_advanced_options_expanded()`, `set_advanced_options_expanded()`, `is_ensemble_enabled()`, `set_ensemble_enabled()`, `is_quality_gate_enabled()`, `set_quality_gate_enabled()`, `is_tissue_crop_enabled()`, `set_tissue_crop_enabled()`, `is_clahe_enabled()`, `set_clahe_enabled()`, `trigger_suggest_thickness()`, `trigger_direction_guide()`, `trigger_ensemble_help()`, `trigger_preview_training_split()`).
- `tests/test_ui_accessibility_and_startup.py`: Added unit test `test_configuration_page_accessibility_properties_and_ergonomics` validating accessibility metadata, pointer cursors, property aliases, and ergonomic queries/triggers.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (37 passed in 11.18s, 0 errors).

### 2026-11-07 - ThumbnailListWidget and FlagListWidget Accessibility and Curation Ergonomics Helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added explicit object name (`thumbnailListWidget`), accessible description, and tooltip to `ThumbnailListWidget`; added public query and selection helpers `item_count()`, `has_items()`, `selected_index()`, `select_index(index)`, `item_texts()`, and `selected_text()`. Added explicit `__init__` on `FlagListWidget` configuring object name (`flagListWidget`), accessible name, description, and spacebar tooltip; added checklist queries and item manipulation helpers `item_count()`, `has_items()`, `checked_count()`, `unchecked_count()`, `is_item_checked(row)`, `set_item_checked(row, checked)`, `toggle_item(row)`, `checked_texts()`, `selected_index()`, `select_index(row)`, and `trigger_toggle_current()`. Added public count properties `thumbnail_count`, `curation_slice_count`, `curation_flagged_count` and action triggers `trigger_apply_bad_section_flags()`, `trigger_apply_manual_order()`, `trigger_curation_select_all()`, `trigger_curation_deselect_all()` to `DeepSliceMainWindow`.
- `tests/test_ui_accessibility_and_startup.py`: Added unit test `test_thumbnail_and_flag_list_widget_and_main_window_curation_ergonomics` validating accessibility metadata, item text queries, row selection, check state toggles, and MainWindow curation count/trigger properties.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (36 passed in 14.04s, 0 errors).

### 2026-11-07 - DropArea, ToastOverlay, and SliceGraphicsView Accessibility and Ergonomics Helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added accessible descriptions and explicit child label attributes (`icon_label`, `title_label`, `subtitle_label`) to `DropArea`; added text query helpers `title_text()` and `subtitle_text()`; configured accessible name, description, and child label metadata (`ToastMessageLabel`) on `ToastOverlay` with `message_text()` and `is_active()` query helpers; configured accessibility metadata on `SliceGraphicsView` (`setObjectName("sliceGraphicsView")`, `setAccessibleName("Slice Interactive Canvas")`, description) and added query helpers `zoom_level()`, `is_loupe_enabled()`, `has_sync_partner()`, `is_mouse_tracking_active()`.
- `tests/test_ui_accessibility_and_startup.py`: Added unit test `test_drop_area_toast_overlay_and_slice_view_ergonomics` validating accessibility metadata, label object names, text readouts, loupe toggling, and query helper state.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (35 passed in 24.92s, 0 errors).


### 2026-11-05 - DeepSliceMainWindow Page Step Helpers, Bad Section Queries, and Species Selection
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added public ergonomic workflow helpers (`next_page`, `previous_page`, `select_species`) and status/export properties (`bad_section_count`, `has_bad_sections`, `export_format`, `export_basename`).
- `tests/test_ui_accessibility_and_startup.py`: Added unit test coverage `test_main_window_extended_ergonomics_and_species_selection` asserting forward/backward step execution, programmatic species selection with radio button syncing, bad section queries, and export properties.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (34 passed in 12.28s, 0 errors).

### 2026-11-05 UTC - DeepSliceMainWindow Page Navigation Properties, Workflow State Queries, and Helper Dialog Coverage
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added public ergonomic properties and navigation helpers: `page_count`, `can_navigate_forward`, `can_navigate_backward`, `has_images`, `has_anchors`, `active_theme`, and `go_to_page(page_index)` for programmatic testing and inspection.
- `tests/test_ui_accessibility_and_startup.py`: Added unit test `test_main_window_extended_navigation_and_helper_dialogs` asserting navigation properties, step boundaries, programmatic transitions, and headless execution across all helper dialogs (shortcuts, onboarding, what-is-new, naming, orientation, direction, ensemble, and export format).
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (33 passed in 10.95s, 0 errors).

### 2026-11-05 UTC - Guard Confirmation Modals with Offscreen Headless Safety in Session Lifecycle and Quality Gates
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added headless offscreen guards around `QMessageBox.question` confirmation prompts in `_reset_session`, `closeEvent`, `_on_quality_gate_error`, `_on_quality_gate_finished`, `_on_prediction_failed` partial recovery, and `_export_predictions` low-confidence warning to prevent blocking modal popups during automated headless runs.
- `tests/test_ui_accessibility_and_startup.py`: Added `test_headless_session_reset_and_quality_gate_confirmations` verifying non-blocking execution across dirty session resets, quality gate errors, warning handling, and window close events.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (32 passed in 11.28s, 0 errors).

### 2026-11-05 UTC - Replace Naked QMessageBox in Alignment and Anchor Workflows with Accessible Actionable Warnings
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Replaced naked modal `QMessageBox.warning` in `_run_alignment` and `_apply_anchor_interpolation` with `self._actionable_warning`; added actionable `("Go to Ingestion Page", ...)` guidance button when prediction is triggered with zero images; added offscreen headless checks for `QMessageBox.question` confirmation prompts; updated curation confidence details dialog to use accessible non-blocking warning.
- `tests/test_ui_accessibility_and_startup.py`: Added `test_alignment_and_anchor_headless_actionable_warnings` verifying actionable warnings and navigation callbacks under headless offscreen execution.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (31 passed in 8.52s, 0 errors).

### 2026-11-04 UTC - DeepSliceMainWindow Root Accessibility Metadata, Object Names, and Public Ergonomic Property Helpers
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Configured explicit `setObjectName("deepSliceMainWindow")`, `setAccessibleName("DeepSlice Desktop Main Window")`, and `setAccessibleDescription(...)` on root window; added public ergonomic property helpers: `current_page_index`, `current_page_title`, `loaded_image_count`, `selected_species`, `has_predictions`, and `is_dirty`.
- `tests/test_ui_accessibility_and_startup.py`: Added unit test assertions in `test_main_window_status_accessibility_and_headless_startup` verifying root window object name, accessibility name and description, and initial state of public property accessors.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py -v` (19 passed in 19.43s, 0 errors).

### 2026-11-04 UTC - Replace Naked QMessageBox.warning with Accessible _actionable_warning and Action Callbacks
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Replaced naked modal `QMessageBox.warning` in `_export_predictions`, `_generate_report`, and `_preview_report` with `self._actionable_warning`; added actionable `actions=[("Run Prediction", self._start_prediction_worker)]` callbacks guiding users directly into running predictions, and `actions=[("Choose Directory...", self._browse_output_directory)]` for unwritable directories; ensured non-blocking headless execution under offscreen test runners.
- `tests/test_ui_accessibility_and_startup.py`: Added `test_export_and_report_headless_actionable_warnings` asserting non-blocking behavior, warning titles, messages, and actionable prediction callbacks.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py tests/test_drop_event_toast.py tests/test_top_bar_min_width.py tests/test_review_left_column_min_width.py -v` (30 passed in 9.92s, 0 errors).
### 2026-10-30 UTC - A user-specified section thickness reversed caudal-to-rostral series
Status: **done** (Claude)

**Root cause.** `space_according_to_index(section_thickness=...)` used the positive user value directly, but the inferred thickness is signed (depth falls with section number when a series is cut caudal-to-rostral). With a given thickness the ideal spacing therefore ran the opposite way and the sections were laid out in reverse order (verified: oy 130..100 became 105..135). Separately, `ideal_spacing` with every section flagged bad raised a bare `ZeroDivisionError` from `np.average`.

**Fix.** A given thickness is taken as a magnitude and signed by `determine_direction_of_indexing`; `ideal_spacing` raises a clear `ValueError` when all sections are bad.

**Validation.** New `tests/test_user_thickness_direction.py` (first and third tests fail before the fix); full suite 538 passed, 10 skipped. PR: see GitHub branch `claude/bold-cray-nvlnre`.
### 2026-11-04 UTC - Spacing with every section marked bad raised a bare ZeroDivisionError
Status: **done** (Claude)

**Root cause.** `ideal_spacing` weights depths with `np.average`; when every section is flagged bad (reachable with a user-specified `section_thickness`, which skips the thickness check) all weights are 0 and numpy raised an unhelpful `ZeroDivisionError: Weights sum to zero`.

**Fix.** Explicit `ValueError` telling the user to unmark at least one section.

**Validation.** New `tests/test_ideal_spacing_all_bad.py` (all-bad case fails before the fix); related pure-logic tests pass. The Qt/GUI test modules cannot be collected in this sandbox (no PySide6), so the full suite was not run. PR: see GitHub (branch `claude/bold-cray-1dilav`).
### 2026-10-30 UTC - Bad-section flagging by exact filename was rejected when the name was a substring of another
Status: **done** (Claude)

**Root cause.** The GUI flags bad sections by passing full filenames to `set_bad_sections_util`, which does a substring match and raises "Multiple sections match" if more than one file matches. With files like `1.png`, `11.png`, `21.png`, flagging `1.png` always failed with an error dialog.

**Fix.** New `_match_bad_section`: an identifier equal to exactly one filename (or basename) selects only that file; otherwise the old literal-substring behaviour and uniqueness check apply.

**Validation.** New `tests/test_bad_sections_exact_filename.py` (first test fails before the fix). Suite: 541 passed, 9 skipped; 3 pre-existing failures in `test_neural_network_utils.py` (also fail on clean main in this sandbox).

### 2026-10-28 UTC - Auto bad-section detection flagged every section of a perfectly linear series
Status: **done** (Claude)

**Root cause.** `set_bad_sections_util(auto=True)` flagged sections whose depth residual exceeded `1.5 * std(residuals)`. For an exactly evenly spaced series the residuals are pure floating-point noise (~1e-14), so the cutoff is noise too and every section was marked bad (verified: 12 of 12), after which angle propagation fails with "no usable sections".

**Fix.** The cutoff is floored at `1e-9 * max(1, ptp(depths))`; real outliers are still flagged.

**Validation.** New `tests/test_auto_bad_sections_noise_floor.py` (linear-series test fails before the fix); full suite 534 passed, 10 skipped. PR: see GitHub (branch `claude/bold-cray-9v6ioy`).

### 2026-10-28 UTC - Bad-section identifiers were interpreted as regular expressions
Status: **done** (Claude)

**Root cause.** `set_bad_sections_util` used `Series.str.contains(bad_section)`, whose default is `regex=True`. Identifiers such as `a.1` matched unrelated files (`aX1`), and `s[1]+` or an unbalanced `(` silently matched the wrong sections or raised `re.error`.

**Fix.** Literal substring match (`regex=False`, identifier coerced to `str`); the "multiple sections match" check is unchanged.

**Validation.** New `tests/test_bad_sections_literal_match.py` (2 of 4 fail before the fix); full suite 532 passed, 10 skipped. PR: see GitHub branch `claude/bold-cray-4f1lyt`.

### 2026-10-27 UTC - Session load dropped all three quality thresholds when one was invalid
Status: **done** (Claude)

**Root cause.** `load_session_dict` passed outlier sigma, medium and high confidence to `set_quality_controls` (which validates them jointly) inside `try/except Exception: pass`. One out-of-range or malformed value silently discarded the other valid ones too, with no log line.

**Fix.** `DeepSliceAppState._apply_session_quality_controls`: tries the joint apply first; on failure, applies each value individually on top of the current settings, keeps valid ones, and logs a warning naming each rejected value.

**Validation.** New `tests/test_session_quality_controls.py` (5 of 6 fail before the fix); full suite 534 passed, 9 skipped (scikit-image, matplotlib, PySide6 had to be installed in the sandbox). PR: see GitHub branch `claude/wonderful-euler-5agjho`.


### 2026-10-26 UTC - PreferencesDialog get_values/set_values helpers, form layout bindings, and label object names
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added explicit object names on preferences form labels (`prefSpeciesLabel`, `prefThemeLabel`, `prefOutputDirLabel`, `prefQuickNiiLabel`, `prefConsoleLabel`); added `dialog.get_values()` and `dialog.set_values()` helpers; exposed `dialog.form`; updated `_save_and_apply_preferences` to consume `dialog.get_values()`.
- `tests/test_ui_accessibility_and_startup.py`: Added assertions testing form layout, label object names, and programmatic get/set values.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py -v` (18 passed in 9.09s, 0 errors).

### 2026-10-26 UTC - PreferencesDialog Combobox Cursors, Automatic Acceptance Persistence, and Unit Tests
Status: **done** (Antigravity)
- `DeepSlice/gui/main_window.py`: Added pointing hand cursor affordances to `species_combo` and `theme_combo` in `_create_preferences_dialog`; refactored `_save_and_apply_preferences(dialog)` and wired `dialog.accepted` signal so settings are safely and uniformly persisted across interactive and headless test invocations.
- `tests/test_ui_accessibility_and_startup.py`: Expanded `test_preferences_dialog_accessibility_and_reset_to_defaults` to test combobox cursor shapes, headless dialog acceptance, and settings persistence.
- Validation: Verified headlessly with `python -m pytest tests/test_ui_accessibility_and_startup.py -v` (18 passed in 5.41s, 0 errors).

- 2026-12-22T23:50:00Z | Astra | PKG-20261222-notice-metadata | Align only package license metadata to the checked-in notice and upstream package metadata. Built wheel and sdist; old wheel reported GPL despite carrying MIT text. Corrected artifacts carry identical LICENSE and MIT metadata; all 35 other wheel members unchanged. Owner review required before merge. No publication or mirror changes.

## Backlog

- ~~`space_according_to_index` / `enforce_section_ordering` with unaligned sections~~ done 2026-12-18.

## Pending draft review

- 2026-12-22 23:58 UTC - Atlas previews check for the optional NIfTI reader before fetching a volume. Preserve the existing loader and cache; cover local NIfTI slices and offline session guards.
