# DeepSlice-GUI - AI development rules

A desktop app (PySide6) that aligns brain sections to an atlas and exports them for QuickNII. It is built on the DeepSlice engine, which is in the same repository.

## Before you start

1. Read [AGENTS.md](AGENTS.md) for shared rules, claims and review.
2. Check the In Progress sections of `AGENT_TASK_LOG.md` and `GUI_UX_TASK_LOG.md`, and open pull requests, before you claim work. Do not read the whole logs.
3. Trust the code over a guide. If they disagree, check the behavior and correct the guide.

## Where things are

- `DeepSlice/gui/` is the desktop app. `deepslice-gui` or `python -m DeepSlice.gui.app` starts it.
- `DeepSlice/gui/main_window.py` is very large. Search for the method you need instead of reading the whole file.
- `DeepSlice/gui/state.py` holds the session and results. `workers.py` runs long jobs.
- `DeepSlice/neural_network/`, `coord_post_processing/` and `training/` are the engine. `read_and_write/` holds the QuickNII files.

## Rules

- Do not change predictions, section order, spacing, angles or species settings silently. They change scientific results.
- Mouse uses the Allen CCFv3 atlas and rat uses Waxholm, which is beta. Never mix them, and keep the beta label.
- Images are matched to results by file name. Keep names unique and unchanged in the export.
- Present automatic alignment as a proposal for the user to check, never as ground truth.
- QuickNII JSON, XML and CSV files must open again with the same values. Write files with `read_and_write/atomic_io.py`.
- Keep the DeepSlice, Allen and Waxholm citations.
- The owner has decided that all his apps are dark only. Do not add or extend other themes. A light theme still exists. Remove it only as a separate change. This covers the interface, not section images, plots or reports.

## Tests

- `python -m pytest -q`. `tests/conftest.py` sets offscreen mode and replaces dialogs.
- The tests do not download model weights or check real alignment accuracy. Say so when a change affects predictions.

## Documentation

When a control or workflow changes, update `docs/DeepSlice-Tutorial.html` and `docs/gui_help.html` in the same pull request.

## Delivery

- Work on a branch and open a pull request. Never push to `main` directly. Where `AGENTS.md` says `git push`, push the task branch only.
- This is a fork of `PolarBean/DeepSlice`. Open pull requests only in the owner's repository, never upstream. Keep upstream code, license and citations intact unless the change needs them.
- Before you call a failing test an existing problem, run it on a clean `main`.
- Keep this file short. Put detail in `docs/`.
