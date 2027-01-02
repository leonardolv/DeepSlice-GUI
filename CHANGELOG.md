# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog and this project follows Semantic Versioning where possible.

## [Unreleased]

### Added
- Added explicit API precondition checks in DSModel methods that require predictions.
- Added convergence-based angle propagation loop stability check.
- Added robust prediction runtime checks for non-finite outputs.
- Added configurable inference batch size support through DSModel.predict.
- Added changelog tracking for project-level changes.

### Changed
- Hardened plane geometry calculations against zero-division in depth and axis computations.
- Replaced fragile secondary-weight string sentinel logic with explicit None handling.
- Updated TensorFlow dependency constraint to `tensorflow>=2.13,<3.0`.
- Filled previously empty neural network architecture module with compatibility exports.

### Fixed
- Fixed the AP depth of tilted mouse sections. It was read at x = 264, z = 228 instead of the middle of the Allen atlas (x = 228, z = 160), about 300 um away for a section tilted 10 degrees from top to bottom. Depths match DeepSlice 1.3.1 again. Rat is not affected.
- Fixed mutable shared default markers list construction in QUINT JSON writer.
- Improved inference error surfacing by wrapping model prediction failures with actionable RuntimeError messages.
- Fixed `initialise_network()` crashing with `TypeError: Xception() got an unexpected keyword argument 'name'` on every mouse/rat prediction run against the officially pinned `tensorflow>=2.13,<2.16` range — a regression introduced while wiring up name-based weight resolution.
