from __future__ import annotations

import json
import logging
import os
import re
from collections import OrderedDict, deque
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Deque, Dict, List, Optional


from ..read_and_write.atomic_io import write_json_atomic  # noqa: F401  (re-exported)


_logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

from ..coord_post_processing import angle_methods, spacing_and_indexing
from ..coord_post_processing.depth_estimation import calculate_brain_center_depths
from ..metadata import metadata_loader
from ..training import training_utils

if TYPE_CHECKING:
    from ..main import DSModel

SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
ALIGNMENT_COLUMNS = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]
TRAINING_GROUP_MODES = {"parent-folder", "filename-prefix", "full-path"}


def _coerce_bool(value, default: bool = False) -> bool:
    """Coerce JSON-loaded values to bool without falling into the bool("False")=True trap."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    try:
        return bool(value)
    except Exception:
        return default


def _coerce_int(value, default: int, minimum: int | None = None) -> int:
    """Coerce a JSON-loaded value to int, falling back to ``default`` when it is
    missing, non-numeric or non-finite, then clamp to ``minimum``."""
    try:
        if isinstance(value, bool) or value is None:
            raise ValueError
        result = int(float(value)) if not isinstance(value, int) else int(value)
    except (TypeError, ValueError, OverflowError):
        result = int(default)
    if minimum is not None:
        result = max(minimum, result)
    return result


def _coerce_path_list(value) -> List[str]:
    """Coerce a JSON-loaded ``image_paths`` value to a list of non-empty strings.

    A value that is not a list/tuple (None, a bare string, a number, a dict) is a
    structurally broken session and raises ``TypeError``; non-string or blank
    entries inside a list are dropped.
    """
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"session 'image_paths' must be a list, got {type(value).__name__}")
    return [item for item in value if isinstance(item, str) and item.strip()]


_PREDICTION_REQUIRED_COLUMNS = (
    "Filenames", "ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz",
)


def _parse_prediction_rows(value) -> pd.DataFrame:
    """Build the predictions frame from a session's ``predictions`` records.

    Must be a list of row objects; a non-empty table must carry ``Filenames``
    and the nine plane-geometry columns, because every downstream consumer
    (tables, export, angle propagation) indexes them directly. Anything else
    raises ``ValueError`` so the load is rejected before any state is touched.
    """
    if not isinstance(value, (list, tuple)) or not all(isinstance(r, dict) for r in value):
        raise ValueError("session 'predictions' must be a list of row objects")
    frame = pd.DataFrame(list(value))
    if len(frame) > 0:
        missing = [c for c in _PREDICTION_REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(
                "session 'predictions' is missing required column(s): " + ", ".join(missing)
            )
    return frame


_STAIN_NORMALIZATION_MODES = ("none", "reinhard")
_INDEXING_DIRECTIONS = ("rostro-caudal", "caudal-rostro")


def _coerce_direction(value: object) -> Optional[str]:
    """Return a valid indexing direction or None; session files may hold anything."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned if cleaned in _INDEXING_DIRECTIONS else None


# Upper bound on enumerated gap indices in build_index_report.
MAX_REPORTED_MISSING_INDICES = 10_000


class PartialPredictionAvailable(RuntimeError):
    """Raised when ensemble secondary inference fails but primary predictions
    were captured and can be adopted as a partial recovery result.

    The GUI layer catches this exception type explicitly instead of parsing
    sentinel substrings out of generic RuntimeError messages.
    """

    def __init__(self, reason: str):
        super().__init__(str(reason))
        self.reason = str(reason)


def _finite_float(value, fallback: float) -> float:
    """Return ``value`` as a finite float, else ``fallback``.

    Session files are hand-editable JSON, and Python's parser accepts ``NaN``
    and ``Infinity``; ``np.clip`` passes NaN straight through, so a bad value
    would otherwise reach settings that are then used unvalidated.
    """
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return result if np.isfinite(result) else float(fallback)


@dataclass
class DeepSliceAppState:
    is_dirty: bool = False
    species: str = "mouse"
    image_paths: List[str] = field(default_factory=list)
    predictions: Optional[pd.DataFrame] = None
    model: Optional["DSModel"] = None
    section_numbers: bool = True
    legacy_section_numbers: bool = False
    ensemble: Optional[bool] = None
    use_secondary_model: bool = False
    outlier_sigma_threshold: float = 1.5
    confidence_high_threshold: float = 0.75
    confidence_medium_threshold: float = 0.50
    inference_batch_size: int = 8
    tissue_crop_enabled: bool = True
    clahe_enabled: bool = False
    stain_normalization_mode: str = "none"
    quality_gate_enabled: bool = True
    min_resolution_px: int = 500
    blur_variance_threshold: float = 0.0002
    dark_intensity_threshold: float = 0.12
    bright_intensity_threshold: float = 0.93
    saturated_fraction_threshold: float = 0.20
    artifact_blank_fraction_threshold: float = 0.18
    gamma_correction: float = 1.0
    bilateral_denoise_enabled: bool = False
    percentile_normalization_enabled: bool = True
    preserve_color_enabled: bool = False
    tta_enabled: bool = False
    multiscale_enabled: bool = False
    fast_fp16_enabled: bool = False
    section_dropout_passes: int = 0
    confidence_weighted_ensemble: bool = True
    training_seed: int = 42
    training_group_mode: str = "parent-folder"
    training_train_fraction: float = 0.70
    training_val_fraction: float = 0.15
    training_patience: int = 8
    training_lr_factor: float = 0.50
    training_min_lr: float = 1e-6
    training_use_mixed_precision: bool = False
    detected_indexing_direction: Optional[str] = None
    selected_indexing_direction: Optional[str] = None
    undo_stack: Deque[pd.DataFrame] = field(default_factory=lambda: deque(maxlen=50))
    redo_stack: Deque[pd.DataFrame] = field(default_factory=lambda: deque(maxlen=50))
    _config: Optional[dict] = None
    _metadata_path: Optional[str] = None
    # LRU-ordered map of "{species}:{volume_label}" -> full atlas volume.
    # Bounded to _ATLAS_CACHE_MAX_ENTRIES so users toggling species don't
    # keep both large 3D volumes resident forever.
    _atlas_cache: "OrderedDict[str, np.ndarray]" = field(default_factory=OrderedDict)
    _partial_prediction_candidate: Optional[pd.DataFrame] = None
    _partial_prediction_reason: Optional[str] = None

    # Max number of full 3D atlas volumes to keep resident. 1 is enough for
    # the normal single-species workflow; increase if the GUI ever renders
    # slices from two volumes side-by-side.
    _ATLAS_CACHE_MAX_ENTRIES = 1

    def __post_init__(self):
        self._config, self._metadata_path = metadata_loader.load_config()

    def set_species(self, species: str):
        species = species.lower().strip()
        if species not in {"mouse", "rat"}:
            raise ValueError("Species must be one of 'mouse' or 'rat'")
        if self.species != species:
            self.species = species
            self.model = None
            # Keep the OrderedDict type so subsequent LRU operations still work.
            self._atlas_cache.clear()

    def supports_ensemble(self, species: Optional[str] = None) -> bool:
        """Return True if the given species has ensemble inference enabled in config."""
        if species is None:
            species = self.species
        status = (self._config or {}).get("ensemble_status", {})
        return bool(status.get(species, False))

    def prediction_input_errors(self, *, ensemble: bool, use_secondary_model: bool) -> List[str]:
        """Read-only preflight for identifiers and inputs used by the GUI.

        The inference generator and QuickNII export use basenames, not full
        paths. Two different input files with the same basename therefore
        cannot be safely distinguished during curation or downstream export.
        """
        errors: List[str] = []
        if self.species not in {"mouse", "rat"}:
            errors.append("Choose a supported species (Mouse or Rat).")
        elif ensemble and not self.supports_ensemble():
            errors.append(f"Ensemble prediction is not supported for {self.species}; use a single model.")
        config = (self._config or {}).get("weight_file_paths", {}).get(self.species, {})
        secondary = config.get("secondary", {}) or {}
        if use_secondary_model and str(secondary.get("path", "") or "").strip().lower() in {"", "none"}:
            errors.append(f"No secondary model is configured for {self.species}.")
        seen: Dict[str, str] = {}
        for path in self.image_paths:
            name = os.path.basename(path)
            if not os.path.isfile(path):
                errors.append(f"Input image is missing or is not a file: {path}")
            elif os.path.splitext(name)[1].lower() not in SUPPORTED_IMAGE_FORMATS:
                errors.append(f"Unsupported image extension: {name}")
            key = name.casefold()
            if key in seen:
                errors.append(
                    f"Duplicate image filename: {name}. Rename one before alignment "
                    f"({seen[key]} and {path})."
                )
            else:
                seen[key] = path
        return errors

    def set_quality_controls(
        self,
        outlier_sigma: float,
        confidence_medium: float,
        confidence_high: float,
    ):
        outlier_sigma = float(outlier_sigma)
        confidence_medium = float(confidence_medium)
        confidence_high = float(confidence_high)

        if not np.isfinite(outlier_sigma):
            raise ValueError("Outlier sensitivity must be a finite number")
        if not 1.0 <= outlier_sigma <= 3.0:
            raise ValueError("Outlier sensitivity must be between 1.0 and 3.0 sigma")

        if not np.isfinite(confidence_medium) or not np.isfinite(confidence_high):
            raise ValueError("Confidence thresholds must be finite numbers")
        if not 0.05 <= confidence_medium <= 0.95:
            raise ValueError("Medium confidence threshold must be between 0.05 and 0.95")
        if not confidence_medium < confidence_high < 1.0:
            raise ValueError("High confidence threshold must be greater than medium and below 1.0")

        self.outlier_sigma_threshold = outlier_sigma
        self.confidence_medium_threshold = confidence_medium
        self.confidence_high_threshold = confidence_high

    def preprocessing_options(self) -> Dict[str, object]:
        return {
            "tissue_crop": bool(self.tissue_crop_enabled),
            "clahe": bool(self.clahe_enabled),
            "stain_normalization": str(self.stain_normalization_mode),
            "mask_background_norm": True,
            "gamma": float(self.gamma_correction),
            "bilateral_denoise": bool(self.bilateral_denoise_enabled),
            "percentile_normalization": bool(self.percentile_normalization_enabled),
            "preserve_color": bool(self.preserve_color_enabled),
            "min_resolution_px": int(self.min_resolution_px),
            "blur_variance_threshold": float(self.blur_variance_threshold),
            "dark_intensity_threshold": float(self.dark_intensity_threshold),
            "bright_intensity_threshold": float(self.bright_intensity_threshold),
            "saturated_fraction_threshold": float(self.saturated_fraction_threshold),
            "artifact_blank_fraction_threshold": float(self.artifact_blank_fraction_threshold),
        }

    @staticmethod
    def _normalize_training_group_mode(mode: Optional[str]) -> str:
        normalized = str(mode or "parent-folder").strip().lower()
        if normalized not in TRAINING_GROUP_MODES:
            normalized = "parent-folder"
        return normalized

    @staticmethod
    def _training_group_from_path(image_path: str, mode: str) -> str:
        mode = DeepSliceAppState._normalize_training_group_mode(mode)
        absolute_path = os.path.abspath(str(image_path))
        filename = os.path.basename(absolute_path)
        stem = os.path.splitext(filename)[0]

        if mode == "parent-folder":
            parent = os.path.basename(os.path.dirname(absolute_path))
            if str(parent).strip() != "":
                return str(parent)
            return stem

        if mode == "filename-prefix":
            match = re.match(r"(.+?)_s\d{1,5}(?:_|$)", stem, flags=re.IGNORECASE)
            if match is not None and match.group(1).strip() != "":
                return str(match.group(1).strip())
            return stem

        return absolute_path

    def training_options(self) -> Dict[str, object]:
        return {
            "seed": int(max(0, self.training_seed)),
            "group_mode": self._normalize_training_group_mode(self.training_group_mode),
            "train_fraction": float(np.clip(self.training_train_fraction, 0.50, 0.90)),
            "val_fraction": float(np.clip(self.training_val_fraction, 0.05, 0.40)),
            "patience": int(max(1, self.training_patience)),
            "lr_factor": float(np.clip(self.training_lr_factor, 0.05, 0.95)),
            "min_lr": float(np.clip(self.training_min_lr, 1e-8, 1e-3)),
            "mixed_precision": bool(self.training_use_mixed_precision),
        }

    def build_training_split_preview(
        self,
        group_mode: Optional[str] = None,
        train_fraction: Optional[float] = None,
        val_fraction: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, object]:
        if len(self.image_paths) == 0:
            raise ValueError("No images selected")

        options = self.training_options()
        mode = self._normalize_training_group_mode(
            options["group_mode"] if group_mode is None else group_mode
        )
        train_fraction = options["train_fraction"] if train_fraction is None else float(train_fraction)
        val_fraction = options["val_fraction"] if val_fraction is None else float(val_fraction)
        seed = options["seed"] if seed is None else int(seed)

        records = []
        for image_path in self.image_paths:
            abs_path = os.path.abspath(str(image_path))
            records.append(
                {
                    "path": abs_path,
                    "filename": os.path.basename(abs_path),
                    "group_id": self._training_group_from_path(abs_path, mode),
                }
            )

        dataframe = pd.DataFrame(records)
        split = training_utils.split_dataframe_by_group(
            dataframe=dataframe,
            group_column="group_id",
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            seed=seed,
        )

        train_df = split["train"]
        val_df = split["val"]
        test_df = split["test"]

        train_groups = set(train_df["group_id"].astype(str).unique().tolist())
        val_groups = set(val_df["group_id"].astype(str).unique().tolist())
        test_groups = set(test_df["group_id"].astype(str).unique().tolist())
        leakage_free = (
            train_groups.isdisjoint(val_groups)
            and train_groups.isdisjoint(test_groups)
            and val_groups.isdisjoint(test_groups)
        )

        return {
            "group_mode": mode,
            "seed": int(seed),
            "train_fraction": float(train_fraction),
            "val_fraction": float(val_fraction),
            "counts": {
                "total": int(len(dataframe)),
                "train": int(len(train_df)),
                "val": int(len(val_df)),
                "test": int(len(test_df)),
            },
            "group_counts": {
                "train": int(len(train_groups)),
                "val": int(len(val_groups)),
                "test": int(len(test_groups)),
            },
            "leakage_free": bool(leakage_free),
            "train": train_df.reset_index(drop=True),
            "val": val_df.reset_index(drop=True),
            "test": test_df.reset_index(drop=True),
        }

    def save_training_split_manifest(self, output_path: str) -> str:
        if str(output_path).strip() == "":
            raise ValueError("output_path must not be empty")

        split = self.build_training_split_preview()
        payload = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "species": str(self.species),
            "group_mode": split["group_mode"],
            "seed": int(split["seed"]),
            "train_fraction": float(split["train_fraction"]),
            "val_fraction": float(split["val_fraction"]),
            "counts": split["counts"],
            "group_counts": split["group_counts"],
            "leakage_free": bool(split["leakage_free"]),
            "splits": {
                "train": split["train"]["path"].astype(str).tolist(),
                "val": split["val"]["path"].astype(str).tolist(),
                "test": split["test"]["path"].astype(str).tolist(),
            },
        }

        output_path = os.path.abspath(str(output_path))
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        write_json_atomic(output_path, payload, indent=2, sort_keys=True)
        return output_path

    def save_training_metadata_manifest(self, output_path: str) -> str:
        split = self.build_training_split_preview()
        model_version = str(
            self._config.get("DeepSlice_version", {}).get("prerelease", "unknown")
        )

        metadata = training_utils.training_run_metadata(
            species=self.species,
            seed=int(split["seed"]),
            train_size=int(split["counts"]["train"]),
            val_size=int(split["counts"]["val"]),
            test_size=int(split["counts"]["test"]),
            model_version=model_version,
            preprocessing_options=self.preprocessing_options(),
            training_options=self.training_options(),
        )
        metadata["split_group_mode"] = split["group_mode"]
        metadata["split_counts"] = split["counts"]
        metadata["split_group_counts"] = split["group_counts"]
        metadata["split_leakage_free"] = bool(split["leakage_free"])

        output_path = os.path.abspath(str(output_path))
        training_utils.save_training_run_metadata(output_path, metadata)
        return output_path

    def screen_input_quality(self) -> Dict[str, object]:
        if len(self.image_paths) == 0:
            return {
                "total": 0,
                "resolution_mismatch": False,
                "issue_count": 0,
                "issue_paths": [],
                "metrics": [],
                "unreadable_paths": [],
                "unreadable_count": 0,
                "counts": {},
                "dimensions": [],
            }

        from ..neural_network import neural_network

        return neural_network.inspect_image_batch(
            self.image_paths,
            preprocessing_options=self.preprocessing_options(),
        )

    def preview_preprocessed_image(self, image_path: str) -> Dict[str, object]:
        if not image_path:
            raise ValueError("Image path is required for preprocessing preview")
        from ..neural_network import neural_network

        return neural_network.preview_preprocessed_image(
            image_path,
            preprocessing_options=self.preprocessing_options(),
        )

    def ensure_model(self, log_callback=None) -> "DSModel":
        from ..main import DSModel

        if self.model is None or self.model.species != self.species:
            download_callback = None
            if log_callback is not None:
                def download_callback(downloaded, total):
                    if total and total > 0:
                        percent = (downloaded / total) * 100.0
                        log_callback(f"Download progress: {percent:.1f}%")
                    else:
                        log_callback(f"Download progress: {downloaded} bytes")

            if log_callback is not None:
                log_callback(f"Initializing {self.species} model")
            self.model = DSModel(
                self.species,
                download_callback=download_callback,
                log_callback=log_callback,
            )
        if self.predictions is not None:
            self.model.predictions = self.predictions.copy()
        return self.model

    def set_images(self, image_paths: List[str]):
        self.is_dirty = True
        self.clear_partial_prediction_candidate()
        deduplicated = []
        seen = set()
        for path in image_paths:
            absolute_path = os.path.abspath(path)
            if absolute_path in seen:
                continue
            if not os.path.isfile(absolute_path):
                continue
            extension = os.path.splitext(absolute_path)[1].lower()
            if extension not in SUPPORTED_IMAGE_FORMATS:
                continue
            seen.add(absolute_path)
            deduplicated.append(absolute_path)
        self.image_paths = deduplicated

    def add_images(self, image_paths: List[str]):
        self.is_dirty = True
        self.set_images(self.image_paths + image_paths)

    def clear_images(self):
        self.is_dirty = True
        self.image_paths = []
        self.clear_partial_prediction_candidate()

    def remove_image(self, path: str):
        if path in self.image_paths:
            self.image_paths.remove(path)
            self.is_dirty = True

    def has_partial_prediction_candidate(self) -> bool:
        return self._partial_prediction_candidate is not None and len(self._partial_prediction_candidate) > 0

    def partial_prediction_reason(self) -> str:
        return str(self._partial_prediction_reason or "Secondary ensemble pass failed")

    def clear_partial_prediction_candidate(self):
        self._partial_prediction_candidate = None
        self._partial_prediction_reason = None

    def use_partial_prediction_candidate(self, log_callback=None) -> Dict[str, object]:
        if not self.has_partial_prediction_candidate():
            raise ValueError("No partial prediction candidate is available")

        self.is_dirty = True
        self.predictions = self._partial_prediction_candidate.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._sync_model_predictions()

        reason = self.partial_prediction_reason()
        self.clear_partial_prediction_candidate()

        direction = self.detect_indexing_direction()
        self.detected_indexing_direction = direction
        self.selected_indexing_direction = direction

        predicted_thickness_um = None
        if self.section_numbers and len(self.predictions) >= 2:
            try:
                predicted_thickness_um = self.estimate_section_thickness_um()
            except Exception:
                predicted_thickness_um = None

        diagnostics = self._annotate_prediction_diagnostics()

        if log_callback is not None:
            log_callback(
                "Recovered partial prediction result from primary ensemble pass after secondary failure"
            )

        return {
            "slice_count": len(self.predictions),
            "direction": direction,
            "predicted_thickness_um": predicted_thickness_um,
            "partial_recovery": True,
            "partial_reason": reason,
            **diagnostics,
        }

    def image_format_report(self) -> Dict[str, List[str]]:
        supported, unsupported = [], []
        for image_path in self.image_paths:
            extension = os.path.splitext(image_path)[1].lower()
            if extension in SUPPORTED_IMAGE_FORMATS:
                supported.append(image_path)
            else:
                unsupported.append(image_path)
        return {"supported": supported, "unsupported": unsupported}

    def atlas_volume_options(self) -> List[str]:
        volume_config = self._config["volume_paths"][self.species]
        if isinstance(volume_config, dict) and "path" in volume_config and "url" in volume_config:
            return ["MRI"]
        return sorted(list(volume_config.keys()))

    def default_atlas_volume(self) -> str:
        if self.species == "rat":
            return "MRI"
        default_volume = self._config["default_volumes"].get(self.species, "")
        if not str(default_volume).strip():
            available = self.atlas_volume_options()
            return available[0] if available else ""
        return str(default_volume)

    def _resolve_volume_entry(self, volume_key: Optional[str]):
        volume_config = self._config["volume_paths"][self.species]
        if isinstance(volume_config, dict) and "path" in volume_config and "url" in volume_config:
            return "MRI", volume_config

        available = self.atlas_volume_options()
        selected = (volume_key or self.default_atlas_volume()).lower()
        if selected not in available:
            selected = self.default_atlas_volume().lower()
        return selected, volume_config[selected]

    @staticmethod
    def _normalize_atlas_slice(raw_slice: np.ndarray) -> np.ndarray:
        atlas_slice = np.nan_to_num(raw_slice.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if atlas_slice.size == 0:
            return np.zeros((1, 1), dtype=np.uint8)

        low, high = np.percentile(atlas_slice, [1, 99])
        if high <= low:
            low = float(np.min(atlas_slice))
            high = float(np.max(atlas_slice))
        if high <= low:
            return np.zeros_like(atlas_slice, dtype=np.uint8)

        atlas_slice = np.clip(atlas_slice, low, high)
        atlas_slice = (atlas_slice - low) / (high - low)
        atlas_slice = (atlas_slice * 255.0).astype(np.uint8)
        # Keep native X/Z orientation to preserve aspect ratio relative to histology overlays.
        atlas_slice = np.flipud(atlas_slice)
        return atlas_slice

    def get_atlas_slice(
        self,
        depth_value: Optional[float],
        volume_key: Optional[str] = None,
        progress_callback=None,
        log_callback=None,
    ) -> Dict[str, object]:
        volume_label, volume_entry = self._resolve_volume_entry(volume_key)
        cache_key = f"{self.species}:{volume_label}"

        if cache_key not in self._atlas_cache:
            # Check the optional reader before fetching a potentially large volume.
            try:
                import nibabel as nib
            except ImportError as exc:
                raise RuntimeError(
                    "nibabel is required for atlas previews. "
                    "Install with 'pip install DeepSlice[atlas]' or 'pip install nibabel'."
                ) from exc

            if log_callback is not None:
                log_callback(f"Loading atlas volume: {self.species}:{volume_label}")

            def download_callback(downloaded, total):
                if progress_callback is not None:
                    progress_callback(int(downloaded), int(total), "atlas-download")

            local_path = metadata_loader.get_data_path(
                volume_entry,
                self._metadata_path,
                download_callback=download_callback,
            )

            nifti_img = nib.load(local_path)
            volume = nifti_img.get_fdata(dtype=np.float32)
            if volume.ndim == 4:
                volume = volume[..., 0]
            if volume.ndim != 3:
                raise ValueError(f"Atlas volume must be 3D, got shape {volume.shape}")
            self._atlas_cache[cache_key] = volume
            # Evict the oldest entries so we don't hold multiple full 3D
            # atlas volumes in memory when users toggle species/variants.
            while len(self._atlas_cache) > self._ATLAS_CACHE_MAX_ENTRIES:
                evicted_key, _ = self._atlas_cache.popitem(last=False)
                if log_callback is not None:
                    log_callback(f"Evicted cached atlas volume: {evicted_key}")
            if log_callback is not None:
                log_callback(f"Atlas loaded with shape {volume.shape}")

        # Mark this key as most-recently-used so a subsequent lookup keeps it.
        self._atlas_cache.move_to_end(cache_key)
        volume = self._atlas_cache[cache_key]
        if depth_value is None:
            if self.predictions is not None and len(self.predictions) > 0:
                depth_value = float(
                    np.median(
                        calculate_brain_center_depths(
                            self.predictions, species=self.species
                        )
                    )
                )
            else:
                depth_value = float(volume.shape[1] / 2.0)

        if volume.shape[1] == 0:
            raise ValueError("Atlas volume has zero depth along the A-P axis")
        slice_index = int(np.clip(int(round(depth_value)), 0, volume.shape[1] - 1))
        raw_slice = volume[:, slice_index, :]
        image = self._normalize_atlas_slice(raw_slice)

        if progress_callback is not None:
            progress_callback(1, 1, "atlas-ready")

        return {
            "image": image,
            "slice_index": slice_index,
            "depth": float(depth_value),
            "shape": tuple(int(x) for x in volume.shape),
            "volume_label": volume_label,
        }

    def build_index_report(self, legacy_section_numbers: bool = False) -> Dict[str, object]:
        rows = []
        missing_indices: List[int] = []
        missing_total = 0
        duplicate_indices: List[int] = []
        parse_error = None

        filenames = [os.path.basename(path) for path in self.image_paths]
        if len(filenames) == 0:
            return {
                "rows": rows,
                "missing_indices": missing_indices,
                "missing_total": 0,
                "duplicate_indices": duplicate_indices,
                "parse_error": parse_error,
            }

        try:
            detected_indices = spacing_and_indexing.number_sections(
                filenames, legacy=legacy_section_numbers
            )
            detected_indices = [int(index) for index in detected_indices]
            counts = pd.Series(detected_indices).value_counts()
            duplicate_indices = sorted(counts[counts > 1].index.tolist())
            unique_values = sorted(set(detected_indices))
            if len(unique_values) > 1:
                # Walk the gaps between consecutive unique values instead of
                # materialising range(min, max + 1): a filename carrying a
                # large number (a timestamp, say) would otherwise allocate
                # billions of ints. Enumeration is capped for the same reason.
                for low, high in zip(unique_values, unique_values[1:]):
                    room = MAX_REPORTED_MISSING_INDICES - len(missing_indices)
                    if room <= 0:
                        break
                    missing_indices.extend(range(low + 1, min(high, low + 1 + room)))
                missing_total = (
                    unique_values[-1] - unique_values[0] + 1 - len(unique_values)
                )

            for filename, index in zip(filenames, detected_indices):
                status = "OK"
                if index in duplicate_indices:
                    status = "Duplicate"
                rows.append(
                    {
                        "filename": filename,
                        "detected_index": index,
                        "status": status,
                    }
                )
        except Exception as exc:
            parse_error = str(exc)
            for filename in filenames:
                rows.append(
                    {
                        "filename": filename,
                        "detected_index": "",
                        "status": "Parse Error",
                    }
                )

        return {
            "rows": rows,
            "missing_indices": missing_indices,
            "missing_total": missing_total,
            "duplicate_indices": duplicate_indices,
            "parse_error": parse_error,
        }

    def snapshot_predictions(self):
        if self.predictions is None:
            return
        self.undo_stack.append(self.predictions.copy())
        self.redo_stack.clear()

    def _sync_model_predictions(self):
        if self.model is not None and self.predictions is not None:
            self.model.predictions = self.predictions.copy()

    def _recommended_inference_batch_size(
        self,
        requested_batch_size: int,
        log_callback=None,
    ) -> int:
        """Validate and return the batch size to run inference with.

        `run_prediction` is the only caller, and it always passes
        `self.inference_batch_size` (an `int` field that defaults to 8
        and is never `None`). This used to also carry an `Optional`
        "auto-detect" path - a `progress_callback is None` check guarding
        a GPU-probing block - that no call site could ever reach; removed
        rather than left dead. See AGENT_TASK_LOG.md for the two
        auto-detect options considered instead of this cleanup.
        """
        requested = int(requested_batch_size)
        if requested <= 0:
            raise ValueError("inference_batch_size must be a positive integer")
        if requested > 512:
            raise ValueError("inference_batch_size must not exceed 512")
        if log_callback is not None:
            log_callback(f"Using user-configured inference batch size {requested}")
        return requested

    def _annotate_prediction_diagnostics(self) -> Dict[str, object]:
        diagnostics = {
            "out_of_bounds_count": 0,
            "angle_outlier_count": 0,
            "orthogonality_count": 0,
        }
        if self.predictions is None or len(self.predictions) == 0:
            return diagnostics

        try:
            depths = np.asarray(
                calculate_brain_center_depths(self.predictions, species=self.species),
                dtype=float,
            )
            min_depth, max_depth = metadata_loader.get_species_depth_range(self.species)
            out_of_bounds = (depths < float(min_depth)) | (depths > float(max_depth))
            self.predictions["ap_depth"] = depths
            self.predictions["ap_out_of_bounds"] = out_of_bounds.astype(bool)
            diagnostics["out_of_bounds_count"] = int(np.sum(out_of_bounds))
        except Exception as _exc:
            _logger.warning("AP depth bounds check failed (non-fatal): %s", _exc)
            self.predictions["ap_out_of_bounds"] = False

        try:
            u = self.predictions[["ux", "uy", "uz"]].to_numpy(dtype=float)
            v = self.predictions[["vx", "vy", "vz"]].to_numpy(dtype=float)
            uv_dot = np.sum(u * v, axis=1)
            uv_norm = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                uv_cosine = np.where(uv_norm > 1e-9, uv_dot / uv_norm, np.nan)
            orthogonality_flags = (~np.isfinite(uv_cosine)) | (np.abs(uv_cosine) > 0.10)

            self.predictions["uv_dot"] = uv_dot
            self.predictions["uv_cosine"] = uv_cosine
            self.predictions["orthogonality_flag"] = orthogonality_flags.astype(bool)
            diagnostics["orthogonality_count"] = int(np.sum(orthogonality_flags))
        except Exception as _exc:
            _logger.warning("Orthogonality check failed (non-fatal): %s", _exc)
            self.predictions["orthogonality_flag"] = False

        try:
            dv_angles, ml_angles = angle_methods.calculate_angles(self.predictions)
            dv_angles = np.asarray(dv_angles, dtype=float)
            ml_angles = np.asarray(ml_angles, dtype=float)
            n = len(dv_angles)
            neighbor_deviation = np.zeros(n, dtype=float)
            if n >= 3:
                for idx in range(n):
                    dv_neighbors = []
                    ml_neighbors = []
                    if idx > 0:
                        dv_neighbors.append(float(dv_angles[idx - 1]))
                        ml_neighbors.append(float(ml_angles[idx - 1]))
                    if idx + 1 < n:
                        dv_neighbors.append(float(dv_angles[idx + 1]))
                        ml_neighbors.append(float(ml_angles[idx + 1]))
                    if len(dv_neighbors) == 0:
                        continue
                    mean_dv = float(np.mean(dv_neighbors))
                    mean_ml = float(np.mean(ml_neighbors))
                    neighbor_deviation[idx] = float(
                        np.sqrt((dv_angles[idx] - mean_dv) ** 2 + (ml_angles[idx] - mean_ml) ** 2)
                    )

            deviation_std = float(np.std(neighbor_deviation))
            if deviation_std > 1e-9:
                angle_outliers = neighbor_deviation > (3.0 * deviation_std)
            else:
                angle_outliers = np.array([False] * n)

            self.predictions["angle_neighbor_deviation"] = neighbor_deviation
            self.predictions["angle_outlier"] = angle_outliers.astype(bool)
            diagnostics["angle_outlier_count"] = int(np.sum(angle_outliers))
        except Exception as _exc:
            _logger.warning("Angle outlier detection failed (non-fatal): %s", _exc)
            self.predictions["angle_outlier"] = False

        return diagnostics

    def undo(self):
        # Do not flip is_dirty until we know the swap can succeed: raising on an
        # empty stack should not mark the session as modified.
        if len(self.undo_stack) == 0:
            raise ValueError("Nothing to undo")
        if self.predictions is not None:
            self.redo_stack.append(self.predictions.copy())
        self.predictions = self.undo_stack.pop()
        self._sync_model_predictions()
        self.is_dirty = True

    def redo(self):
        if len(self.redo_stack) == 0:
            raise ValueError("Nothing to redo")
        if self.predictions is not None:
            self.undo_stack.append(self.predictions.copy())
        self.predictions = self.redo_stack.pop()
        self._sync_model_predictions()
        self.is_dirty = True

    def run_prediction(
        self,
        section_numbers: bool,
        legacy_section_numbers: bool,
        ensemble: Optional[bool],
        use_secondary_model: bool,
        inference_batch_size: Optional[int] = None,
        progress_callback=None,
        log_callback=None,
        cancel_check=None,
    ) -> Dict[str, object]:
        self.clear_partial_prediction_candidate()
        if len(self.image_paths) == 0:
            raise ValueError("No images selected")

        self.section_numbers = section_numbers
        self.legacy_section_numbers = legacy_section_numbers
        self.ensemble = ensemble
        self.use_secondary_model = use_secondary_model
        if inference_batch_size is not None:
            self.inference_batch_size = int(max(1, inference_batch_size))

        model = self.ensure_model(log_callback=log_callback)
        inference_batch_size = self._recommended_inference_batch_size(
            requested_batch_size=self.inference_batch_size,
            log_callback=log_callback,
        )
        if progress_callback is not None:
            progress_callback(0, max(len(self.image_paths), 1), "prepare")
        try:
            model.predict(
                image_list=self.image_paths,
                ensemble=ensemble,
                section_numbers=section_numbers,
                legacy_section_numbers=legacy_section_numbers,
                use_secondary_model=use_secondary_model,
                batch_size=inference_batch_size,
                preprocessing_options=self.preprocessing_options(),
                tta=self.tta_enabled,
                multi_scale=self.multiscale_enabled,
                fast_fp16=self.fast_fp16_enabled,
                section_dropout_passes=int(max(0, self.section_dropout_passes)),
                confidence_weighted_ensemble=self.confidence_weighted_ensemble,
                progress_callback=progress_callback,
                log_callback=log_callback,
                cancel_check=cancel_check,
            )
        except Exception as exc:
            partial_predictions = getattr(exc, "partial_predictions", None)
            if isinstance(partial_predictions, pd.DataFrame) and len(partial_predictions) > 0:
                self._partial_prediction_candidate = partial_predictions.copy()
                self._partial_prediction_reason = str(exc)
                raise PartialPredictionAvailable(str(exc)) from exc
            raise

        self.is_dirty = True
        self.predictions = model.predictions.copy()
        self.clear_partial_prediction_candidate()
        self.undo_stack.clear()
        self.redo_stack.clear()
        diagnostics = self._annotate_prediction_diagnostics()

        progress_total = max(len(self.predictions), 1)
        if progress_callback is not None:
            progress_callback(max(1, int(round(progress_total * 0.25))), progress_total, "finalize")

        direction = self.detect_indexing_direction()
        self.detected_indexing_direction = direction
        self.selected_indexing_direction = direction

        if progress_callback is not None:
            progress_callback(max(1, int(round(progress_total * 0.60))), progress_total, "finalize")

        predicted_thickness_um = None
        if section_numbers and len(self.predictions) >= 2:
            try:
                predicted_thickness_um = self.estimate_section_thickness_um()
            except Exception:
                predicted_thickness_um = None

        if progress_callback is not None:
            progress_callback(progress_total, progress_total, "finalize")

        return {
            "slice_count": len(self.predictions),
            "direction": direction,
            "predicted_thickness_um": predicted_thickness_um,
            **diagnostics,
        }

    def load_quint(self, filename: str, log_callback=None) -> Dict[str, object]:
        self.clear_partial_prediction_candidate()
        model = self.ensure_model(log_callback=log_callback)
        # `ensure_model()`/`model.load_QUINT()` can still raise past this point
        # (a non-JSON/XML file, malformed QuickNII content, a species-model
        # download failure) - `is_dirty` must not flip until the load has
        # actually succeeded, same rule as `propagate_angles()`/`adjust_angles()`
        # above and `undo()`'s own comment. Clearing it first meant a failed
        # load of an incompatible file silently discarded whatever "unsaved
        # changes" state the session had before the attempt.
        model.load_QUINT(filename)
        self.is_dirty = False
        self.species = model.species
        self.predictions = model.predictions.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._annotate_prediction_diagnostics()

        self.detected_indexing_direction = self.detect_indexing_direction()
        self.selected_indexing_direction = self.detected_indexing_direction

        marker_count = 0
        if "markers" in self.predictions.columns:
            marker_count = int(
                np.sum(
                    [
                        isinstance(marker, (list, tuple)) and len(marker) > 0
                        for marker in self.predictions["markers"]
                    ]
                )
            )

        return {
            "slice_count": len(self.predictions),
            "species": self.species,
            "marker_count": marker_count,
        }

    def save_predictions(self, filename_without_extension: str, output_format: str):
        model = self.ensure_model()
        if self.predictions is None:
            raise ValueError("No predictions available to save")
        model.predictions = self.predictions.copy()
        model.save_predictions(filename_without_extension, output_format=output_format)

    def set_bad_sections(self, bad_sections: List[str], auto: bool = False):
        if self.predictions is None:
            raise ValueError("No predictions available")
        self.is_dirty = True
        self.snapshot_predictions()
        model = self.ensure_model()
        model.predictions = self.predictions.copy()
        model.set_bad_sections(bad_sections, auto=auto)
        self.predictions = model.predictions.copy()

    def curation_risk_scores(self) -> np.ndarray:
        if self.predictions is None:
            raise ValueError("No predictions available")
        if len(self.predictions) == 0:
            return np.zeros(0, dtype=float)

        payload = self.linearity_payload()
        confidence = np.asarray(payload["confidence"], dtype=float)
        outliers = np.asarray(payload["outliers"], dtype=bool)

        risk = 0.55 * (1.0 - np.clip(confidence, 0.0, 1.0))
        risk += 0.20 * outliers.astype(float)

        if "orthogonality_flag" in self.predictions.columns:
            risk += 0.08 * self.predictions["orthogonality_flag"].astype(bool).values.astype(float)
        if "ap_out_of_bounds" in self.predictions.columns:
            risk += 0.08 * self.predictions["ap_out_of_bounds"].astype(bool).values.astype(float)
        if "angle_outlier" in self.predictions.columns:
            risk += 0.07 * self.predictions["angle_outlier"].astype(bool).values.astype(float)
        if "model_disagreement" in self.predictions.columns:
            risk += 0.10 * self.predictions["model_disagreement"].astype(bool).values.astype(float)

        if "ensemble_delta_mean_abs" in self.predictions.columns:
            risk += 0.07 * self._scaled_deviation(self.predictions["ensemble_delta_mean_abs"].values)
        if "tta_coordinate_variance" in self.predictions.columns:
            risk += 0.07 * self._scaled_deviation(self.predictions["tta_coordinate_variance"].values)

        return np.clip(risk, 0.0, 1.0)

    def flag_low_confidence_sections(
        self,
        threshold: Optional[float] = None,
        include_outliers: bool = True,
        include_high_risk: bool = True,
    ) -> int:
        if self.predictions is None:
            raise ValueError("No predictions available")
        if len(self.predictions) == 0:
            return 0

        if threshold is None:
            threshold = float(self.confidence_medium_threshold)
        threshold = float(np.clip(threshold, 0.0, 1.0))

        payload = self.linearity_payload()
        confidence = np.asarray(payload["confidence"], dtype=float)
        mask = confidence < threshold

        if include_outliers:
            mask = mask | np.asarray(payload["outliers"], dtype=bool)
        if include_high_risk:
            mask = mask | (self.curation_risk_scores() >= 0.70)

        if "bad_section" in self.predictions.columns:
            existing = self.predictions["bad_section"].astype(bool).values
        else:
            existing = np.zeros(len(self.predictions), dtype=bool)

        updated = existing | mask
        newly_flagged = int(np.sum(updated & (~existing)))
        if newly_flagged == 0:
            return 0

        self.is_dirty = True
        self.snapshot_predictions()
        self.predictions["bad_section"] = updated.astype(bool)

        if "review_status" not in self.predictions.columns:
            self.predictions["review_status"] = "accepted"
        review = self.predictions["review_status"].astype(str).values
        review[updated] = "review"
        self.predictions["review_status"] = review
        self._sync_model_predictions()
        return newly_flagged

    def _section_positions(self) -> np.ndarray:
        """Where each row sits along the cutting axis, for interpolating depths.

        The section numbers when every row has one, so that a gap in the
        numbers (a lost section) counts as distance. Otherwise the row order,
        which assumes even spacing.
        """
        rows = np.arange(len(self.predictions), dtype=float)
        if "nr" not in self.predictions.columns:
            return rows
        numbers = pd.to_numeric(self.predictions["nr"], errors="coerce").to_numpy(dtype=float)
        return numbers if np.all(np.isfinite(numbers)) else rows

    @staticmethod
    def _interpolate_depth(position, left_position, right_position, left_depth, right_depth) -> float:
        span = right_position - left_position
        # Equal section numbers leave no distance to divide by: use the middle.
        alpha = (position - left_position) / span if span > 0 else 0.5
        return float((1.0 - alpha) * left_depth + alpha * right_depth)

    def interpolate_bad_section_depths(self, max_gap: int = 6) -> int:
        """Place flagged sections between their nearest trusted neighbours.

        The distance to each neighbour is measured in section numbers.
        ``max_gap`` counts the flagged sections in a row, not the numbers.
        Sections without an alignment are neither used nor filled.
        """
        if self.predictions is None:
            raise ValueError("No predictions available")
        if len(self.predictions) < 3:
            return 0
        if "bad_section" not in self.predictions.columns:
            return 0

        bad_mask = self.predictions["bad_section"].astype(bool).values
        if not np.any(bad_mask):
            return 0

        depths = np.asarray(
            calculate_brain_center_depths(self.predictions, species=self.species),
            dtype=float,
        )
        target_depths = depths.copy()
        positions = self._section_positions()
        order = np.argsort(positions, kind="stable")
        order = order[np.isfinite(depths[order])]
        good_ranks = np.where(~bad_mask[order])[0]
        if len(good_ranks) < 2:
            return 0

        replaced = 0
        max_gap = int(max(1, max_gap))

        for rank in np.where(bad_mask[order])[0]:
            left_candidates = good_ranks[good_ranks < rank]
            right_candidates = good_ranks[good_ranks > rank]
            if len(left_candidates) == 0 or len(right_candidates) == 0:
                continue
            left_rank, right_rank = int(left_candidates[-1]), int(right_candidates[0])
            if right_rank - left_rank - 1 > max_gap:
                continue
            idx, left, right = order[rank], order[left_rank], order[right_rank]
            target_depths[idx] = self._interpolate_depth(
                positions[idx], positions[left], positions[right], depths[left], depths[right]
            )
            replaced += 1

        if replaced == 0:
            return 0

        self.is_dirty = True
        self.snapshot_predictions()
        delta = np.where(np.isfinite(depths), target_depths - depths, 0.0)
        self.predictions["oy"] = self.predictions["oy"].astype(float) + delta

        if "review_status" not in self.predictions.columns:
            self.predictions["review_status"] = "accepted"
        review = self.predictions["review_status"].astype(str).values
        for idx in np.where(bad_mask)[0]:
            if np.abs(delta[idx]) > 1e-9:
                review[idx] = "interpolated"
        self.predictions["review_status"] = review

        self._annotate_prediction_diagnostics()
        self._sync_model_predictions()
        return replaced

    def distribute_between_anchors(self, anchors: Dict[int, float]) -> int:
        """Move the series so that each anchored row sits at its known depth.

        ``anchors`` maps row positions to target depths. Rows between two
        anchors are placed by their section number, so a lost section leaves
        its space. Rows outside the anchors move with the nearest one.

        :return: the number of anchors used
        """
        if self.predictions is None:
            raise ValueError("No predictions available")
        n_rows = len(self.predictions)
        usable = {int(row): float(depth) for row, depth in anchors.items() if 0 <= int(row) < n_rows}
        if len(usable) < 2:
            raise ValueError("At least two anchors are required")

        depths = np.asarray(
            calculate_brain_center_depths(self.predictions, species=self.species), dtype=float
        )
        positions = self._section_positions()
        order = np.argsort(positions, kind="stable")
        target_depths = depths.copy()
        anchor_ranks = [rank for rank, row in enumerate(order) if int(row) in usable]

        first, last = int(order[anchor_ranks[0]]), int(order[anchor_ranks[-1]])
        before, after = order[: anchor_ranks[0]], order[anchor_ranks[-1] + 1 :]
        target_depths[before] += usable[first] - depths[first]
        target_depths[after] += usable[last] - depths[last]
        for start_rank, end_rank in zip(anchor_ranks[:-1], anchor_ranks[1:]):
            start, end = int(order[start_rank]), int(order[end_rank])
            for row in order[start_rank + 1 : end_rank]:
                target_depths[row] = self._interpolate_depth(
                    positions[row], positions[start], positions[end], usable[start], usable[end]
                )
        for row, depth in usable.items():
            target_depths[row] = depth

        delta = target_depths - depths
        if not np.all(np.isfinite(delta)):
            raise ValueError("Computed depth correction contains invalid values.")

        self.snapshot_predictions()
        self.predictions["oy"] = self.predictions["oy"].astype(float) + delta
        self.is_dirty = True
        self._annotate_prediction_diagnostics()
        self._sync_model_predictions()
        return len(usable)

    def apply_manual_order(self, ordered_row_indices: List[int]):
        if self.predictions is None:
            raise ValueError("No predictions available")
        if len(ordered_row_indices) != len(self.predictions):
            raise ValueError("Ordered index list does not match prediction length")

        self.is_dirty = True
        self.snapshot_predictions()
        reordered = self.predictions.iloc[ordered_row_indices].reset_index(drop=True)

        # Preserve the set of index numbers while mapping them to the user-defined order.
        if "nr" in reordered.columns:
            sorted_indices = sorted(reordered["nr"].astype(int).tolist())
            reordered["nr"] = sorted_indices

        self.predictions = reordered
        self._sync_model_predictions()

    def propagate_angles(self) -> bool:
        """:return: True if the iterative solver converged, False if it did not.

        The caller has to see this: a non-converging run still writes its best
        available estimate into ``predictions``, so it is indistinguishable
        from a successful one without the flag.
        """
        if self.predictions is None:
            raise ValueError("No predictions available")
        model = self.ensure_model()
        model.predictions = self.predictions.copy()
        # `ensure_model()`/`model.propagate_angles()` can still raise past this
        # point (e.g. a degenerate plane that is parallel to the Y axis) -
        # `is_dirty`/the undo snapshot must not fire until that call has
        # actually returned, same rule as `undo()`'s own comment.
        converged = model.propagate_angles()
        self.is_dirty = True
        self.snapshot_predictions()
        self.predictions = model.predictions.copy()
        return bool(converged)

    def adjust_angles(self, ml_angle: float, dv_angle: float):
        if self.predictions is None:
            raise ValueError("No predictions available")
        model = self.ensure_model()
        model.predictions = self.predictions.copy()
        # Keyword-only to prevent ML/DV positional swaps regressions. This can
        # still raise (out-of-range/non-finite angles) - see the ordering note
        # in propagate_angles() above.
        model.adjust_angles(ML=ml_angle, DV=dv_angle)
        self.is_dirty = True
        self.snapshot_predictions()
        self.predictions = model.predictions.copy()

    def enforce_index_order(self):
        if self.predictions is None:
            raise ValueError("No predictions available")
        model = self.ensure_model()
        model.predictions = self.predictions.copy()
        # Can raise (no "nr" column, or exactly one section) - see the
        # ordering note in propagate_angles() above.
        model.enforce_index_order()
        self.is_dirty = True
        self.snapshot_predictions()
        self.predictions = model.predictions.copy()

    def enforce_index_spacing(self, section_thickness_um: Optional[float] = None):
        if self.predictions is None:
            raise ValueError("No predictions available")
        model = self.ensure_model()
        model.predictions = self.predictions.copy()

        requested_thickness = section_thickness_um
        if requested_thickness is not None and self.selected_indexing_direction is not None:
            if self.selected_indexing_direction == "rostro-caudal":
                requested_thickness = -abs(requested_thickness)
            elif self.selected_indexing_direction == "caudal-rostro":
                requested_thickness = abs(requested_thickness)

        # Can raise (no "nr" column, or exactly one section) - see the
        # ordering note in propagate_angles() above.
        model.enforce_index_spacing(section_thickness=requested_thickness)
        self.is_dirty = True
        self.snapshot_predictions()
        self.predictions = model.predictions.copy()

    def detect_indexing_direction(self) -> Optional[str]:
        if self.predictions is None or "nr" not in self.predictions.columns:
            return None
        if len(self.predictions) < 2:
            return None
        depths = np.array(
            calculate_brain_center_depths(self.predictions, species=self.species)
        )
        return spacing_and_indexing.determine_direction_of_indexing(depths)

    def estimate_section_thickness_um(self) -> float:
        if self.predictions is None:
            raise ValueError("No predictions available")
        if "nr" not in self.predictions.columns:
            raise ValueError("No section numbers available")
        if len(self.predictions) < 2:
            raise ValueError("At least two sections are required")

        bad_sections = None
        if "bad_section" in self.predictions.columns:
            bad_sections = self.predictions["bad_section"].astype(bool).values

        depths = np.array(
            calculate_brain_center_depths(self.predictions, species=self.species)
        )
        thickness_voxels = spacing_and_indexing.calculate_average_section_thickness(
            section_numbers=self.predictions["nr"],
            section_depth=depths,
            bad_sections=bad_sections,
            species=self.species,
        )
        voxel_size = self._config["target_volumes"][self.species]["voxel_size_microns"]
        return float(thickness_voxels * voxel_size)

    @staticmethod
    def _scaled_deviation(values: np.ndarray) -> np.ndarray:
        values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if values.size == 0:
            return values

        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if mad > 1e-9:
            scaled = np.abs(values - median) / (1.4826 * mad)
        else:
            max_value = float(np.max(np.abs(values)))
            if max_value <= 1e-9:
                return np.zeros_like(values, dtype=float)
            scaled = np.abs(values) / max_value
        return np.clip(scaled / 3.0, 0.0, 1.0)

    def linearity_payload(self) -> Dict[str, object]:
        if self.predictions is None:
            raise ValueError("No predictions available")
        if len(self.predictions) == 0:
            raise ValueError("Predictions table is empty")

        predictions = self.predictions.copy()
        # x_values are the section index values used for linearity fitting.
        # When "nr" is present these are actual section numbers (may have gaps);
        # otherwise they are positional indices 1..N. The two are semantically
        # different: positional indices assume evenly-spaced sections.
        if "nr" in predictions.columns:
            x_values = predictions["nr"].astype(float).values
        else:
            x_values = np.arange(1, len(predictions) + 1, dtype=float)

        y_values = np.array(
            calculate_brain_center_depths(predictions, species=self.species),
            dtype=float,
        )
        # Detect rank-deficient input (e.g. all section numbers identical, which
        # would make polyfit raise or return NaNs) and fall back to a flat trend.
        x_unique = np.unique(x_values)
        if len(y_values) > 1 and x_unique.size > 1:
            slope, intercept = np.polyfit(x_values, y_values, 1)
            trend = slope * x_values + intercept
            residuals = y_values - trend
        else:
            slope = 0.0
            intercept = float(np.mean(y_values)) if y_values.size else 0.0
            trend = np.full_like(y_values, intercept, dtype=float)
            residuals = np.zeros_like(y_values, dtype=float)

        section_numbers_for_weighting = (
            predictions["nr"].astype(int).tolist()
            if "nr" in predictions.columns
            else list(range(1, len(predictions) + 1))
        )
        try:
            weights = spacing_and_indexing.calculate_weighted_accuracy(
                section_numbers=section_numbers_for_weighting,
                depths=y_values.tolist(),
                species=self.species,
                bad_sections=None,
                method="weighted",
            )
            weights = np.array(weights, dtype=float)
        except Exception:
            weights = np.ones(len(predictions), dtype=float)

        max_weight = float(np.max(weights)) if len(weights) else 1.0
        if max_weight <= 0:
            normalized_weights = np.ones(len(weights), dtype=float)
        else:
            normalized_weights = weights / max_weight

        dv_angles, ml_angles = angle_methods.calculate_angles(predictions)
        dv_angles = np.array(dv_angles, dtype=float)
        ml_angles = np.array(ml_angles, dtype=float)
        if len(dv_angles) > 0:
            try:
                mean_dv, mean_ml = angle_methods.get_mean_angle(
                    dv_angles,
                    ml_angles,
                    method="weighted_mean",
                    depths=y_values,
                    species=self.species,
                )
            except Exception:
                mean_dv = float(np.mean(dv_angles))
                mean_ml = float(np.mean(ml_angles))
            angle_deviation = np.sqrt((dv_angles - mean_dv) ** 2 + (ml_angles - mean_ml) ** 2)
        else:
            angle_deviation = np.zeros(len(predictions), dtype=float)

        spacing_deviation = np.zeros(len(predictions), dtype=float)
        if len(predictions) > 1:
            depth_steps = np.diff(y_values)
            index_steps = np.diff(x_values)
            with np.errstate(divide="ignore", invalid="ignore"):
                normalized_steps = np.where(
                    np.abs(index_steps) > 1e-9,
                    depth_steps / index_steps,
                    np.nan,
                )
            finite_steps = normalized_steps[np.isfinite(normalized_steps)]
            if finite_steps.size > 0:
                median_step = float(np.median(finite_steps))
                step_deviation = np.abs(normalized_steps - median_step)
                for index in range(len(predictions)):
                    adjacent = []
                    if index > 0 and np.isfinite(step_deviation[index - 1]):
                        adjacent.append(float(step_deviation[index - 1]))
                    if index < len(step_deviation) and np.isfinite(step_deviation[index]):
                        adjacent.append(float(step_deviation[index]))
                    spacing_deviation[index] = float(np.mean(adjacent)) if adjacent else 0.0

        residual_component = 1.0 - self._scaled_deviation(np.abs(residuals))
        angle_component = 1.0 - self._scaled_deviation(angle_deviation)
        spacing_component = 1.0 - self._scaled_deviation(spacing_deviation)
        center_component = np.clip(normalized_weights, 0.0, 1.0)

        confidence = (
            (0.40 * residual_component)
            + (0.30 * angle_component)
            + (0.15 * spacing_component)
            + (0.15 * center_component)
        )
        confidence = np.clip(confidence, 0.0, 1.0)

        outlier_sigma = float(np.clip(self.outlier_sigma_threshold, 1.0, 3.0))
        medium_threshold = float(np.clip(self.confidence_medium_threshold, 0.05, 0.95))
        high_threshold = float(
            np.clip(self.confidence_high_threshold, max(medium_threshold + 0.01, 0.06), 0.99)
        )

        bad_sections = np.array([False] * len(predictions))
        if "bad_section" in predictions.columns:
            bad_sections = predictions["bad_section"].astype(bool).values

        confidence[bad_sections] = 0.0
        confidence_level = np.where(
            confidence >= high_threshold,
            "high",
            np.where(confidence >= medium_threshold, "medium", "low"),
        )

        residual_std = float(np.std(residuals))
        if residual_std == 0:
            residual_outliers = np.array([False] * len(residuals))
        else:
            residual_outliers = np.abs(residuals) > (outlier_sigma * residual_std)
        outliers = (confidence < medium_threshold) | residual_outliers | bad_sections

        return {
            "x": x_values,
            "y": y_values,
            "trend": trend,
            "residuals": residuals,
            "outliers": outliers,
            "weights": normalized_weights,
            "confidence": confidence,
            "confidence_level": confidence_level,
            "angle_deviation": angle_deviation,
            "spacing_deviation": spacing_deviation,
            "confidence_components": {
                "residual": residual_component,
                "angle": angle_component,
                "spacing": spacing_component,
                "center_weight": center_component,
            },
            "filenames": predictions["Filenames"].astype(str).values,
            "bad_section": bad_sections,
            "slope": slope,
            "intercept": intercept,
        }

    def summary_metrics(self) -> Dict[str, float]:
        if self.predictions is None:
            return {
                "processed": 0,
                "excluded": 0,
                "mean_angular_deviation": 0.0,
                "slice_count": 0,
                "mean_dv": 0.0,
                "mean_ml": 0.0,
                "std_dv": 0.0,
                "std_ml": 0.0,
            }

        excluded = 0
        if "bad_section" in self.predictions.columns:
            excluded = int(self.predictions["bad_section"].astype(bool).sum())

        processed = int(len(self.predictions) - excluded)

        dv_angles, ml_angles = angle_methods.calculate_angles(self.predictions)
        dv_angles = np.array(dv_angles, dtype=float)
        ml_angles = np.array(ml_angles, dtype=float)

        if len(dv_angles) == 0:
            mean_angular_deviation = 0.0
            mean_dv = 0.0
            mean_ml = 0.0
            std_dv = 0.0
            std_ml = 0.0
        else:
            mean_dv = float(np.mean(dv_angles))
            mean_ml = float(np.mean(ml_angles))
            std_dv = float(np.std(dv_angles))
            std_ml = float(np.std(ml_angles))
            mean_angular_deviation = float(
                np.mean(np.sqrt((dv_angles - mean_dv) ** 2 + (ml_angles - mean_ml) ** 2))
            )

        return {
            "processed": processed,
            "excluded": excluded,
            "mean_angular_deviation": mean_angular_deviation,
            "slice_count": int(len(self.predictions)),
            "mean_dv": mean_dv,
            "mean_ml": mean_ml,
            "std_dv": std_dv,
            "std_ml": std_ml,
        }

    def to_session_dict(self) -> Dict[str, object]:
        prediction_records = None
        if self.predictions is not None:
            prediction_records = json.loads(self.predictions.to_json(orient="records"))

        return {
            "session_format": "deepslice_gui_v1",
            "species": self.species,
            "image_paths": self.image_paths,
            "section_numbers": self.section_numbers,
            "legacy_section_numbers": self.legacy_section_numbers,
            "ensemble": self.ensemble,
            "use_secondary_model": self.use_secondary_model,
            "inference_batch_size": int(self.inference_batch_size),
            "outlier_sigma_threshold": float(self.outlier_sigma_threshold),
            "confidence_high_threshold": float(self.confidence_high_threshold),
            "confidence_medium_threshold": float(self.confidence_medium_threshold),
            "tissue_crop_enabled": bool(self.tissue_crop_enabled),
            "clahe_enabled": bool(self.clahe_enabled),
            "stain_normalization_mode": str(self.stain_normalization_mode),
            "quality_gate_enabled": bool(self.quality_gate_enabled),
            "min_resolution_px": int(self.min_resolution_px),
            "blur_variance_threshold": float(self.blur_variance_threshold),
            "dark_intensity_threshold": float(self.dark_intensity_threshold),
            "bright_intensity_threshold": float(self.bright_intensity_threshold),
            "saturated_fraction_threshold": float(self.saturated_fraction_threshold),
            "artifact_blank_fraction_threshold": float(self.artifact_blank_fraction_threshold),
            "gamma_correction": float(self.gamma_correction),
            "bilateral_denoise_enabled": bool(self.bilateral_denoise_enabled),
            "percentile_normalization_enabled": bool(self.percentile_normalization_enabled),
            "preserve_color_enabled": bool(self.preserve_color_enabled),
            "tta_enabled": bool(self.tta_enabled),
            "multiscale_enabled": bool(self.multiscale_enabled),
            "fast_fp16_enabled": bool(self.fast_fp16_enabled),
            "section_dropout_passes": int(max(0, self.section_dropout_passes)),
            "confidence_weighted_ensemble": bool(self.confidence_weighted_ensemble),
            "training_seed": int(max(0, self.training_seed)),
            "training_group_mode": self._normalize_training_group_mode(self.training_group_mode),
            "training_train_fraction": float(np.clip(self.training_train_fraction, 0.50, 0.90)),
            "training_val_fraction": float(np.clip(self.training_val_fraction, 0.05, 0.40)),
            "training_patience": int(max(1, self.training_patience)),
            "training_lr_factor": float(np.clip(self.training_lr_factor, 0.05, 0.95)),
            "training_min_lr": float(np.clip(self.training_min_lr, 1e-8, 1e-3)),
            "training_use_mixed_precision": bool(self.training_use_mixed_precision),
            "detected_indexing_direction": self.detected_indexing_direction,
            "selected_indexing_direction": self.selected_indexing_direction,
            "predictions": prediction_records,
        }

    def _apply_session_quality_controls(self, outlier_sigma, confidence_medium, confidence_high):
        """Apply session quality thresholds, keeping every valid one.

        ``set_quality_controls`` validates the three values together, so one
        out-of-range or malformed value used to make a bare ``except`` drop
        the other two as well, silently. Here each rejected value falls back
        to the current setting (with a warning) and the rest are applied.
        """
        current = {
            "outlier_sigma": self.outlier_sigma_threshold,
            "confidence_medium": self.confidence_medium_threshold,
            "confidence_high": self.confidence_high_threshold,
        }
        requested = {
            "outlier_sigma": outlier_sigma,
            "confidence_medium": confidence_medium,
            "confidence_high": confidence_high,
        }
        try:
            self.set_quality_controls(**requested)
            return
        except (TypeError, ValueError):
            pass
        accepted = dict(current)
        for name in ("outlier_sigma", "confidence_medium", "confidence_high"):
            trial = dict(accepted)
            trial[name] = requested[name]
            probe = (self.outlier_sigma_threshold, self.confidence_medium_threshold, self.confidence_high_threshold)
            try:
                self.set_quality_controls(**trial)
                accepted = trial
            except (TypeError, ValueError):
                _logger.warning(
                    "load_session_dict: ignoring invalid %s value %r from session", name, requested[name]
                )
            finally:
                (
                    self.outlier_sigma_threshold,
                    self.confidence_medium_threshold,
                    self.confidence_high_threshold,
                ) = probe
        self.set_quality_controls(**accepted)

    def load_session_dict(self, payload: Dict[str, object]):
        if not isinstance(payload, dict):
            raise TypeError(
                f"A session file must contain a JSON object, not {type(payload).__name__}"
            )
        self.clear_partial_prediction_candidate()
        # Parse the blocks that can still raise BEFORE touching any state, so a
        # structurally broken session is rejected whole instead of leaving
        # every earlier field applied and every later one not.
        parsed_image_paths = _coerce_path_list(payload.get("image_paths", []))
        prediction_rows = payload.get("predictions", None)
        parsed_predictions = None if prediction_rows is None else _parse_prediction_rows(prediction_rows)
        # Do not flip is_dirty until the payload has actually been applied -
        # several fields below raise on malformed input (bad numeric
        # coercions, a non-list `image_paths`), and raising here must not
        # silently discard whatever genuinely-unsaved edits the session
        # already had. See load_quint's identical fix for the same reason.
        # Route species changes through set_species() so the atlas cache and
        # loaded model are invalidated when the species actually changes.
        target_species = str(payload.get("species", "mouse")).strip().lower()
        try:
            self.set_species(target_species)
        except ValueError:
            self.species = "mouse"
        self.image_paths = parsed_image_paths
        self.section_numbers = _coerce_bool(payload.get("section_numbers", True), True)
        self.legacy_section_numbers = _coerce_bool(payload.get("legacy_section_numbers", False))
        ensemble_value = payload.get("ensemble", None)
        # ensemble is a tri-state (None / True / False); preserve None but coerce strings.
        self.ensemble = None if ensemble_value is None else _coerce_bool(ensemble_value)
        self.use_secondary_model = _coerce_bool(payload.get("use_secondary_model", False))
        self.inference_batch_size = _coerce_int(
            payload.get("inference_batch_size"), self.inference_batch_size, minimum=1
        )

        self.tissue_crop_enabled = _coerce_bool(payload.get("tissue_crop_enabled"), self.tissue_crop_enabled)
        self.clahe_enabled = _coerce_bool(payload.get("clahe_enabled"), self.clahe_enabled)
        raw_stain_mode = payload.get("stain_normalization_mode")
        stain_mode = "" if raw_stain_mode is None else str(raw_stain_mode).strip().lower()
        if stain_mode in _STAIN_NORMALIZATION_MODES:
            self.stain_normalization_mode = stain_mode
        self.quality_gate_enabled = _coerce_bool(payload.get("quality_gate_enabled"), self.quality_gate_enabled)
        self.min_resolution_px = _coerce_int(payload.get("min_resolution_px"), self.min_resolution_px, minimum=64)
        self.blur_variance_threshold = _finite_float(
            payload.get("blur_variance_threshold"), self.blur_variance_threshold
        )
        self.dark_intensity_threshold = _finite_float(
            payload.get("dark_intensity_threshold"), self.dark_intensity_threshold
        )
        self.bright_intensity_threshold = _finite_float(
            payload.get("bright_intensity_threshold"), self.bright_intensity_threshold
        )
        self.saturated_fraction_threshold = _finite_float(
            payload.get("saturated_fraction_threshold"), self.saturated_fraction_threshold
        )
        self.artifact_blank_fraction_threshold = _finite_float(
            payload.get("artifact_blank_fraction_threshold"), self.artifact_blank_fraction_threshold
        )
        gamma_value = _finite_float(payload.get("gamma_correction"), self.gamma_correction)
        self.gamma_correction = float(np.clip(gamma_value, 0.5, 2.0))
        self.bilateral_denoise_enabled = _coerce_bool(payload.get("bilateral_denoise_enabled"), self.bilateral_denoise_enabled)
        self.percentile_normalization_enabled = _coerce_bool(payload.get("percentile_normalization_enabled"), self.percentile_normalization_enabled)
        self.preserve_color_enabled = _coerce_bool(payload.get("preserve_color_enabled"), self.preserve_color_enabled)
        self.tta_enabled = _coerce_bool(payload.get("tta_enabled"), self.tta_enabled)
        self.multiscale_enabled = _coerce_bool(payload.get("multiscale_enabled"), self.multiscale_enabled)
        self.fast_fp16_enabled = _coerce_bool(payload.get("fast_fp16_enabled"), self.fast_fp16_enabled)
        self.section_dropout_passes = _coerce_int(
            payload.get("section_dropout_passes"), self.section_dropout_passes, minimum=0
        )
        self.confidence_weighted_ensemble = _coerce_bool(payload.get("confidence_weighted_ensemble"), self.confidence_weighted_ensemble)

        self.training_seed = _coerce_int(payload.get("training_seed"), self.training_seed, minimum=0)
        self.training_group_mode = self._normalize_training_group_mode(
            payload.get("training_group_mode", self.training_group_mode)
        )
        self.training_train_fraction = float(
            np.clip(_finite_float(payload.get("training_train_fraction"), self.training_train_fraction), 0.50, 0.90)
        )
        self.training_val_fraction = float(
            np.clip(_finite_float(payload.get("training_val_fraction"), self.training_val_fraction), 0.05, 0.40)
        )
        if self.training_train_fraction + self.training_val_fraction >= 0.99:
            self.training_val_fraction = max(0.05, 0.98 - self.training_train_fraction)
        self.training_patience = _coerce_int(payload.get("training_patience"), self.training_patience, minimum=1)
        self.training_lr_factor = float(
            np.clip(_finite_float(payload.get("training_lr_factor"), self.training_lr_factor), 0.05, 0.95)
        )
        self.training_min_lr = float(
            np.clip(_finite_float(payload.get("training_min_lr"), self.training_min_lr), 1e-8, 1e-3)
        )
        self.training_use_mixed_precision = _coerce_bool(payload.get("training_use_mixed_precision"), self.training_use_mixed_precision)

        self._apply_session_quality_controls(
            payload.get("outlier_sigma_threshold", self.outlier_sigma_threshold),
            payload.get("confidence_medium_threshold", self.confidence_medium_threshold),
            payload.get("confidence_high_threshold", self.confidence_high_threshold),
        )

        self.detected_indexing_direction = _coerce_direction(payload.get("detected_indexing_direction"))
        self.selected_indexing_direction = _coerce_direction(payload.get("selected_indexing_direction"))

        # Surface missing-file warnings so users notice a relocated dataset
        # before they hit "Run alignment" and get an obscure IO error.
        self.missing_image_paths: List[str] = [
            str(path)
            for path in self.image_paths
            if path and not os.path.isfile(str(path))
        ]
        if self.missing_image_paths:
            _logger.warning(
                "load_session_dict: %d image path(s) referenced by session are missing on disk",
                len(self.missing_image_paths),
            )

        if prediction_rows is None:
            self.predictions = None
        else:
            self.predictions = parsed_predictions
            if len(self.predictions) > 0:
                self._annotate_prediction_diagnostics()

        self.undo_stack.clear()
        self.redo_stack.clear()
        if self.model is not None and self.model.species != self.species:
            self.model = None
        self._sync_model_predictions()
        self.is_dirty = False
