"""Regression tests for the atlas volume LRU cache in DeepSliceAppState.

The cache used to be an unbounded dict that could hold both the mouse
(~74 MB) and rat (~200+ MB) 3D volumes at once. It is now an
OrderedDict capped at DeepSliceAppState._ATLAS_CACHE_MAX_ENTRIES so
users who toggle species don't keep both resident."""
from __future__ import annotations

import pathlib
import sys
from collections import OrderedDict
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from DeepSlice.gui.state import DeepSliceAppState
from DeepSlice.metadata import metadata_loader


def test_atlas_cache_uses_ordered_dict_by_default():
    state = DeepSliceAppState(species="mouse")
    assert isinstance(state._atlas_cache, OrderedDict)


def test_atlas_cache_evicts_oldest_when_max_reached():
    state = DeepSliceAppState(species="mouse")
    # Simulate two volumes being cached; the cap is 1 by default so the
    # first entry must be evicted when the second is inserted.
    state._atlas_cache["mouse:nissl"] = np.zeros((4, 4, 4), dtype=np.float32)
    state._atlas_cache["rat:MRI"] = np.ones((4, 4, 4), dtype=np.float32)
    # Manually apply the same eviction the loader performs.
    while len(state._atlas_cache) > state._ATLAS_CACHE_MAX_ENTRIES:
        state._atlas_cache.popitem(last=False)
    assert list(state._atlas_cache.keys()) == ["rat:MRI"]


def test_set_species_clear_preserves_ordered_dict_type():
    """Changing species used to reset the cache to a plain dict, which broke
    the subsequent LRU eviction path (dict has no move_to_end/popitem(last=)).
    Now the cache is cleared in place."""
    state = DeepSliceAppState(species="mouse")
    original_cache_id = id(state._atlas_cache)
    state._atlas_cache["mouse:nissl"] = np.zeros((2, 2, 2), dtype=np.float32)
    state.set_species("rat")
    assert isinstance(state._atlas_cache, OrderedDict)
    assert id(state._atlas_cache) == original_cache_id
    assert len(state._atlas_cache) == 0


@pytest.mark.parametrize("species", ["mouse", "rat"])
def test_missing_reader_never_requests_uncached_atlas(monkeypatch, species):
    state = DeepSliceAppState(species=species)
    monkeypatch.setitem(sys.modules, "nibabel", None)
    fetch = Mock(return_value="unused.nii")
    monkeypatch.setattr(metadata_loader, "get_data_path", fetch)
    messages, progress = [], Mock()

    with pytest.raises(RuntimeError, match="nibabel is required"):
        state.get_atlas_slice(1, log_callback=messages.append, progress_callback=progress)

    fetch.assert_not_called()
    progress.assert_not_called()
    assert not messages
    assert not state._atlas_cache


def test_local_volume_load_and_cached_slice_without_reader(tmp_path, monkeypatch):
    nib = pytest.importorskip("nibabel")
    state = DeepSliceAppState(species="mouse")
    volume = np.arange(60, dtype=np.float32).reshape(4, 3, 5)
    path = tmp_path / "synthetic.nii"
    nib.save(nib.Nifti1Image(volume, np.eye(4)), path)
    fetch = Mock(return_value=str(path))
    monkeypatch.setattr(metadata_loader, "get_data_path", fetch)

    first = state.get_atlas_slice(1, volume_key="nissl")
    assert first["volume_label"] == "nissl"
    assert first["shape"] == volume.shape and first["slice_index"] == 1
    raw = volume[:, 1, :]
    low, high = np.percentile(raw, [1, 99])
    expected = (np.clip((raw - low) / (high - low), 0, 1) * 255).astype(np.uint8)[::-1]
    np.testing.assert_array_equal(first["image"], expected)

    monkeypatch.setitem(sys.modules, "nibabel", None)
    again = state.get_atlas_slice(1, volume_key="nissl")
    np.testing.assert_array_equal(again["image"], first["image"])
    fetch.assert_called_once()
