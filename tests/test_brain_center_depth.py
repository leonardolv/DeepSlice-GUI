"""Depths are read where the plane crosses the middle of the brain.

The expected values solve the image corner equation directly and do not use
the plane equation that the app uses.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from DeepSlice.coord_post_processing.depth_estimation import (
    ATLAS_DIMS,
    calculate_brain_center_depth,
)
from DeepSlice.metadata import metadata_loader

EXAMPLES = Path(__file__).parents[1] / "examples" / "example_brain" / "GLTa"
# Left-right and up-down middle of the 25 um Allen and 39 um Waxholm volumes.
MIDDLE = {"mouse": (228.0, 160.0), "rat": (256.0, 256.0)}


def depth_at(section, x, z):
    o, u, v = np.reshape(np.asarray(section, dtype=float), (3, 3))
    across, down = np.linalg.solve(
        [[u[0], v[0]], [u[2], v[2]]], [x - o[0], z - o[2]])
    return o[1] + across * u[1] + down * v[1]


def tilted(species, depth, left_right, up_down):
    """A section that crosses the middle of the brain at `depth`."""
    x, z = MIDDLE[species]
    return [2 * x, depth + x * left_right + z * up_down, 2 * z,
            -2 * x, -2 * x * left_right, 0.0,
            0.0, -2 * z * up_down, -2 * z]


@pytest.mark.parametrize("species", ["mouse", "rat"])
@pytest.mark.parametrize("left_right,up_down", [
    (0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (-0.12, 0.2)])
def test_a_tilted_section_keeps_the_depth_of_its_middle(species, left_right, up_down):
    section = tilted(species, 250.0, left_right, up_down)
    assert depth_at(section, *MIDDLE[species]) == pytest.approx(250.0)
    assert calculate_brain_center_depth(section, species) == pytest.approx(250.0)


@pytest.mark.parametrize("name", ["GLTa.json", "MyResults.json"])
def test_example_brain_is_read_at_the_middle_of_the_atlas(name):
    slices = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))["slices"]
    sections = np.array([s["anchoring"] for s in slices], dtype=float)
    # The images themselves are centred there, give or take 15 voxels.
    centers = (sections[:, :3] + sections[:, 3:6] / 2 + sections[:, 6:] / 2).mean(axis=0)
    assert centers[[0, 2]] == pytest.approx(MIDDLE["mouse"], abs=15)
    for section in sections:
        assert calculate_brain_center_depth(section) == pytest.approx(
            depth_at(section, *MIDDLE["mouse"]))


@pytest.mark.parametrize("species", ["mouse", "rat"])
def test_front_back_size_matches_the_depth_range(species):
    assert ATLAS_DIMS[species][1] == metadata_loader.get_species_depth_range(species)[1]
