"""Shared helpers: tiny model configs, synthetic batches and synthetic t-series directories."""

from pathlib import Path

import numpy as np
import pytest
import tifffile as tif
import torch

from cosdd import utils


def tiny_config(crop, discretised=True, direct=True, checkpointed=False, precision="32"):
    """Smallest config that exercises every model component."""
    cfg = {
        "model-name": "tiny",
        "data": {"number-dimensions": len(crop)},
        "train-parameters": {
            "crop-size": list(crop),
            "batch-size": 1,
            "number-grad-batches": 1,
            "use-direct-denoiser": direct,
            "free-bits": 0.0,
        },
        "hyper-parameters": {
            "s-code-channels": 8,
            "number-layers": 2,
            "number-components": 2,
            "discretised": discretised,
            "noise-direction": "x",
            "scale-initialisation": True,
        },
        "memory": {"checkpointed": checkpointed, "precision": precision, "gpu": [0], "num-workers": 0},
    }
    return utils.get_defaults(cfg)


# Crop sizes for each dimensionality. Every axis downsamples to at least 2,
# so reflect padding is valid everywhere.
CROPS = {1: (32,), 2: (16, 16), 3: (4, 8, 8), 4: (2, 4, 8, 8)}


def raw_discrete_batch(shape, n_vals=50, seed=0):
    """A batch of raw integer data as the training datasets yield it, and its mean and std."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, n_vals, shape, generator=g).float()

    def expand(v):
        return torch.full((shape[0],) + (1,) * (len(shape) - 1), float(v))

    batch = {
        "x": raw,
        "movie_idx": torch.zeros(shape[0], dtype=torch.long),
        "min": expand(0),
        "max": expand(n_vals - 1),
    }
    return batch, raw.mean(), raw.std()


def discrete_batch(shape, n_vals=50, seed=0):
    """`raw_discrete_batch`'s batch normalised with its own statistics, as `Hub.normalise` does."""
    batch, mean, std = raw_discrete_batch(shape, n_vals, seed)
    return {
        "x": (batch["x"] - mean) / std,
        "movie_idx": batch["movie_idx"],
        "min": (batch["min"] - mean) / std,
        "max": (batch["max"] - mean) / std,
        "num_vals": batch["max"] - batch["min"] + 1,
    }


def set_mean_std(model, mean, std):
    """Sets the normalisation statistics a model otherwise gets from the datamodule."""
    model.data_mean.fill_(float(mean))
    model.data_std.fill_(float(std))


FRAME_SHAPE = (4, 16, 16)  # (Z, Y, X)
N_FRAMES = 6
RANGE = 80  # max - min of every directory


def make_tseries_dir(path, offset, seed, shifts=None):
    """Writes a directory of integer (Z, Y, X) frames with motion correction files.

    Every frame contains exactly `offset` (the directory's min) and
    `offset + RANGE` (its max).
    """
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    for t in range(N_FRAMES):
        frame = rng.integers(offset + 3, offset + 60, size=FRAME_SHAPE, dtype=np.uint16)
        frame[0, 0, 0] = offset
        frame[-1, -1, -1] = offset + RANGE
        tif.imwrite(path / f"frame_{t:03d}.tif", frame)
        shift = (0.0, 0.0) if shifts is None else shifts[t]
        np.save(path / f"frame_{t:03d}_motion_correction.npy", np.array(shift))
    return path


# Frame 1 of the first directory is shifted entirely out of any window, so it
# is all fill value
SHIFTS = [(0.0, 0.0), (100.0, 100.0)] + [(0.0, 0.0)] * (N_FRAMES - 2)
OFFSETS = [1000, 1100, 1050]


# 1-3D sessions: 2D images stored with permuted axes and a sample axis, in files of different sizes
IMAGE_AXES = "XSY"
IMAGE_SHAPES = [(20, 3, 24), (12, 2, 10), (30, 1, 18)]  # (X, S, Y); the second is smaller than a 16x16 crop
IMAGE_OFFSETS = [500, 700]


def make_image_dir(path, offset, seed, shapes=IMAGE_SHAPES):
    """Writes a session of integer tifs stored as `IMAGE_AXES`.

    The session's min is `offset` and its max is `offset + RANGE`."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    for i, shape in enumerate(shapes):
        image = rng.integers(offset + 3, offset + 60, size=shape, dtype=np.uint16)
        if i == 0:
            image[0, 0, 0] = offset
            image[-1, -1, -1] = offset + RANGE
        tif.imwrite(path / f"image_{i:03d}.tif", image, photometric="minisblack")
    return path


@pytest.fixture
def image_dirs(tmp_path) -> list[Path]:
    return [make_image_dir(tmp_path / f"session_{i}", offset, seed=10 + i) for i, offset in enumerate(IMAGE_OFFSETS)]


@pytest.fixture
def tseries_dirs(tmp_path) -> list[Path]:
    """Three directories with different intensity ranges, so per-directory and
    global normalisation give different results."""
    return [
        make_tseries_dir(tmp_path / f"movie_{i}", offset, seed=i, shifts=SHIFTS if i == 0 else None)
        for i, offset in enumerate(OFFSETS)
    ]
