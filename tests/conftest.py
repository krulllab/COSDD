"""Shared helpers: tiny model configs and synthetic data directories."""

from pathlib import Path

import numpy as np
import pytest
import tifffile as tif
import torch

from cosdd import utils
from cosdd.models.get_models import get_models
from cosdd.models.hub import Hub


def tiny_config(crop, discretised=True, direct=True):
    """Smallest training config that exercises every model component."""
    cfg = {
        "model-name": "tiny",
        "data": {"number-dimensions": len(crop)},
        "train-parameters": {
            "crop-size": list(crop),
            "batch-size": 1,
            "number-grad-batches": 1,
            "use-direct-denoiser": direct,
        },
        "hyper-parameters": {
            "s-code-channels": 8,
            "number-layers": 2,
            "number-components": 2,
            "discretised": discretised,
            "noise-direction": "x",
            "scale-initialisation": True,
        },
        "memory": {"checkpointed": False, "precision": "32", "gpu": [0], "num-workers": 0},
    }
    return utils.get_defaults(cfg)


# Crop sizes for each dimensionality. Every axis downsamples to at least 2,
# so reflect padding is valid everywhere.
CROPS = {1: (32,), 2: (16, 16), 3: (4, 8, 8)}

# Raw intensities of the synthetic integer data used with `make_hub`
DATA_MIN, DATA_MAX = 0, 49


def make_hub(n_dimensions, discretised=True, direct=True, **kwargs):
    """A tiny Hub, normalising with statistics of integers in [DATA_MIN, DATA_MAX]."""
    cfg = tiny_config(CROPS[n_dimensions], discretised=discretised, direct=direct)
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=1)
    bounds = dict(data_min=torch.tensor(float(DATA_MIN)), data_max=torch.tensor(float(DATA_MAX))) if discretised else {}
    return Hub(
        vae=lvae,
        ar_decoder=ar_decoder,
        s_decoder=s_decoder,
        direct_denoiser=direct_denoiser,
        data_mean=torch.tensor(20.0),
        data_std=torch.tensor(10.0),
        checkpointed=False,
        **bounds,
        **kwargs,
    )


def raw_batch(shape, seed=0):
    """A batch of raw integer intensities in [DATA_MIN, DATA_MAX], as the training datasets yield it."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(DATA_MIN, DATA_MAX + 1, shape, generator=g).float()


RANGE = 80  # max - min of every session

# 2D images stored with permuted axes and a sample axis, in files of different sizes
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
    """Two sessions with different intensity ranges."""
    return [make_image_dir(tmp_path / f"session_{i}", offset, seed=10 + i) for i, offset in enumerate(IMAGE_OFFSETS)]
