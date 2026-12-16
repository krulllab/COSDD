import functools
from pathlib import Path
from typing import Literal

import torch.nn.functional as F
from tqdm import tqdm
import torch
import numpy as np
from sklearn.linear_model import LinearRegression


def patchify(x_list, patch_size):
    """Patchify an n-dimensional array into non-overlapping patches.

    If patch_size is not a divisor of the array shape, the edge patches will overlap
    with the adjacent patches.
    Args:
        x (torch.Tensor): Array to patchify. Shape [C, Z | Y | X]
        patch_size (tuple): Size of the patches. Shape [z | y | x]
    Returns:
        patches (torch.Tensor): Patchified array. Shape [n_patches, C, z | y | x]
    """
    patched = []
    for x in x_list:
        dimensions = x.ndim - 1
        assert (
            len(patch_size) == dimensions
        ), "Patch size must have the same number of dimensions as the array"

        remainders = [s % p for s, p in zip(x.shape[1:], patch_size)]
        remainder_dims = [i for i, r in enumerate(remainders) if r > 0]
        for d in remainder_dims:
            pad = torch.narrow(x, d + 1, x.size(d + 1) - patch_size[d], patch_size[d])
            x = torch.narrow(x, d + 1, 0, x.size(d + 1) - remainders[d])
            x = torch.cat([x, pad], dim=d + 1)

        for i in range(dimensions):
            x = x.unfold(i + 1, patch_size[i], patch_size[i])
        x = torch.movedim(x, 0, dimensions)
        x = x.flatten(0, dimensions - 1)
        patched.extend(x)

    return patched


def unpatchify(x_list, original_shapes, patch_size):
    unpatched = []
    for shape in original_shapes:
        # Original shape details
        C, *original_dims = shape
        dimensions = len(original_dims)

        # Calculate the number of patches along each spatial dimension
        num_patches_per_dim = [
            orig_dim // p + ((orig_dim % p) > 0) * 1
            for orig_dim, p in zip(original_dims, patch_size)
        ]
        num_patches = np.prod(num_patches_per_dim)
        patches = x_list[:num_patches]
        if isinstance(patches, list):
            patches = torch.stack(patches, 0)
        x_list = x_list[num_patches:]
        # Reshape patches to the grid of patches
        patches = torch.unflatten(patches, 0, num_patches_per_dim)
        patches = torch.movedim(patches, dimensions, 0)
        for _ in reversed(range(dimensions)):
            patches = patches.movedim(-1, -dimensions)
            patches = patches.flatten(-dimensions - 1, -dimensions)

        remainders = [s % p for s, p in zip(original_dims, patch_size)]
        remainder_dims = [i for i, r in enumerate(remainders) if r > 0]
        for d in remainder_dims:
            pad = torch.narrow(
                patches, d + 1, patches.size(d + 1) - remainders[d], remainders[d]
            )
            patches = torch.narrow(patches, d + 1, 0, patches.size(d + 1) - patch_size[d])
            patches = torch.cat((patches, pad), dim=d + 1)
        unpatched.append(patches)
    return unpatched


def triangular_weight_patch(patch_size):
    """Builds an n-dimensional blending weight for a single patch.

    Weight rises linearly from 0 at the patch's edges (half a pixel beyond
    its first/last pixel) to 1 at its centre, along each dimension
    independently, and the per-dimension ramps are combined by multiplying
    them together. Used to down-weight a patch's contribution to a tiled
    prediction near its edges, where it is most likely to show seam
    artefacts, in favour of a shifted patch that covers the same pixels
    nearer its own centre.

    Args:
        patch_size (tuple): Size of the patch. Shape [z | y | x]
    Returns:
        weight (torch.Tensor): Weight patch. Shape [z | y | x]
    """
    ramps = []
    for p in patch_size:
        centre = p / 2
        pixel_centres = torch.arange(p, dtype=torch.float32) + 0.5
        ramp = 1 - torch.abs(pixel_centres - centre) / centre
        ramps.append(ramp)
    weight = functools.reduce(lambda a, b: a[..., None] * b, ramps)
    return weight


def pad_leading_edge(tensors, crop_leading_edge, number_dimensions):
    """Undoes `crop-leading-edge` cropping by zero-padding the leading edge back on.

    Args:
        tensors (list of torch.Tensor): Tensors to pad. Shape [C, Z | Y | X].
        crop_leading_edge (list): Amount previously cropped from the leading edge of each spatial dimension.
        number_dimensions (int): Number of spatial dimensions.
    Returns:
        list of torch.Tensor: Padded tensors.
    """
    padded = []
    for tensor in tensors:
        for j, c in enumerate(crop_leading_edge):
            if c > 0:
                pad = [(0, 0) for _ in range(number_dimensions)]
                pad[-(j + 1)] = (c, 0)
                pad = [v for pair in pad for v in pair]
                tensor = F.pad(tensor, pad)
        padded.append(tensor)
    return padded


def autocorrelation(arr, max_lag=25):
    """Compute the autocorrelation over the last 2 dimensions of an arrays.
    Args:
        arr (torch.Tensor): Array with shape (..., H, W)
        max_lag (int): The maximum lag to compute the autocorrelation over
    Returns:
        result (torch.Tensor): 2D array of autocorrelation values
    """
    covar = torch.zeros(max_lag, max_lag)

    arr = arr - arr.mean()
    for i in range(max_lag):
        for j in range(max_lag):
            c = (
                arr[..., : arr.shape[-2] - i, : arr.shape[-1] - j] * arr[..., i:, j:]
            ).mean()
            covar[i, j] = c

    var = (arr**2).mean()
    ac = covar / var
    return ac


class PredictDataset(torch.utils.data.Dataset):
    """Raw images as float32. The model normalises them with its training data's statistics."""

    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx].to(torch.float32)


def minimise_mse(x, y):
    x_ = x.flatten().reshape(-1, 1)
    y_ = y.flatten().reshape(-1, 1)

    reg = LinearRegression().fit(x_, y_)
    a = reg.coef_
    b = reg.intercept_
    return a * x + b


def normalise(x):
    low = np.percentile(x, 0.1)
    high = np.percentile(x, 99.9)
    x = (x - low) / (high - low)
    return x


def get_defaults(config_dict, predict=False):
    """Loads default configuration options."""
    if not predict:
        defaults = {
            "model-name": None,
            "continue-checkpoint": None,
            # Model name (under checkpoints/) of a trained model whose VAE, AR decoder and movie
            # codes are loaded and kept fixed, so that only the signal decoder and direct denoiser
            # train. The hyper-parameters they depend on must match its training config.
            "fixed-vae-model": None,
            "data": {
                # Directory or list of directories, one per session (1-3D, a tif per image) or movie
                # (4D, a tif per frame). Entries can be glob patterns, e.g. "parent/*"
                "train-dir": None,
                # Held-out sessions/movies. If unset (1-3D only), images in each session are split by `training-split`
                "val-dir": None,
                # cosdd-train-supervised only: ground truth directories mirroring `train-dir` and
                # `val-dir`, with the same directory names, file names and image shapes
                "train-gt-dir": None,
                "val-gt-dir": None,
                # Axes of each tif as stored. For 4D, of each frame (default ZYX)
                "axes": None,
                "number-dimensions": 2,
            },
            "train-parameters": {
                "batch-size": 4,
                "number-grad-batches": 4,
                # Crops per training movie (4D) or image (1-3D) per epoch; validation runs once per epoch
                "rounds-per-epoch": 1,
                "crop-size": [256, 256],
                "training-split": 0.9,
                "max-epochs": 1000,
                "max-time": "00:06:00:00",
                "patience": 50,
                "monte-carlo-kl": False,  # unused. For backwards compatibility
                "use-direct-denoiser": True,
                "direct-denoiser-loss": "MSE",
                "free-bits": 0.0,
                # Steps per validation movie spent fitting its noise parameters before each validation epoch
                "noise-fit-steps": 10,
                "noise-params-lr": 0.02,
                # Weight of the L2 penalty (Gaussian prior) on movie codes, per pixel
                "movie-embedding-l2": 1e-3,
                # Optimiser steps over which learning rates ramp up linearly (0: none)
                "lr-warmup-steps": 0,
                "learning-rate": 0.0003,
            },
            "hyper-parameters": {
                "s-code-channels": 64,
                "number-layers": 8,
                "scale-initialisation": False,
                "number-components": 3,
                "discretised": False,
                # Whether the signal decoder predicts a discretised logistic's location (clipped
                # data) or the unclipped signal with MSE. null: the same as `discretised`.
                # Can only be True with `discretised: True`.
                "signal-decoder-discretised": None,
                # Where a discretised signal decoder's scale comes from: "table", each movie's
                # learned linear function of the signal, or "predicted", by the signal decoder
                # as extra output channels.
                "signal-decoder-scale": "table",
                # AR decoder mixture components, "gaussian" or "logistic".
                # null: logistic if `discretised`, else Gaussian.
                "noise-distribution": None,
                # Whether a continuous AR decoder is fitted to data dequantised
                # with uniform noise of one intensity level. Needs integer data.
                "dequantise": False,
                "noise-direction": "x",
                "movie-embedding-dim": 4,
            },
            "memory": {
                "precision": "bf16-mixed",
                "checkpointed": True,
                "gpu": [0],
                "num-workers": None,
                # Load all training and validation data into memory on setup, for data that fits in RAM
                "in-memory": False,
            },
        }
    else:
        defaults = {
            "model-name": None,
            "n-samples": 100,
            "use-direct-denoiser": True,
            "data": {
                "paths": None,
                # Directory of t-series directories, as used by cosdd-predict-4d
                "predict-dir": None,
                # Frames denoised at a time by cosdd-predict-4d (default 4x the patch's T)
                "t-chunk-size": None,
                # Directories (or globs, as for `train-dir`) to recompute the normalisation
                # statistics from, in place of the checkpoint's, e.g. for models trained before
                # they were stored. Loaded with the training config's `axes` and `number-dimensions`.
                "normalisation-dirs": None,
                "save-path": None,
                "patterns": None,
                "axes": None,
                "number-dimensions": 2,
                "patch-size": None,
                # Set automatically for each shift of a tiled prediction (when `patch-size` is set)
                "crop-leading-edge": None,
                "clip-outliers": False,
            },
            "predict-parameters": {
                "batch-size": 1,
            },
            "memory": {
                "precision": "bf16-mixed",
                "gpu": [0],
            },
        }
    for config in config_dict.keys():
        if config not in defaults.keys():
            raise ValueError(f"`{config}` is not a valid configuration option")
        elif isinstance(defaults[config], dict):
            for subconfig in config_dict[config].keys():
                if subconfig not in defaults[config].keys():
                    raise ValueError(
                        f"`{config}: {subconfig}` is not a valid configuration option"
                    )
    for config in defaults:
        if config not in config_dict.keys():
            config_dict[config] = defaults[config]
        elif isinstance(defaults[config], dict):
            for subconfig in defaults[config]:
                if subconfig not in config_dict[config].keys():
                    config_dict[config][subconfig] = defaults[config][subconfig]
    if not predict:
        if config_dict["train-parameters"]["crop-size"] is None:
            raise ValueError("`train-parameters: crop-size` must be set")
        if config_dict["data"]["number-dimensions"] != len(config_dict["train-parameters"]["crop-size"]):
            raise ValueError(
                    f'Random crop size: {config_dict["train-parameters"]["crop-size"]} has different dimensions to data: {config_dict["data"]["number-dimensions"]}'
                )
        # Checked here so that an invalid combination fails before data preparation
        from cosdd.networks.get_models import (
            noise_distribution,
            signal_decoder_discretised,
            signal_decoder_predicts_scale,
        )

        signal_decoder_discretised(config_dict)
        signal_decoder_predicts_scale(config_dict)
        noise_distribution(config_dict)
    return config_dict


# def axes_to_SCZYX(images, axes, n_dimensions):
#     spatial_axes = [d for d in "TZYX" if d in axes]
#     spatial_axes = spatial_axes[-n_dimensions:]
#     sample_axes = [d for d in "STZYXC" if d in axes and d not in spatial_axes]
#     target_axes = sample_axes + spatial_axes
#     target_transpose = [axes.index(d) for d in target_axes]
#     missing_axes = [i for i in range(len(axes)) if i not in target_transpose]
#     target_transpose = missing_axes + target_transpose
#     images = [i.transpose(target_transpose) for i in images]
#     if "C" not in axes:
#         images = [np.expand_dims(i, -n_dimensions - 1) for i in images]
#     images = [
#         i.reshape(-1, i.shape[-n_dimensions - 1], *i.shape[-n_dimensions:])
#         for i in images
#     ]
#     return images
def axes_to_SCZYX(images, axes, n_dimensions):
    spatial_axes = [d for d in "TZYX" if d in axes]
    spatial_axes = spatial_axes[-n_dimensions:]
    sample_axes = [d for d in "STZYXC" if d in axes and d not in spatial_axes]
    target_axes = sample_axes + spatial_axes
    target_transpose = [axes.index(d) for d in target_axes]
    missing_axes = [i for i in range(len(axes)) if i not in target_transpose]
    target_transpose = missing_axes + target_transpose

    same_shape = all(im.shape == images[0].shape for im in images)
    if same_shape:
        first = images[0]
        stacked = np.empty((len(images), *first.shape), dtype=first.dtype)
        for i in range(len(images)):
            stacked[i] = images[i]
            images[i] = None
        images = stacked

    if isinstance(images, np.ndarray):
        # Transpose once
        images = images.transpose([0] + [i + 1 for i in target_transpose])  # adjust for batch dim

        # Expand channels if not present
        if "C" not in axes:
            images = np.expand_dims(images, -n_dimensions - 1)

        # Reshape in one go
        new_shape = (
            -1,
            images.shape[-n_dimensions - 1],  # C
            *images.shape[-n_dimensions:],   # ZYX
        )
        result = images.reshape(new_shape)
        result = [torch.from_numpy(i) for i in result]
    else:
        # Fallback for irregular shapes
        result = []
        for i in images:
            transposed = i.transpose(target_transpose)
            if "C" not in axes:
                transposed = np.expand_dims(transposed, -n_dimensions - 1)
            reshaped = transposed.reshape(
                -1, transposed.shape[-n_dimensions - 1], *transposed.shape[-n_dimensions:]
            )
            result.extend(reshaped)
        result = [torch.from_numpy(i) for i in result]
    return result


def SCZYX_to_axes(images, original_axes, original_sizes, n_dimensions):
    spatial_axes = [d for d in "TZYX" if d in original_axes]
    spatial_axes = spatial_axes[-n_dimensions:]
    sample_axes = [d for d in "STZYX" if d in original_axes and d not in spatial_axes]
    target_axes = sample_axes + spatial_axes
    missing_axes = [i for i in original_axes if i not in target_axes and i != "C"]
    sample_axes = missing_axes + sample_axes
    target_axes = sample_axes + spatial_axes
    sample_sizes = [
        [a[original_axes.index(s)] for s in sample_axes] for a in original_sizes
    ]
    sample_counts = [np.prod(s) for s in sample_sizes]
    images_list = []
    for i in range(len(original_sizes)):
        images_list.append(images[: int(sample_counts[i])])
        images_list[-1] = np.stack(images_list[-1], 0)
        images = images[int(sample_counts[i]) :]
    images_list = [
        image.reshape(*sample_sizes[i], image.shape[1], *image.shape[-n_dimensions:])
        for i, image in enumerate(images_list)
    ]
    if "C" not in original_axes:
        images_list = [image.squeeze(-n_dimensions - 1) for image in images_list]
    else:
        target_axes = target_axes[:-n_dimensions] + ["C"] + target_axes[-n_dimensions:]
    original_transpose = [target_axes.index(d) for d in original_axes]
    images_reshaped = [image.transpose(original_transpose) for image in images_list]
    return images_reshaped


def get_imread_fn(file_type):
    """Selects the function that will be used to load the data

    Edit this function to load file types that are not supported.
    The function should return a numpy array.
    """
    if file_type == ".czi":
        import czifile

        imread_fn = czifile.imread
    elif file_type == ".npy":
        imread_fn = np.load
    elif file_type == ".txt":
        imread_fn = np.loadtxt
    elif file_type == ".ARW":
        import rawpy

        def read_raw(f):
            with rawpy.imread(str(f)) as raw:
                rgb = raw.raw_image_visible.copy()
            return rgb

        imread_fn = read_raw
    elif file_type == ".tif" or file_type == ".tiff":
        from tifffile import imread

        imread_fn = imread
    else:
        from skimage import io

        imread_fn = io.imread
    return imread_fn


"""
BSD 3-Clause License

Copyright (c) 2018-2024, Uwe Schmidt, Martin Weigert
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from collections import deque


def consume(iterator):
    deque(iterator, maxlen=0)


def _raise(e):
    if isinstance(e, BaseException):
        raise e
    else:
        raise ValueError(e)


def axes_check_and_normalize(axes, n_dimensions):
    """
    S(ample), T(ime), C(hannel), Z, Y, X

    S(ample) can be repeated for extra dimensions that should be concatenated.
    E.g., for data is stored as shape (3, 2, 1, 128, 1024, 1024, 4),
    axes="SCSZYXS" returns images.shape=[3*1*4, 2, 128, 1024, 1024].
    """
    allowed = "STCZYX"
    axes is not None or _raise(ValueError("axis cannot be None."))
    axes = str(axes).upper()
    consume(
        a in allowed
        or _raise(
            ValueError("invalid axis '%s', must be one of %s." % (a, list(allowed)))
        )
        for a in axes
    )
    consume(
        axes.count(a) == 1
        or _raise(ValueError("axis '%s' cannot occur more than once." % a))
        for a in axes
        if a != "S"
    )
    matches_n_dimensions = sum([a in "TZYX" for a in axes]) >= n_dimensions
    if not matches_n_dimensions:
        raise ValueError(
            f"Images have fewer than {n_dimensions} spatial or temporal dimensions"
        )
    return axes


def find_data_files(paths: str | list, patterns: str | list = "*.tif"):
    """Image files matching `patterns` in the directories `paths`.

    Returns:
        list: Paths to the files.
        list: The files' paths relative to the directory they were found in.
    """
    if not isinstance(paths, list):
        paths = [paths]
    if not isinstance(patterns, list):
        patterns = [patterns]
    files = []
    paths.sort()
    for path in paths:
        path = Path(path)
        path.exists() or _raise(FileNotFoundError(f'"{path}" does not exist'))
        if path.is_file():
            raise NotADirectoryError(
                f"{path} is a file. Use `patterns` to set file names."
            )
        for pattern in patterns:
            full_paths = list(path.glob(pattern))
            full_paths.sort()
            files.extend(full_paths)
    len(files) != 0 or _raise(FileNotFoundError("Could not find any images"))
    file_names = []
    for file in files:
        for path in paths:
            if file.is_relative_to(path):
                file_names.append(file.relative_to(path))
    return files, file_names


def load_files(
    files: list,
    axes: str = "SYX",
    n_dimensions: Literal[1, 2, 3] = 2,
):
    """Loads image files and converts them to pytorch [S, C, Z | Y | X].

    Args:
        files (list): Paths to the image files, all of the same file type.
        axes (str): Semantics of axes of images as they are stored (assumed to be the same for all images).
        n_dimensions (int): Desired spatial dimensions of images once loaded (1, 2 or 3). Eg can be used to treat T(ime) as a spatial or sample dimension.
    Returns:
        torch.tensor: The image data.
        list: The sizes of the images before conversion to pytorch [S, C, Z | Y | X].
    """
    isinstance(n_dimensions, int) or _raise(
        TypeError(f"n_dimensions must be int but is {type(n_dimensions)}")
    )
    1 <= n_dimensions <= 4 or _raise(
        ValueError(f"n_dimensions must be 1, 2, 3 or 4 but is {n_dimensions}")
    )
    axes = axes_check_and_normalize(axes, n_dimensions)
    imread_fn = get_imread_fn(Path(files[0]).suffix)
    images = [imread_fn(f) for f in tqdm(files, disable=len(files) == 1)]
    original_sizes = [np.array(i.shape) for i in images]
    images[0].ndim == len(axes) or _raise(
        ValueError(f"Axes {axes} do not match shape of images: {images[0].shape}")
    )
    images = axes_to_SCZYX(images, axes, n_dimensions)
    return images, original_sizes


def load_data(
    paths: str | list,
    patterns: str | list = "*.tif",
    axes: str = "SYX",
    n_dimensions: Literal[1, 2, 3] = 2,
    return_file_names: bool = False,
):
    """Loads data from folders.

    Args:
        paths (str | list): Directories containing subdirectories with image files.
        patterns (str | list): Glob-style pattern to match images.
        axes (str): Semantics of axes of images as they are stored (assumed to be the same for all images).
        n_dimensions (int): Desired spatial dimensions of images once loaded (1, 2 or 3). Eg can be used to treat T(ime) as a spatial or sample dimension.
    Returns:
        torch.tensor: The image data.
        list: The sizes of the images before conversion to pytorch [S, C, Z | Y | X].
    """
    files, file_names = find_data_files(paths, patterns)
    images, original_sizes = load_files(files, axes, n_dimensions)
    if not return_file_names:
        return images, original_sizes
    else:
        return images, original_sizes, file_names
