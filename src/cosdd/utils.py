from pathlib import Path
from typing import Literal, Iterable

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


def percentile(
    tensors: Iterable[torch.Tensor],
    q: float,
):
    tensors = [torch.flatten(x) for x in tensors]
    tensors = torch.cat(tensors)
    p = np.percentile(tensors, q)
    return p


def mean_std(tensors):
    count = 0
    mean = torch.tensor(0.0)
    M2 = torch.tensor(0.0)

    for tensor in tensors:
        tensor = torch.flatten(tensor).to(torch.float)
        batch_count = tensor.numel()
        batch_mean = torch.mean(tensor)
        batch_M2 = torch.var(tensor, unbiased=False) * batch_count

        delta = batch_mean - mean
        new_count = count + batch_count
        mean += delta * batch_count / new_count
        M2 += batch_M2 + delta ** 2 * count * batch_count / new_count
        count = new_count

    std = torch.sqrt(M2 / (count - 1))
    return mean, std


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
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        return image.to(torch.float32)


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
            "data": {
                # Directories of tifs, one per acquisition session, or glob patterns of them
                "train-dir": None,
                # Held-out directories. If null, each training directory is split by training-split
                "val-dir": None,
                "axes": None,
                "number-dimensions": 2,
                "clip-outliers": False,
            },
            "train-parameters": {
                "batch-size": 4,
                "number-grad-batches": 4,
                "crop-size": [256, 256],
                "training-split": 0.9,
                # Crops of each image per epoch. null: image size // crop size
                "rounds-per-epoch": None,
                "max-epochs": 1000,
                "max-time": "00:06:00:00",
                "patience": 50,
                "monte-carlo-kl": False,  # unused. For backwards compatibility
                "use-direct-denoiser": True,
                "direct-denoiser-loss": "MSE",
                # Minimum KL per pixel for the first 1000 optimiser steps, against posterior collapse. 0: off
                "free-bits": 0.0,
                # Optimiser steps over which learning rates ramp up to their full value. 0: off
                "lr-warmup-steps": 0,
                "learning-rate": 0.002,
            },
            "hyper-parameters": {
                "s-code-channels": 64,
                "number-layers": 8,
                "scale-initialisation": False,
                "number-components": 3,
                "discretised": False,
                "noise-direction": "x",
            },
            "memory": {
                "precision": "bf16-mixed",
                "checkpointed": True,
                "gpu": [0],
                # Load all training data into memory instead of reading each crop from disk
                "in-memory": False,
                # DataLoader workers. null: one fewer than the CPUs, at most 8
                "num-workers": None,
            },
        }
        old_data_options = [o for o in ("paths", "patterns", "patch-size") if o in config_dict.get("data", {})]
        if old_data_options:
            raise ValueError(
                f"`data: {', '.join(old_data_options)}` are no longer training options. Organise training "
                "tifs as one directory per acquisition session and list them with `data: train-dir`, "
                'e.g. train-dir: "data/train/*". Images larger than `crop-size` need no patching.'
            )
    else:
        defaults = {
            "model-name": None,
            "n-samples": 100,
            "use-direct-denoiser": True,
            "data": {
                # Directories of tifs to denoise, or glob patterns of them, as for `train-dir`
                "predict-dir": None,
                "save-path": None,
                "axes": None,
                "number-dimensions": 2,
                "patch-size": None,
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
        if config_dict["train-parameters"]["crop-size"] is not None:
            if config_dict["data"]["number-dimensions"] != len(config_dict["train-parameters"]["crop-size"]):
                raise ValueError(
                        f'Random crop size: {config_dict["train-parameters"]["crop-size"]} has different dimensions to data: {config_dict["data"]["number-dimensions"]}'
                    )
    return config_dict


def axes_to_SCZYX(images, axes, n_dimensions):
    spatial_axes = [d for d in "TZYX" if d in axes]
    spatial_axes = spatial_axes[-n_dimensions:]
    sample_axes = [d for d in "STZYXC" if d in axes and d not in spatial_axes]
    target_axes = sample_axes + spatial_axes
    target_transpose = [axes.index(d) for d in target_axes]
    missing_axes = [i for i in range(len(axes)) if i not in target_transpose]
    target_transpose = missing_axes + target_transpose

    # Convert list of arrays to a single array if possible (saves RAM)
    try:
        images = np.asarray(images)  # Only if shapes match
    except ValueError:
        pass  # fallback if images are of different shapes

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
        import imageio.v3 as iio

        imread_fn = iio.imread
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
    paths = sorted(Path(p) for p in paths)
    files, file_names = [], []
    for path in paths:
        path.exists() or _raise(FileNotFoundError(f'"{path}" does not exist'))
        if path.is_file():
            raise NotADirectoryError(
                f"{path} is a file. Use `patterns` to set file names."
            )
        for pattern in patterns:
            for file in sorted(path.glob(pattern)):
                files.append(file)
                file_names.append(file.relative_to(path))
    len(files) != 0 or _raise(FileNotFoundError("Could not find any images"))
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
        list: The images, each a tensor [C, Z | Y | X].
        list: The sizes of the images before conversion to pytorch [S, C, Z | Y | X].
    """
    isinstance(n_dimensions, int) or _raise(
        TypeError(f"n_dimensions must be int but is {type(n_dimensions)}")
    )
    1 <= n_dimensions <= 3 or _raise(
        ValueError(f"n_dimensions must be 1, 2 or 3 but is {n_dimensions}")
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
        paths (str | list): Directories containing image files.
        patterns (str | list): Glob-style pattern to match images.
        axes (str): Semantics of axes of images as they are stored (assumed to be the same for all images).
        n_dimensions (int): Desired spatial dimensions of images once loaded (1, 2 or 3). Eg can be used to treat T(ime) as a spatial or sample dimension.
        return_file_names (bool): Whether to also return the files' paths relative to their directory.
    Returns:
        list: The images, each a tensor [C, Z | Y | X].
        list: The sizes of the images before conversion to pytorch [S, C, Z | Y | X].
    """
    files, file_names = find_data_files(paths, patterns)
    images, original_sizes = load_files(files, axes, n_dimensions)
    if not return_file_names:
        return images, original_sizes
    else:
        return images, original_sizes, file_names
