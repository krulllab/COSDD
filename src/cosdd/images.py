"""Reading cropped windows from tif files, and loading 1 to 3D images from a directory of tifs."""

from pathlib import Path
import random
from typing import Sequence

import numpy as np
import tifffile as tif

from cosdd.utils import axes_check_and_normalize


def list_tifs(directory: Path) -> list[Path]:
    files = sorted(list(directory.glob("*.tif")) + list(directory.glob("*.tiff")))
    assert len(files) > 0, f"No tif files found in {directory}"
    return files


def tif_shape(file: Path) -> tuple[int, ...]:
    """Shape of the image stored in `file`, read from its header without reading any pixels."""
    with tif.TiffFile(file) as f:
        return tuple(f.series[0].shape)


def window(start: int, length: int, size: int) -> tuple[slice, slice]:
    """Source and destination slices for reading `length` voxels from `start` along an axis of `size`.
    Parts of the window that fall outside [0, size) are left to the caller's padding."""
    src_start, src_stop = max(start, 0), min(start + length, size)
    if src_stop <= src_start:
        return slice(0, 0), slice(0, 0)
    return slice(src_start, src_stop), slice(src_start - start, src_stop - start)


def random_start(size: int, target: int) -> int:
    """Start of a random window of `target` voxels along an axis of `size`.
    Centres the window, with padding either side, if the axis is smaller than the window."""
    if size <= target:
        return -((target - size) // 2)
    return random.randint(0, size - target)


def read_tif_window(file: Path, index: tuple) -> np.ndarray:
    """Read `file[index]`, memory mapping the file when possible so only the window is read from disk."""
    try:
        return np.array(tif.memmap(file, mode="r")[index])
    except ValueError:  # Compressed or non-contiguous file, cannot be memory mapped
        return tif.imread(file)[index]


def parse_axes(axes: str, n_dimensions: int) -> tuple[list[str], list[str], str | None]:
    """Splits the axes a file is stored with into sample, spatial and channel axes.

    Spatial axes are the last `n_dimensions` of T, Z, Y and X present, in that order.
    Every other axis apart from C is a sample axis, e.g. S, or T when it isn't spatial.
    """
    axes = axes_check_and_normalize(axes, n_dimensions)
    spatial = [a for a in "TZYX" if a in axes][-n_dimensions:]
    sample = [a for a in axes if a not in spatial and a != "C"]
    channel = "C" if "C" in axes else None
    return sample, spatial, channel


class ImageDirectory:
    """Loads random crops of 1 to 3D images from a directory of tifs acquired in the same session.

    Each file can hold several images along its sample axes (see `parse_axes`). Files are
    only opened to read their shapes on initialisation; each crop is then read straight
    from its file, and only that crop has its axes rearranged to [C, *spatial].
    `preload` instead holds every file in memory, as stored, and crops are sliced from that.

    Args:
        directory (Path): Directory of tifs.
        axes (str): Axes of every file as stored, e.g. "SYX" or "XYZC".
        n_dimensions (int): Number of spatial dimensions, 1, 2 or 3.
        fill_value (float): Value for voxels padded around an image smaller than the crop.
    """

    def __init__(self, directory: Path, axes: str, n_dimensions: int, fill_value: float = 0.0):
        self.directory = directory
        self.fill_value = fill_value
        self.axes = axes_check_and_normalize(axes, n_dimensions)
        self.sample_axes, self.spatial_axes, self.channel_axis = parse_axes(axes, n_dimensions)
        self.image_files = list_tifs(directory)
        self.shapes = [tif_shape(f) for f in self.image_files]
        for file, shape in zip(self.image_files, self.shapes):
            assert len(shape) == len(self.axes), f"Axes {self.axes} do not match shape {shape} of {file}"
        if self.channel_axis is not None:
            channels = {shape[self.axes.index("C")] for shape in self.shapes}
            assert len(channels) == 1, f"Files in {directory} have different numbers of channels: {channels}"
            self.n_channels = channels.pop()
        else:
            self.n_channels = 1
        self.n_voxels = sum(int(np.prod(shape)) for shape in self.shapes)
        # Images in each file, and the index of each file's first image
        self.n_samples = [
            int(np.prod([shape[self.axes.index(a)] for a in self.sample_axes])) for shape in self.shapes
        ]
        self.first_sample = np.cumsum([0] + self.n_samples)
        # Axes of a window read from a file, once integer indexing has removed the sample axes
        read_axes = [a for a in self.axes if a not in self.sample_axes]
        self.transpose = [read_axes.index(a) for a in ([self.channel_axis] if self.channel_axis else []) + self.spatial_axes]
        # Each file's array, as stored, once `preload` has been called
        self.arrays = None

    def preload(self):
        """Loads every file into memory, in its stored axes and dtype, so crops needn't read from disk."""
        self.arrays = [tif.imread(file) for file in self.image_files]

    def _read(self, file_idx: int, index: tuple) -> np.ndarray:
        if self.arrays is not None:
            return self.arrays[file_idx][index]
        return read_tif_window(self.image_files[file_idx], index)

    def __len__(self):
        return int(self.first_sample[-1])

    def _file_idx(self, sample_idx: int) -> int:
        return int(np.searchsorted(self.first_sample, sample_idx, side="right")) - 1

    def _spatial_sizes(self, sample_idx: int) -> list[int]:
        sizes = dict(zip(self.axes, self.shapes[self._file_idx(sample_idx)]))
        return [sizes[a] for a in self.spatial_axes]

    def random_starts(self, sample_idx: int, crop_size: Sequence[int]) -> list[int]:
        """Start of a random crop of image `sample_idx` along each spatial axis, for `load`."""
        return [random_start(size, target) for size, target in zip(self._spatial_sizes(sample_idx), crop_size)]

    def load(
        self, sample_idx: int, crop_size: Sequence[int] | None = None, starts: Sequence[int] | None = None
    ) -> np.ndarray:
        """Returns a float32 [C, *spatial] array of image `sample_idx`, cropped to
        `crop_size` (spatial axes, in TZYX order) or whole if None.

        The crop starts at `starts` (from `random_starts`), so that images of the same
        shape can be cropped alike, or at random if None."""
        file_idx = self._file_idx(sample_idx)
        shape = self.shapes[file_idx]
        sizes = {a: s for a, s in zip(self.axes, shape)}
        spatial_sizes = [sizes[a] for a in self.spatial_axes]
        crop_size = tuple(crop_size) if crop_size is not None else tuple(spatial_sizes)
        assert len(crop_size) == len(spatial_sizes), f"Crop size {crop_size} does not match axes {self.spatial_axes}"
        if starts is None:
            starts = self.random_starts(sample_idx, crop_size)

        sample_position = np.unravel_index(
            sample_idx - self.first_sample[file_idx], [sizes[a] for a in self.sample_axes]
        )
        sample_position = dict(zip(self.sample_axes, sample_position))
        src, dst = {}, [slice(None)]  # destination starts with the channel axis
        for a, size, target, start in zip(self.spatial_axes, spatial_sizes, crop_size, starts):
            src[a], d = window(start, target, size)
            dst.append(d)
        index = tuple(
            int(sample_position[a]) if a in sample_position else src.get(a, slice(None))
            for a in self.axes
        )
        image = self._read(file_idx, index).transpose(self.transpose)
        if self.channel_axis is None:
            image = image[None]

        out = np.full((self.n_channels, *crop_size), self.fill_value, dtype=np.float32)
        out[tuple(dst)] = image
        return out
