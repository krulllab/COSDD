"""Training data: directories of tifs loaded as random crops of raw intensities.

Each directory holds tifs acquired in the same session, each file one image (or several, along
its sample axes). Crops are read straight from the files when requested (or from memory, with
`in_memory`), so the data needn't fit in RAM. Each directory's raw statistics are cached in it
(mean_std.pt, raw_min_max.pt) and pooled into global ones, which the model normalises with.
"""

import glob
import math
import os
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tifffile as tif
import torch
from pytorch_lightning import LightningDataModule
from tqdm import tqdm

from cosdd.images import ImageDirectory


def resolve_data_directories(spec: str | Sequence[str]) -> list[Path]:
    """The data directories given by `train-dir` or `val-dir`.

    `spec` is a path or list of paths. Each is either a directory of tifs, or a glob pattern,
    e.g. "parent/*", that is expanded to the directories matching it (files are skipped).
    Environment variables and `~` are expanded first, e.g. "$TMPDIR/data/*".
    """
    if isinstance(spec, (str, Path)):
        spec = [spec]
    directories = []
    for entry in spec:
        entry = os.path.expanduser(os.path.expandvars(str(entry)))
        if glob.has_magic(entry):
            matches = sorted(Path(p) for p in glob.glob(entry) if Path(p).is_dir())
            assert matches, f"No directories match {entry}"
            directories.extend(matches)
        else:
            assert Path(entry).is_dir(), f"{entry} is not a directory"
            directories.append(Path(entry))
    assert len(set(directories)) == len(directories), f"A directory is listed more than once in {spec}"
    return directories


def mean_std(arrays: Iterable[np.ndarray]):
    """Mean and standard deviation of all the arrays' values together, one array at a time."""
    count = 0
    mean = 0.0
    M2 = 0.0

    for array in arrays:
        batch_count = array.size
        batch_mean = np.mean(array)
        batch_M2 = np.var(array) * batch_count

        delta = batch_mean - mean
        new_count = count + batch_count
        mean += delta * batch_count / new_count
        M2 += batch_M2 + delta ** 2 * count * batch_count / new_count
        count = new_count
        del array

    std = np.sqrt(M2 / (count - 1))
    return mean, std


def min_max(arrays: Iterable[np.ndarray]):
    """Min and max of all the arrays' values, which must have an integer dtype."""
    min_ = np.inf
    max_ = -np.inf

    for array in arrays:
        if array.dtype.kind not in ("u", "i"):
            raise TypeError(f"Data must have an integer dtype for a discretised noise model, not {array.dtype}")
        max_ = max(max_, array.max())
        min_ = min(min_, array.min())
        del array
    return min_, max_


def _arrays(source: ImageDirectory):
    """Each of a directory's files as an array, from memory if preloaded, else read one at a time."""
    if source.arrays is not None:
        yield from source.arrays
    else:
        for file in source.image_files:
            yield tif.imread(file)


def raw_mean_std(source: ImageDirectory):
    """Raw intensity mean and standard deviation of a directory, cached in its mean_std.pt."""
    mean_std_file = Path(source.directory) / "mean_std.pt"
    if mean_std_file.exists():
        mean, std = torch.load(mean_std_file)
    else:
        mean, std = mean_std(_arrays(source))
        mean, std = torch.as_tensor(mean).float(), torch.as_tensor(std).float()
        torch.save(torch.stack((mean, std)), mean_std_file)
    return mean, std


def raw_min_max(source: ImageDirectory):
    """Raw intensity bounds of a directory, cached in its raw_min_max.pt. Checks the data are integers."""
    min_max_file = Path(source.directory) / "raw_min_max.pt"
    if min_max_file.exists():
        min_, max_ = torch.load(min_max_file)
    else:
        min_, max_ = min_max(_arrays(source))
        min_, max_ = torch.as_tensor(min_).float(), torch.as_tensor(max_).float()
        torch.save(torch.stack((min_, max_)), min_max_file)
    return min_, max_


def global_mean_std(sources: Sequence[ImageDirectory]):
    """Mean and standard deviation of all the directories' voxels together.

    Each directory's statistics are computed (or loaded from its cache) by `raw_mean_std`,
    then pooled the same way `mean_std` pools files, weighted by each directory's voxel count.
    """
    print(f"Calculating mean and std of {len(sources)} directories...")
    count = 0
    global_mean = torch.zeros((), dtype=torch.float64)
    M2 = torch.zeros((), dtype=torch.float64)
    for source in tqdm(sources):
        mean, std = raw_mean_std(source)
        mean, std = mean.double(), std.double()
        directory_count = source.n_voxels
        delta = mean - global_mean
        new_count = count + directory_count
        global_mean = global_mean + delta * directory_count / new_count
        M2 = M2 + std**2 * (directory_count - 1) + delta**2 * count * directory_count / new_count
        count = new_count
    return global_mean.float(), torch.sqrt(M2 / (count - 1)).float()


def global_min_max(sources: Sequence[ImageDirectory]):
    """Min and max raw intensity of all the directories, from their caches (see `raw_min_max`)."""
    print(f"Calculating min and max of {len(sources)} directories...")
    bounds = [raw_min_max(source) for source in tqdm(sources)]
    return min(b[0] for b in bounds), max(b[1] for b in bounds)


def sample_voxels(sources: Sequence[ImageDirectory], n_per_file: int = 100_000, seed: int = 0):
    """Up to `n_per_file` randomly chosen voxels from each file, for estimating percentiles."""
    rng = np.random.default_rng(seed)
    samples = []
    for source in tqdm(sources):
        for array in _arrays(source):
            flat = array.reshape(-1)
            if flat.size > n_per_file:
                flat = flat[rng.choice(flat.size, n_per_file, replace=False)]
            samples.append(flat.astype(np.float64))
    return np.concatenate(samples)


def preload_sources(*source_lists):
    """Loads every distinct source's files into memory (see `ImageDirectory.preload`).
    Sources are shared between lists when validation images are split from training directories."""
    sources = list({id(s): s for sources in source_lists if sources is not None for s in sources}.values())
    print(f"Loading {len(sources)} directories into memory...")
    for source in tqdm(sources):
        source.preload()
    n_bytes = sum(a.nbytes for source in sources for a in source.arrays)
    print(f"Loaded {n_bytes / 2**30:.2f} GiB into memory.")


def split_samples(sources, train_split, seed=0):
    """Randomly splits each directory's images into training and validation indices."""
    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    for source in sources:
        order = rng.permutation(len(source)).tolist()
        n_train = int(train_split * len(order))
        train_indices.append(sorted(order[:n_train]))
        val_indices.append(sorted(order[n_train:]))
    return train_indices, val_indices


class ImageDataset(torch.utils.data.Dataset):
    """Random crops of 1 to 3D images, one ImageDirectory per directory, in raw intensities.

    Each image appears `n_iters` times per epoch, each time as a new random crop.

    Args:
        sources (list): One ImageDirectory per directory.
        crop_size (Sequence[int], optional): Random crop size. Whole images if None.
        sample_indices (list, optional): For each directory, the indices of its images to use.
            Defaults to all of them.
        n_iters (int): Crops of each image per epoch.
        clip (tuple, optional): (min, max) to clamp the data to.
    """

    def __init__(self, sources, crop_size=None, sample_indices=None, n_iters=1, clip=None):
        self.sources = list(sources)
        self.crop_size = crop_size
        if sample_indices is None:
            sample_indices = [range(len(source)) for source in self.sources]
        self.items = [(d, s) for d, samples in enumerate(sample_indices) for s in samples]
        self.n_iters = n_iters
        self.clip = clip
        n_channels = {source.n_channels for source in self.sources}
        assert len(n_channels) <= 1, f"Directories have different numbers of channels: {n_channels}"
        self.n_channels = n_channels.pop() if n_channels else 1

    def __len__(self):
        return len(self.items) * self.n_iters

    def mean_spatial_voxels(self):
        """Mean number of spatial voxels in an image."""
        return np.mean([np.prod(self.sources[d]._spatial_sizes(s)) for d, s in self.items])

    def __getitem__(self, idx):
        directory_idx, sample_idx = self.items[idx % len(self.items)]
        x = self.sources[directory_idx].load(sample_idx, self.crop_size)
        if self.clip is not None:
            x = np.clip(x, *self.clip)
        # float32 holds integer intensities up to 2**24 exactly
        return torch.from_numpy(x)


def default_num_workers():
    """One fewer than the CPUs available to this process, at most 8."""
    if hasattr(os, "sched_getaffinity"):
        n_cpus = len(os.sched_getaffinity(0))
    else:  # e.g. macOS
        n_cpus = os.cpu_count() or 1
    return min(max(n_cpus - 1, 0), 8)


class DataModule(LightningDataModule):
    """Training and validation crops from directories of 1 to 3D tifs.

    `setup` computes the training data's global statistics, `data_mean` and `data_std`, and,
    for a discretised noise model, `data_min` and `data_max`, which the model needs.

    Args:
        train_data_directories (list): Data directories, one per acquisition session.
        val_data_directories (list, optional): Held-out directories for validation. If None,
            each training directory's images are split `train_split`/`1 - train_split`.
        n_dimensions (int): Number of spatial dimensions, 1 to 3.
        axes (str): Axes of each file as stored.
        crop_size (Sequence[int]): Random crop size.
        train_split (float): Fraction of each directory's images used for training, if no
            validation directories are given.
        batch_size (int): Crops per batch.
        discrete (bool): Whether the noise model is discretised, so needs the data's min and
            max. Their raw values are cached in each directory's raw_min_max.pt. Padding
            around images smaller than the crop is filled with the min.
        clip (bool): Whether to clamp the data between their 1st and 99th percentiles, rounded
            out to integers so integer data stay integers. The percentiles are estimated from
            a random sample of voxels from each file. With clipping, the mean and std are of
            the clipped sample and, if `discrete`, the clip bounds are the data's min and max.
        num_workers (int, optional): DataLoader workers. Defaults to one fewer than the CPUs, at most 8.
        rounds_per_epoch (int, optional): Crops of each image per epoch. Defaults to the mean
            number of spatial voxels in an image divided by those in a crop (at least 1).
        seed (int): Seed for splitting images into training and validation sets.
        in_memory (bool): Whether to load every file into memory on setup, so crops are sliced
            from arrays rather than read from disk. For data that fits in RAM.
    """

    def __init__(
        self,
        train_data_directories,
        val_data_directories=None,
        n_dimensions: int = 2,
        axes: str | None = None,
        crop_size: Sequence[int] = (256, 256),
        train_split: float = 0.9,
        batch_size: int = 4,
        discrete: bool = False,
        clip: bool = False,
        num_workers: int | None = None,
        rounds_per_epoch: int | None = None,
        seed: int = 0,
        in_memory: bool = False,
    ):
        super().__init__()
        assert 1 <= n_dimensions <= 3, f"number-dimensions must be 1, 2 or 3, not {n_dimensions}"
        assert len(crop_size) == n_dimensions, f"Crop size {crop_size} must have {n_dimensions} dimensions"
        assert axes is not None, "Set `axes` to the axes the images are stored with, e.g. SYX"
        self.num_workers = default_num_workers() if num_workers is None else num_workers
        self.train_data_directories = list(train_data_directories)
        self.val_data_directories = list(val_data_directories) if val_data_directories else None
        self.n_dimensions = n_dimensions
        self.axes = axes
        self.crop_size = list(crop_size)
        self.train_split = train_split
        self.batch_size = batch_size
        self.discrete = discrete
        self.clip = clip
        self.rounds_per_epoch = rounds_per_epoch
        self.seed = seed
        self.in_memory = in_memory
        self.train_set = self.val_set = None
        # Global statistics of the training data, set by `setup`
        self.data_mean = self.data_std = None
        self.data_min = self.data_max = None

    def setup(self, stage=None):
        if self.train_set is not None:
            return  # Already set up, e.g. by the training script to find the number of channels
        directories = self.train_data_directories + (self.val_data_directories or [])
        print(f"Indexing files in {len(directories)} directories...")
        sources = [ImageDirectory(d, self.axes, self.n_dimensions) for d in tqdm(directories)]
        train_sources = sources[: len(self.train_data_directories)]
        val_sources = sources[len(self.train_data_directories) :] if self.val_data_directories else None
        if self.in_memory:
            preload_sources(train_sources, val_sources)

        if val_sources is not None:
            train_indices = val_indices = None
        else:
            train_indices, val_indices = split_samples(train_sources, self.train_split, self.seed)
            if sum(len(v) for v in val_indices) == 0:
                raise ValueError(
                    f"training-split {self.train_split} leaves no validation images. "
                    "Lower it, or give validation directories with `val-dir`."
                )
            val_sources = train_sources

        # Statistics of the training data, which the model normalises training and validation data with
        clip_bounds = None
        if self.clip:
            print("Estimating 1st and 99th percentiles for clipping...")
            voxels = sample_voxels(train_sources, seed=self.seed)
            clip_bounds = (float(math.floor(np.percentile(voxels, 1))), float(math.ceil(np.percentile(voxels, 99))))
            print(f"Clipping data to {clip_bounds}")
            voxels = np.clip(voxels, *clip_bounds)
            self.data_mean = torch.tensor(voxels.mean(), dtype=torch.float32)
            self.data_std = torch.tensor(voxels.std(ddof=1), dtype=torch.float32)
            del voxels
        else:
            self.data_mean, self.data_std = global_mean_std(train_sources)
        if self.discrete:
            # Checks the data are integers, as well as finding their bounds
            self.data_min, self.data_max = global_min_max(train_sources)
            if clip_bounds is not None:
                self.data_min = torch.tensor(max(clip_bounds[0], float(self.data_min)))
                self.data_max = torch.tensor(min(clip_bounds[1], float(self.data_max)))
            # Padding must lie within the bounds of the discretised noise model
            for source in set(train_sources) | set(val_sources):
                source.fill_value = float(self.data_min)
        print(f"Data mean: {self.data_mean.item():.4g}, std: {self.data_std.item():.4g}")
        if self.discrete:
            print(f"Data min: {self.data_min.item():.0f}, max: {self.data_max.item():.0f}")

        self.train_set = ImageDataset(train_sources, self.crop_size, train_indices, clip=clip_bounds)
        self.val_set = ImageDataset(val_sources, self.crop_size, val_indices, clip=clip_bounds)
        if self.rounds_per_epoch is None:
            n_iters = max(1, int(self.train_set.mean_spatial_voxels() // np.prod(self.crop_size)))
        else:
            n_iters = self.rounds_per_epoch
        self.train_set.n_iters = self.val_set.n_iters = n_iters
        assert self.train_set.n_channels == self.val_set.n_channels, "Training and validation data have different numbers of channels"
        self.n_channels = self.train_set.n_channels
        print(
            f"{len(self.train_set.items)} training and {len(self.val_set.items)} validation images, "
            f"{n_iters} crops of each per epoch"
        )

    def _loader(self, dataset, shuffle):
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            multiprocessing_context=self._multiprocessing_context(),
        )

    def train_dataloader(self):
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_set, shuffle=False)

    def _multiprocessing_context(self):
        """How DataLoader workers are started: forked on Linux when data are in memory, else the default.

        Spawned or forkserver workers are sent a pickled copy of the dataset, so each would hold
        its own copy of the preloaded arrays. Forked workers share the parent's copy-on-write,
        and the arrays are never written. Workers must not use CUDA, which forked processes can't.
        Fork is unsafe on macOS, so there every worker still holds a copy.
        """
        if self.in_memory and self.num_workers > 0 and sys.platform.startswith("linux"):
            return "fork"
        return None
