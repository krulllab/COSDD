"""Training data: directories of tifs loaded as random crops of raw intensities.

The datamodule computes the training data's global statistics, which the model saves and
normalises every batch with, so that held-out data are normalised the same way.

1 to 3D data: each directory holds images acquired in the same session, each image its own file
(or several images along the sample axes of a file). One dataset item is one image.
4D data: each directory holds a movie, one 3D tif per frame. One dataset item is one movie.

Either way, each directory is a "movie" with its own discretisation bounds and noise parameters.
"""

import glob
import os
import random
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tifffile as tif
import torch
from pytorch_lightning import LightningDataModule
from tqdm import tqdm

from cosdd.images import ImageDirectory
from cosdd.tseries import TseriesLoader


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


def mean_std(arrays):
    count = 0
    mean = 0.0
    M2 = 0.0

    for array in arrays:
        array = array.reshape(-1).astype(float)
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
    min_ = np.inf
    max_ = -np.inf

    for array in arrays:
        if not array.dtype.kind == "u" and not array.dtype.kind == "i" :
            raise TypeError("Data must integer dtype for a discretised noise model")
        max_ = max(max_, array.max())
        min_ = min(min_, array.min())
        del array
    return min_, max_


def raw_mean_std(data_directory: Path, image_files: Iterable[Path]):
    """Raw intensity mean and standard deviation of a directory, cached in its mean_std.pt.
    Files are loaded one at a time and discarded."""
    mean_std_file = data_directory / "mean_std.pt"
    if mean_std_file.exists():
        mean, std = torch.load(mean_std_file)
    else:
        mean, std = mean_std(tif.imread(file) for file in image_files)
        mean, std = torch.as_tensor(mean).float(), torch.as_tensor(std).float()
        torch.save(torch.stack((mean, std)), mean_std_file)
    return mean, std


def raw_min_max(data_directory: Path, image_files: Iterable[Path]):
    """Raw (unnormalised) intensity bounds of a directory, cached in its raw_min_max.pt.
    Files are loaded one at a time and discarded."""
    # Not min_max.pt: older versions cached values normalised with
    # per-directory statistics there
    min_max_file = data_directory / "raw_min_max.pt"
    if min_max_file.exists():
        min_, max_ = torch.load(min_max_file)
    else:
        min_, max_ = min_max(tif.imread(file) for file in image_files)
        min_, max_ = torch.as_tensor(min_).float(), torch.as_tensor(max_).float()
        torch.save(torch.stack((min_, max_)), min_max_file)
    return min_, max_


def global_mean_std(data_directories, sources):
    """Mean and standard deviation of all the directories' voxels together.

    Each directory's statistics are computed (or loaded from its cache) by `raw_mean_std`,
    then pooled the same way `mean_std` pools files, weighted by each directory's voxel count.
    """
    print(f"Calculating global mean and std over {len(data_directories)} directories...")
    count = 0
    global_mean = torch.zeros((), dtype=torch.float32)
    M2 = torch.zeros((), dtype=torch.float32)
    for data_directory, source in zip(tqdm(data_directories), sources):
        mean, std = raw_mean_std(data_directory, source.image_files)
        mean, std = mean.double(), std.double()
        directory_count = source.n_voxels
        delta = mean - global_mean
        new_count = count + directory_count
        global_mean = global_mean + delta * directory_count / new_count
        M2 = M2 + std**2 * (directory_count - 1) + delta**2 * count * directory_count / new_count
        count = new_count
    global_mean, global_std = global_mean.float(), torch.sqrt(M2 / (count - 1)).float()
    print(f"global mean: {global_mean.item()}, global std: {global_std.item()}")
    return global_mean, global_std


class DirectoryDataset(torch.utils.data.Dataset):
    """Base of the training datasets: one source (ImageDirectory or TseriesLoader) per directory.

    Items are raw intensities. The model normalises every directory with the same global
    statistics so that they can share a noise model. With a discretised noise model each
    directory also has its own raw bounds, which the model normalises with the same statistics.
    """

    def __init__(self, data_directories, sources, crop_size):
        self.data_directories = list(data_directories)
        self.sources = list(sources)
        self.n_movies = len(self.data_directories)
        self.crop_size = crop_size
        self.discrete = False
        # Raw (unnormalised) intensity bounds of each directory, when discrete
        self.raw_mins = [None] * self.n_movies
        self.raw_maxes = [None] * self.n_movies
        n_channels = {source.n_channels for source in self.sources}
        assert len(n_channels) <= 1, f"Directories have different numbers of channels: {n_channels}"
        self.n_channels = n_channels.pop() if n_channels else 1

    def set_discrete(self, discrete):
        """For a discretised noise model, finds each directory's raw min and max,
        and fills padded voxels with the min so they stay within the bounds.

        Raw values are cached in the directory's raw_min_max.pt. Continuous data
        is assumed unclipped, so has no bounds and keeps the default fill value.
        """
        self.discrete = discrete
        if not discrete:
            return
        print(f"Calculating min and max of {self.n_movies} directories...")
        for i, (data_directory, source) in enumerate(zip(tqdm(self.data_directories), self.sources)):
            min_, max_ = raw_min_max(data_directory, source.image_files)
            self.raw_mins[i] = min_
            self.raw_maxes[i] = max_
            source.fill_value = float(min_)
        print("Calculated min and max.")

    def check_integer(self):
        """Raises a TypeError unless every directory's data has an integer dtype,
        as dequantisation needs. Uses (and caches) the raw bounds, which check this."""
        for data_directory, source in zip(self.data_directories, self.sources):
            raw_min_max(data_directory, source.image_files)

    def _package(self, x: np.ndarray, movie_idx: int):
        """The training item for `x` [C, *spatial] from movie `movie_idx`, in raw intensities."""
        # float32 holds integer intensities up to 2**24 exactly
        x = torch.from_numpy(x).to(torch.float32)
        if self.discrete:
            min_, max_ = self.raw_mins[movie_idx], self.raw_maxes[movie_idx]
        else:
            # Unused without a discretised noise model, but batches need the keys
            min_ = max_ = torch.tensor(float("nan"))
        expand = lambda v: v[*[None] * x.ndim]  # broadcast against [C, *spatial]
        return {
            "x": x,
            # Indexes this dataset's table of per-movie noise parameters
            "movie_idx": torch.tensor(movie_idx),
            "min": expand(min_),
            "max": expand(max_),
        }

    def movie_item(self, movie_idx: int):
        """A random crop from movie `movie_idx`."""
        raise NotImplementedError


class MovieDataset(DirectoryDataset):
    """4D: one item per movie, a random window of `n_frames` frames cropped to `crop_size` (Z, Y, X)."""

    def __init__(self, data_directories, n_frames, crop_size=None, axes="ZYX", sources=None):
        if sources is None:
            sources = [TseriesLoader(d, n_frames, axes=axes) for d in data_directories]
        super().__init__(data_directories, sources, crop_size)

    def __len__(self):
        return self.n_movies

    def __getitem__(self, idx):
        tseries = self.sources[idx](self.crop_size)
        return self._package(tseries[None], idx)  # add channel dim

    def movie_item(self, movie_idx):
        return self[movie_idx]


class ImageDataset(DirectoryDataset):
    """1 to 3D: one item per image, randomly cropped to `crop_size`.

    Args:
        sample_indices (list, optional): For each directory, the indices of its images to use.
            Defaults to all of them.
    """

    def __init__(self, data_directories, sources, crop_size=None, sample_indices=None):
        super().__init__(data_directories, sources, crop_size)
        if sample_indices is None:
            sample_indices = [range(len(source)) for source in self.sources]
        self.sample_indices = [list(s) for s in sample_indices]
        self.items = [(m, s) for m, samples in enumerate(self.sample_indices) for s in samples]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        movie_idx, sample_idx = self.items[idx]
        return self._package(self.sources[movie_idx].load(sample_idx, self.crop_size), movie_idx)

    def movie_item(self, movie_idx):
        sample_idx = random.choice(self.sample_indices[movie_idx])
        return self._package(self.sources[movie_idx].load(sample_idx, self.crop_size), movie_idx)


class PairedImageDataset(ImageDataset):
    """1 to 3D noisy images paired with high SNR ground truth, for supervised training.

    `gt_directories` mirror `data_directories`: the same directory names, file names and
    shapes. Each item's `x` (noisy) and `y` (ground truth) are the same crop of a pair, in
    raw intensities. The model normalises noisy images with the noisy data's global statistics
    and ground truth with its own.
    """

    def __init__(self, data_directories, sources, gt_directories, gt_sources, crop_size=None, sample_indices=None):
        super().__init__(data_directories, sources, crop_size, sample_indices)
        self.gt_directories = list(gt_directories)
        self.gt_sources = list(gt_sources)
        assert len(self.gt_directories) == self.n_movies, (
            f"{self.n_movies} noisy directories but {len(self.gt_directories)} ground truth directories"
        )
        for directory, gt_directory, source, gt_source in zip(
            self.data_directories, self.gt_directories, self.sources, self.gt_sources
        ):
            assert Path(directory).name == Path(gt_directory).name, (
                f"Noisy directory {directory} is paired with ground truth directory {gt_directory}"
            )
            names = [f.name for f in source.image_files]
            gt_names = [f.name for f in gt_source.image_files]
            assert names == gt_names, f"Files in {directory} and {gt_directory} differ: {names} vs {gt_names}"
            assert source.shapes == gt_source.shapes, (
                f"Shapes of images in {directory} and {gt_directory} differ: {source.shapes} vs {gt_source.shapes}"
            )
    def _load_pair(self, movie_idx, sample_idx):
        source = self.sources[movie_idx]
        starts = source.random_starts(sample_idx, self.crop_size) if self.crop_size is not None else None
        x = source.load(sample_idx, self.crop_size, starts)
        y = torch.from_numpy(self.gt_sources[movie_idx].load(sample_idx, self.crop_size, starts))
        item = self._package(x, movie_idx)
        item["y"] = y.to(torch.float32)
        return item

    def __getitem__(self, idx):
        return self._load_pair(*self.items[idx])

    def movie_item(self, movie_idx):
        return self._load_pair(movie_idx, random.choice(self.sample_indices[movie_idx]))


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


class MovieRoundsBatchSampler(torch.utils.data.Sampler):
    """Batches of movie indices in which no optimiser step sees a movie twice.

    An epoch is `rounds` rounds. Each round shuffles the movies and splits them
    into optimiser steps of `batch_size * n_grad_batches` distinct movies, each
    split into `n_grad_batches` batches. Movies left over when the number of
    movies isn't a multiple of the step size are skipped for that round; they
    are chosen at random, so every movie is used equally often on average.

    The dataset draws a new random crop each time a movie is indexed, so every
    round sees new crops.

    Args:
        n_movies (int): Number of movies (length of the dataset).
        batch_size (int): Movies per batch.
        n_grad_batches (int): Batches accumulated into one optimiser step.
        rounds (int): Rounds per epoch.
    """

    def __init__(self, n_movies, batch_size, n_grad_batches=1, rounds=1):
        step_size = batch_size * n_grad_batches
        if step_size > n_movies:
            raise ValueError(
                f"batch-size ({batch_size}) x number-grad-batches ({n_grad_batches}) = {step_size} "
                f"is more than the {n_movies} training movies, so an optimiser step would see a movie twice"
            )
        self.n_movies = n_movies
        self.batch_size = batch_size
        self.rounds = rounds
        self.steps_per_round = n_movies // step_size
        self.batches_per_round = self.steps_per_round * n_grad_batches

    def __len__(self):
        return self.rounds * self.batches_per_round

    def __iter__(self):
        for _ in range(self.rounds):
            movies = torch.randperm(self.n_movies).tolist()
            for b in range(self.batches_per_round):
                yield movies[b * self.batch_size : (b + 1) * self.batch_size]


class DataModule(LightningDataModule):
    """Training and validation crops from directories of 1 to 4D tifs.

    Args:
        train_data_directories (list): One directory per session (1-3D) or movie (4D).
        val_data_directories (list, optional): Held-out directories, whose noise parameters
            are fitted separately. If None (1-3D only), each training directory's images are
            split `train_split`/`1 - train_split` and validation uses the training directories'
            noise parameters.
        n_dimensions (int): Number of spatial dimensions, 1 to 4.
        axes (str): Axes of each file as stored. For 4D, of each frame (a permutation of ZYX).
        crop_size (Sequence[int]): Random crop size, (T, Z, Y, X) for 4D.
        integer (bool): Whether to check that the data have an integer dtype, as a
            dequantised noise model needs. Discretised (`discrete`) data are always checked.
        rounds_per_epoch (int): Each round draws one crop from every training
            movie (4D) or image (1-3D), so controls how often validation runs.
        n_grad_batches (int): Batches accumulated into one optimiser step,
            used so that no step sees the same movie twice (4D).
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
        batch_size=4,
        discrete=False,
        integer=False,
        num_workers: int | None = None,
        rounds_per_epoch: int = 1,
        n_grad_batches: int = 1,
        seed: int = 0,
        in_memory: bool = False,
    ):
        super().__init__()
        assert 1 <= n_dimensions <= 4, f"number-dimensions must be 1, 2, 3 or 4, not {n_dimensions}"
        assert len(crop_size) == n_dimensions, f"Crop size {crop_size} must have {n_dimensions} dimensions"
        if n_dimensions == 4:
            assert val_data_directories, "4D data needs validation movies (`val-dir`)"
            axes = axes or "ZYX"
        else:
            assert axes is not None, "Set `axes` to the axes the images are stored with, e.g. SYX"
        if num_workers is None:
            # Leave one of the allocated CPUs for the main process
            num_workers = min(max(len(os.sched_getaffinity(0)) - 1, 0), 8)
        self.num_workers = num_workers
        self.train_data_directories = list(train_data_directories)
        self.val_data_directories = list(val_data_directories) if val_data_directories else None
        self.n_dimensions = n_dimensions
        self.axes = axes
        self.crop_size = list(crop_size)
        self.train_split = train_split
        self.batch_size = batch_size
        self.discrete = discrete
        self.integer = integer
        self.rounds_per_epoch = rounds_per_epoch
        self.n_grad_batches = n_grad_batches
        self.seed = seed
        self.in_memory = in_memory
        # Whether validation images come from the training directories, so use their noise parameters
        self.val_shares_train_noise_params = self.val_data_directories is None
        self.train_set = self.val_set = None
        # Global statistics of the training data, set by `setup`, which the model normalises with
        self.data_mean = self.data_std = None

    def setup(self, stage=None):
        if self.train_set is not None:
            return  # Already set up, e.g. by the training script to find the number of channels
        n_directories = len(self.train_data_directories) + len(self.val_data_directories or [])
        print(f"Indexing files in {n_directories} directories...")
        # Reads every file's header (and, for 4D, motion correction), so one bar over all directories
        progress = tqdm(total=n_directories)
        if self.n_dimensions == 4:
            n_frames, crop_size = self.crop_size[0], self.crop_size[1:]
            make_source = lambda d: TseriesLoader(d, n_frames, axes=self.axes)
        else:
            make_source = lambda d: ImageDirectory(d, self.axes, self.n_dimensions)

        def make_sources(directories):
            sources = []
            for d in directories:
                sources.append(make_source(d))
                progress.update()
            return sources

        train_sources = make_sources(self.train_data_directories)
        val_sources = make_sources(self.val_data_directories) if self.val_data_directories is not None else None
        progress.close()
        if self.in_memory:
            preload_sources(train_sources, val_sources)

        if self.n_dimensions == 4:
            self.train_set = MovieDataset(self.train_data_directories, n_frames, crop_size, sources=train_sources)
            self.val_set = MovieDataset(self.val_data_directories, n_frames, crop_size, sources=val_sources)
        else:
            if val_sources is not None:
                self.train_set = ImageDataset(self.train_data_directories, train_sources, self.crop_size)
                self.val_set = ImageDataset(self.val_data_directories, val_sources, self.crop_size)
            else:
                train_indices, val_indices = split_samples(train_sources, self.train_split, self.seed)
                if sum(len(v) for v in val_indices) == 0:
                    raise ValueError(
                        f"training-split {self.train_split} leaves no validation images. "
                        "Lower it, or give validation directories with `val-dir`."
                    )
                # Each directory's training and validation images share a source, so share the fill value
                self.train_set = ImageDataset(self.train_data_directories, train_sources, self.crop_size, train_indices)
                self.val_set = ImageDataset(self.train_data_directories, train_sources, self.crop_size, val_indices)
        assert self.train_set.n_channels == self.val_set.n_channels, "Training and validation data have different numbers of channels"
        self.n_channels = self.train_set.n_channels
        print(
            f"{len(self.train_set)} training and {len(self.val_set)} validation items "
            f"from {self.train_set.n_movies} training and {self.val_set.n_movies} validation directories"
        )

        # The model normalises training and validation data with the training statistics
        self.data_mean, self.data_std = global_mean_std(self.train_set.data_directories, self.train_set.sources)
        self.train_set.set_discrete(self.discrete)
        self.val_set.set_discrete(self.discrete)
        if self.integer and not self.discrete:
            self.train_set.check_integer()
            self.val_set.check_integer()

    def train_dataloader(self):
        if self.n_dimensions == 4:
            batch_sampler = MovieRoundsBatchSampler(
                len(self.train_set), self.batch_size, self.n_grad_batches, self.rounds_per_epoch
            )
            loader_args = dict(batch_sampler=batch_sampler)
        else:
            sampler = torch.utils.data.RandomSampler(
                self.train_set, num_samples=self.rounds_per_epoch * len(self.train_set)
            )
            loader_args = dict(sampler=sampler, batch_size=self.batch_size)
        return torch.utils.data.DataLoader(
            self.train_set,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=True,
            multiprocessing_context=self._multiprocessing_context(),
            **loader_args,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=True,
            multiprocessing_context=self._multiprocessing_context(),
        )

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


class PairedDataModule(DataModule):
    """Crops of 1 to 3D noisy images and their ground truth, for supervised training.

    Args:
        train_gt_directories (list): Ground truth directories mirroring `train_data_directories`.
        val_gt_directories (list, optional): Ground truth directories mirroring
            `val_data_directories`. Needed if, and only if, those are given.
        Other arguments are as for `DataModule`.
    """

    def __init__(self, train_data_directories, train_gt_directories, val_data_directories=None,
                 val_gt_directories=None, **kwargs):
        super().__init__(train_data_directories, val_data_directories, **kwargs)
        assert self.n_dimensions <= 3, "Supervised training supports 1 to 3D data only"
        assert (val_data_directories is None) == (val_gt_directories is None), (
            "Give ground truth directories (`val-gt-dir`) for, and only for, validation directories (`val-dir`)"
        )
        self.train_gt_directories = list(train_gt_directories)
        self.val_gt_directories = list(val_gt_directories) if val_gt_directories else None
        # Global statistics of the training ground truth, set by `setup`
        self.gt_mean = self.gt_std = None

    def setup(self, stage=None):
        if self.train_set is not None:
            return  # Already set up, e.g. by the training script to find the number of channels
        print("Indexing files...")
        make_sources = lambda directories: [ImageDirectory(d, self.axes, self.n_dimensions) for d in tqdm(directories)]
        train_sources = make_sources(self.train_data_directories)
        train_gt_sources = make_sources(self.train_gt_directories)
        if self.val_data_directories is not None:
            val_sources = make_sources(self.val_data_directories)
            val_gt_sources = make_sources(self.val_gt_directories)
        else:
            val_sources = val_gt_sources = None
        if self.in_memory:
            preload_sources(train_sources, train_gt_sources, val_sources, val_gt_sources)
        if self.val_data_directories is not None:
            self.train_set = PairedImageDataset(
                self.train_data_directories, train_sources, self.train_gt_directories, train_gt_sources, self.crop_size
            )
            self.val_set = PairedImageDataset(
                self.val_data_directories, val_sources, self.val_gt_directories, val_gt_sources, self.crop_size,
            )
        else:
            # Ground truth mirrors the noisy images, so the same indices split both
            train_indices, val_indices = split_samples(train_sources, self.train_split, self.seed)
            if sum(len(v) for v in val_indices) == 0:
                raise ValueError(
                    f"training-split {self.train_split} leaves no validation images. "
                    "Lower it, or give validation directories with `val-dir` and `val-gt-dir`."
                )
            self.train_set = PairedImageDataset(
                self.train_data_directories, train_sources, self.train_gt_directories, train_gt_sources,
                self.crop_size, train_indices,
            )
            self.val_set = PairedImageDataset(
                self.train_data_directories, train_sources, self.train_gt_directories, train_gt_sources,
                self.crop_size, val_indices,
            )
        assert self.train_set.n_channels == self.val_set.n_channels, "Training and validation data have different numbers of channels"
        self.n_channels = self.train_set.n_channels
        print(
            f"{len(self.train_set)} training and {len(self.val_set)} validation pairs "
            f"from {self.train_set.n_movies} training and {self.val_set.n_movies} validation directories"
        )

        # The model normalises training and validation pairs with the training statistics
        self.data_mean, self.data_std = global_mean_std(self.train_set.data_directories, self.train_set.sources)
        self.gt_mean, self.gt_std = global_mean_std(self.train_set.gt_directories, self.train_set.gt_sources)
