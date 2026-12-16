"""Tier 1: loading, global statistics, discretisation bounds, fill values and tiling."""

import itertools
import random

import numpy as np
import pytest
import tifffile as tif
import torch

from cosdd import utils
from cosdd.data import (
    DataModule, ImageDataset, MovieDataset, MovieRoundsBatchSampler, global_mean_std, resolve_data_directories,
)
from cosdd.images import ImageDirectory
from cosdd.tseries import TseriesLoader

from conftest import FRAME_SHAPE, IMAGE_AXES, IMAGE_OFFSETS, IMAGE_SHAPES, OFFSETS, RANGE

CROP = (4, 8, 8)  # (Z, Y, X)
N_FRAMES_PER_SAMPLE = 2
IMAGE_CROP = (16, 16)  # (Y, X)


def prepared_dataset(directories, discrete=True):
    ds = MovieDataset(directories, n_frames=N_FRAMES_PER_SAMPLE, crop_size=CROP)
    ds.set_discrete(discrete)
    return ds


def prepared_image_dataset(directories, discrete=True):
    sources = [ImageDirectory(d, IMAGE_AXES, n_dimensions=2) for d in directories]
    ds = ImageDataset(directories, sources, crop_size=IMAGE_CROP)
    ds.set_discrete(discrete)
    return ds


def all_voxels(directories):
    return np.concatenate([tif.imread(f).ravel() for d in directories for f in sorted(d.glob("*.tif"))])


def tseries_datamodule(train_dirs, val_dirs, **kwargs):
    kwargs = dict(dict(batch_size=1, discrete=True, num_workers=0), **kwargs)
    return DataModule(
        train_data_directories=train_dirs, val_data_directories=val_dirs,
        n_dimensions=4, crop_size=(N_FRAMES_PER_SAMPLE, *CROP), **kwargs,
    )


# ---------------------------------------------------------------- 4D movies


def test_global_statistics_match_direct_computation(tseries_dirs):
    ds = prepared_dataset(tseries_dirs)
    mean, std = global_mean_std(ds.data_directories, ds.sources)
    voxels = all_voxels(tseries_dirs).astype(np.float64)
    assert float(mean) == pytest.approx(voxels.mean(), rel=1e-5)
    assert float(std) == pytest.approx(voxels.std(ddof=1), rel=1e-5)


def test_items_raw_on_lattice_within_bounds(tseries_dirs):
    """Items are raw intensities on the integer lattice the discretised noise model
    assumes, with their movie's raw bounds (the model normalises them)."""
    ds = prepared_dataset(tseries_dirs)
    random.seed(0)
    for idx, offset in enumerate(OFFSETS):
        for _ in range(5):
            item = ds[idx]
            assert set(item) == {"x", "movie_idx", "min", "max"}
            assert item["movie_idx"].item() == idx
            assert item["min"].item() == offset
            assert item["max"].item() == offset + RANGE

            x = item["x"]
            assert x.dtype == torch.float32
            assert torch.equal(x, x.round()), "off the integer lattice"
            assert (x >= item["min"]).all() and (x <= item["max"]).all()


def test_out_of_frame_voxels_filled_with_min(tseries_dirs):
    ds = prepared_dataset(tseries_dirs)
    loader = ds.sources[0]
    assert loader.fill_value == OFFSETS[0]
    # Frame 1 of this directory is shifted entirely outside the frame
    window = loader.load_window(0, (0, 0, 0), CROP)
    assert (window[1] == OFFSETS[0]).all()
    # A window hanging off the edge of the frame
    window = loader.load_window(2, (0, FRAME_SHAPE[1] - 4, FRAME_SHAPE[2] - 4), CROP)
    assert (window[:, :, 4:, :] == OFFSETS[0]).all() and (window[:, :, :, 4:] == OFFSETS[0]).all()


def test_frame_axes_permuted_on_load(tseries_dirs, tmp_path):
    """Frames stored as YXZ load the same as the same frames stored as ZYX."""
    zyx_dir = tseries_dirs[0]
    yxz_dir = tmp_path / "yxz"
    yxz_dir.mkdir()
    for f in sorted(zyx_dir.glob("*.tif")):
        tif.imwrite(yxz_dir / f.name, tif.imread(f).transpose(1, 2, 0), photometric="minisblack")
    for f in sorted(zyx_dir.glob("*_motion_correction.npy")):
        np.save(yxz_dir / f.name, np.load(f))
    zyx, yxz = TseriesLoader(zyx_dir, 3), TseriesLoader(yxz_dir, 3, axes="YXZ")
    assert yxz.frame_shape == zyx.frame_shape == FRAME_SHAPE
    for start in [(0, 0, 0), (1, 5, 3), (-1, 12, -2)]:
        assert np.array_equal(yxz.load_window(2, start, CROP), zyx.load_window(2, start, CROP))


def test_movie_without_motion_correction_loads_uncorrected(tseries_dirs):
    d = tseries_dirs[1]  # unshifted, so loads the same with or without its (zero) shifts
    expected = TseriesLoader(d, 3).load_window(1, (0, 2, 3), CROP)
    for f in d.glob("*_motion_correction.npy"):
        f.unlink()
    with pytest.warns(UserWarning, match="without motion correction"):
        loader = TseriesLoader(d, 3)
    assert (loader.shifts == 0).all() and len(loader.shifts) == len(loader)
    assert np.array_equal(loader.load_window(1, (0, 2, 3), CROP), expected)


def test_partial_motion_correction_rejected(tseries_dirs):
    d = tseries_dirs[1]
    next(d.glob("*_motion_correction.npy")).unlink()
    with pytest.raises(AssertionError, match="motion correction files"):
        TseriesLoader(d, 3)


def test_stale_min_max_cache_ignored(tseries_dirs):
    """Older versions cached per-directory-normalised bounds in min_max.pt."""
    for d in tseries_dirs:
        torch.save(torch.tensor([9.0, 9.0, 9.0]), d / "min_max.pt")
    ds = prepared_dataset(tseries_dirs)
    assert [float(m) for m in ds.raw_mins] == OFFSETS


def test_validation_uses_training_statistics(tseries_dirs):
    train_dirs, val_dirs = tseries_dirs[:2], tseries_dirs[2:]
    dm = tseries_datamodule(train_dirs, val_dirs)
    dm.setup("fit")
    assert not dm.val_shares_train_noise_params
    mean, std = global_mean_std(dm.train_set.data_directories, dm.train_set.sources)
    assert torch.equal(dm.data_mean, mean) and torch.equal(dm.data_std, std)
    # Validation bounds are its own movies', in raw intensities
    assert dm.val_set[0]["min"].item() == OFFSETS[2]
    batch = next(iter(dm.train_dataloader()))
    assert batch["x"].shape == (1, 1, N_FRAMES_PER_SAMPLE, *CROP)
    assert batch["min"].shape == (1, 1, 1, 1, 1, 1)


def test_4d_needs_validation_directories(tseries_dirs):
    with pytest.raises(AssertionError, match="val-dir"):
        tseries_datamodule(tseries_dirs, None)


def test_non_discrete_float_data_loads(tmp_path):
    """Float data can't be discretised, but must still train without computing bounds."""
    d = tmp_path / "float_movie"
    d.mkdir()
    rng = np.random.default_rng(0)
    for t in range(4):
        tif.imwrite(d / f"frame_{t:03d}.tif", rng.normal(5.0, 1.0, FRAME_SHAPE).astype(np.float32))
        np.save(d / f"frame_{t:03d}_motion_correction.npy", np.zeros(2))
    ds = prepared_dataset([d], discrete=False)
    assert torch.isfinite(ds[0]["x"]).all()
    assert ds.sources[0].fill_value == 0
    assert not (d / "raw_min_max.pt").exists()

    with pytest.raises(TypeError):
        prepared_dataset([d], discrete=True)


def test_prediction_inputs_match_training(tseries_dirs):
    ds = prepared_dataset(tseries_dirs)
    random.seed(3)
    item = ds[1]
    random.seed(3)
    raw = ds.sources[1](CROP)  # the same random window
    predict_set = utils.PredictDataset([torch.from_numpy(raw)[None]])
    assert torch.equal(predict_set[0], item["x"])


# ---------------------------------------------------------------- 1-3D images


def reference_crop(file, sample, start, crop_size, fill_value):
    """Crop of image `sample` of `file` (stored XSY) by loading it whole: [C=1, Y, X]."""
    image = tif.imread(file).transpose(1, 2, 0)[sample]  # (S, Y, X)
    padded = np.full([s + 2 * c for s, c in zip(image.shape, crop_size)], fill_value, dtype=np.float32)
    padded[crop_size[0] : crop_size[0] + image.shape[0], crop_size[1] : crop_size[1] + image.shape[1]] = image
    y, x = start[0] + crop_size[0], start[1] + crop_size[1]
    return padded[None, y : y + crop_size[0], x : x + crop_size[1]]


@pytest.mark.parametrize("seed", range(4))
def test_image_crops_match_whole_image_loading(image_dirs, seed):
    """Crops read from the file, with axes rearranged after reading, match cropping the whole
    image, including padding with the fill value where an image is smaller than the crop."""
    source = ImageDirectory(image_dirs[0], IMAGE_AXES, n_dimensions=2, fill_value=-1.0)
    assert len(source) == sum(s[1] for s in IMAGE_SHAPES)
    assert source.n_channels == 1
    sample_idx = 0
    for file, (x_size, n_samples, y_size) in zip(source.image_files, IMAGE_SHAPES):
        for sample in range(n_samples):
            random.seed(seed)
            crop = source.load(sample_idx, IMAGE_CROP)
            random.seed(seed)
            starts = [
                -((c - s) // 2) if s <= c else random.randint(0, s - c)
                for s, c in zip((y_size, x_size), IMAGE_CROP)
            ]
            assert crop.shape == (1, *IMAGE_CROP)
            assert np.array_equal(crop, reference_crop(file, sample, starts, IMAGE_CROP, -1.0))
            sample_idx += 1


def test_whole_image_loads_without_crop(image_dirs):
    source = ImageDirectory(image_dirs[0], IMAGE_AXES, n_dimensions=2)
    whole = source.load(1, None)  # second sample of the first file
    expected = tif.imread(source.image_files[0]).transpose(1, 2, 0)[1]
    assert np.array_equal(whole, expected[None].astype(np.float32))


def test_channel_axis(tmp_path):
    d = tmp_path / "channels"
    d.mkdir()
    image = np.random.default_rng(0).integers(0, 100, size=(2, 20, 24), dtype=np.uint16)  # (C, Y, X)
    tif.imwrite(d / "image.tif", image, photometric="minisblack")
    source = ImageDirectory(d, "CYX", n_dimensions=2)
    assert source.n_channels == 2 and len(source) == 1
    assert np.array_equal(source.load(0, None), image.astype(np.float32))


def test_image_statistics_and_bounds_per_session(image_dirs):
    ds = prepared_image_dataset(image_dirs)
    mean, std = global_mean_std(ds.data_directories, ds.sources)
    voxels = all_voxels(image_dirs).astype(np.float64)
    assert float(mean) == pytest.approx(voxels.mean(), rel=1e-5)
    assert float(std) == pytest.approx(voxels.std(ddof=1), rel=1e-5)
    assert [float(m) for m in ds.raw_mins] == IMAGE_OFFSETS
    assert [float(m) for m in ds.raw_maxes] == [o + RANGE for o in IMAGE_OFFSETS]

    assert len(ds) == len(image_dirs) * sum(s[1] for s in IMAGE_SHAPES)
    for idx in range(len(ds)):
        item = ds[idx]
        movie_idx = item["movie_idx"].item()
        offset = IMAGE_OFFSETS[movie_idx]
        assert item["x"].shape == (1, *IMAGE_CROP)
        assert item["min"].shape == (1, 1, 1)
        assert item["min"].item() == offset
        assert item["max"].item() == offset + RANGE
        # Padding is the session's min, so stays within its bounds
        assert (item["x"] >= item["min"]).all() and (item["x"] <= item["max"]).all()


def test_sessions_split_when_no_validation_directories(image_dirs):
    dm = DataModule(
        train_data_directories=image_dirs, val_data_directories=None, n_dimensions=2, axes=IMAGE_AXES,
        crop_size=IMAGE_CROP, train_split=0.5, batch_size=2, discrete=True, num_workers=0,
    )
    dm.setup("fit")
    assert dm.val_shares_train_noise_params
    assert dm.train_set.n_movies == dm.val_set.n_movies == len(image_dirs)
    n_images = sum(s[1] for s in IMAGE_SHAPES)
    for m in range(len(image_dirs)):
        train, val = set(dm.train_set.sample_indices[m]), set(dm.val_set.sample_indices[m])
        assert not train & val and train | val == set(range(n_images))
    # Validation items are indexed by their training session
    for idx in range(len(dm.val_set)):
        movie_idx, _ = dm.val_set.items[idx]
        assert dm.val_set[idx]["movie_idx"].item() == movie_idx
        assert dm.val_set.raw_mins[movie_idx] == dm.train_set.raw_mins[movie_idx]
    # Statistics of all the training sessions' images, which both splits are normalised with
    assert torch.equal(dm.data_mean, global_mean_std(dm.train_set.data_directories, dm.train_set.sources)[0])

    batches = list(dm.train_dataloader())
    assert sum(b["x"].shape[0] for b in batches) == len(dm.train_set)
    assert batches[0]["x"].shape == (2, 1, *IMAGE_CROP)


def test_split_without_validation_images_rejected(image_dirs):
    dm = DataModule(
        train_data_directories=image_dirs, n_dimensions=2, axes=IMAGE_AXES,
        crop_size=IMAGE_CROP, train_split=1.0, num_workers=0,
    )
    with pytest.raises(ValueError, match="no validation images"):
        dm.setup("fit")


def test_movie_item_draws_from_that_movie(image_dirs):
    ds = prepared_image_dataset(image_dirs)
    for movie_idx in range(ds.n_movies):
        assert ds.movie_item(movie_idx)["movie_idx"].item() == movie_idx


# ---------------------------------------------------------------- in-memory data


def draws(load, n_draws=4):
    """`load()` for each of `n_draws` random seeds."""
    out = []
    for seed in range(n_draws):
        random.seed(seed)
        out.append(load())
    return out


@pytest.mark.parametrize("compression", [None, "zlib"])
def test_preloaded_image_crops_match_disk(tmp_path, compression):
    """Includes an image smaller than the crop, so padding, and compressed files, which can't be memory mapped."""
    d = tmp_path / "session"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i, shape in enumerate(IMAGE_SHAPES):
        tif.imwrite(d / f"{i}.tif", rng.integers(0, 1000, size=shape, dtype=np.uint16), compression=compression)
    source = ImageDirectory(d, IMAGE_AXES, n_dimensions=2, fill_value=-1.0)
    load_all = lambda: [source.load(i, IMAGE_CROP) for i in range(len(source))] + [source.load(0, None)]
    from_disk = draws(load_all)
    assert source.arrays is None
    source.preload()
    assert len(source.arrays) == len(IMAGE_SHAPES)
    for disk, memory in zip(from_disk, draws(load_all)):
        for a, b in zip(disk, memory):
            assert a.dtype == b.dtype == np.float32
            assert np.array_equal(a, b)


def test_preloaded_tseries_windows_match_disk(tseries_dirs):
    """The first movie has motion correction shifts that move windows out of the frame."""
    loader = TseriesLoader(tseries_dirs[0], n_frames=N_FRAMES_PER_SAMPLE, fill_value=-1.0)
    load = lambda: [loader(CROP), loader(None), loader.load_window(0, (0, 0, 0), CROP)]
    from_disk = draws(load)
    loader.preload()
    for disk, memory in zip(from_disk, draws(load)):
        for a, b in zip(disk, memory):
            assert np.array_equal(a, b)


def test_datamodule_in_memory(image_dirs, tseries_dirs):
    image_dm = lambda **kwargs: DataModule(
        train_data_directories=image_dirs, n_dimensions=2, axes=IMAGE_AXES, crop_size=IMAGE_CROP,
        train_split=0.5, num_workers=0, **kwargs,
    )
    dm = image_dm()
    dm.setup("fit")
    assert all(s.arrays is None for s in dm.train_set.sources)

    dm = image_dm(in_memory=True)
    dm.setup("fit")
    # Training and validation images split from the same directories share their sources
    assert dm.val_set.sources == dm.train_set.sources
    assert all(s.arrays is not None for s in dm.train_set.sources)
    assert next(iter(dm.train_dataloader()))["x"].shape[1:] == (1, *IMAGE_CROP)

    dm = tseries_datamodule(tseries_dirs[:2], tseries_dirs[2:], in_memory=True)
    dm.setup("fit")
    assert all(s.arrays is not None for s in dm.train_set.sources + dm.val_set.sources)
    assert next(iter(dm.train_dataloader()))["x"].shape[1:] == (1, N_FRAMES_PER_SAMPLE, *CROP)


# ---------------------------------------------------------------- train-dir / val-dir


def test_resolve_data_directories(tmp_path):
    for name in ["a/s1", "a/s2", "b/s3"]:
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "a" / "notes.txt").write_text("not a directory")
    a, b = tmp_path / "a", tmp_path / "b"
    assert resolve_data_directories(str(a / "*")) == [a / "s1", a / "s2"]
    assert resolve_data_directories([str(b / "s3"), str(a / "*")]) == [b / "s3", a / "s1", a / "s2"]
    # A path without a pattern is a data directory itself
    assert resolve_data_directories(str(a)) == [a]
    with pytest.raises(AssertionError, match="No directories match"):
        resolve_data_directories(str(tmp_path / "c" / "*"))
    with pytest.raises(AssertionError, match="not a directory"):
        resolve_data_directories(str(tmp_path / "c"))
    with pytest.raises(AssertionError, match="more than once"):
        resolve_data_directories([str(a / "*"), str(a / "s1")])


# ---------------------------------------------------------------- tiling

PATCH = (2, 4, 8, 8)


def test_patchify_round_trip():
    x = torch.randn(1, 5, 6, 19, 23)  # not divisible by the patch size
    patches = utils.patchify([x], patch_size=PATCH)
    assert all(p.shape == (1, *PATCH) for p in patches)
    restored = utils.unpatchify(patches, original_shapes=[x.shape], patch_size=PATCH)[0]
    assert torch.equal(restored, x)


def test_shifted_tiling_blends_back_to_input():
    """Mirrors cosdd.predict_4d with an identity model: blending all 2^n
    shifted tilings must reproduce the input, with positive weight everywhere."""
    x = torch.randn(1, 5, 6, 19, 23)
    patch_weight = utils.triangular_weight_patch(PATCH)[None]
    weighted_sum = torch.zeros_like(x)
    weight_total = torch.zeros_like(x)
    for shift in itertools.product(*[(0, p // 2) for p in PATCH]):
        cropped = x[(slice(None), *[slice(s, None) for s in shift])]
        patches = utils.patchify([cropped], patch_size=PATCH)
        weights = [patch_weight for _ in patches]
        denoised = utils.unpatchify(patches, original_shapes=[cropped.shape], patch_size=PATCH)
        weight = utils.unpatchify(weights, original_shapes=[cropped.shape], patch_size=PATCH)
        denoised = utils.pad_leading_edge(denoised, list(shift), len(PATCH))[0]
        weight = utils.pad_leading_edge(weight, list(shift), len(PATCH))[0]
        weighted_sum += denoised * weight
        weight_total += weight
    assert (weight_total > 0).all()
    assert torch.allclose(weighted_sum / weight_total, x, atol=1e-5)


@pytest.mark.parametrize("n_movies, batch_size, n_grad_batches", [(10, 1, 5), (10, 2, 2), (7, 1, 3), (4, 4, 1)])
def test_no_movie_twice_in_an_optimiser_step(n_movies, batch_size, n_grad_batches):
    rounds = 20
    sampler = MovieRoundsBatchSampler(n_movies, batch_size, n_grad_batches, rounds)
    batches = list(sampler)
    assert len(batches) == len(sampler)
    # Optimiser steps are consecutive groups of n_grad_batches batches (batch_idx restarts each epoch)
    assert len(batches) % n_grad_batches == 0
    steps_per_round = n_movies // (batch_size * n_grad_batches)
    assert len(batches) // n_grad_batches == rounds * steps_per_round
    counts = torch.zeros(n_movies)
    for s in range(0, len(batches), n_grad_batches):
        movies = [m for batch in batches[s : s + n_grad_batches] for m in batch]
        assert len(movies) == len(set(movies)) == batch_size * n_grad_batches
        counts[movies] += 1
    # With leftovers skipped at random, every movie still gets used
    assert (counts > 0).all()


def test_sampler_rejects_steps_larger_than_the_movie_count():
    with pytest.raises(ValueError, match="see a movie twice"):
        MovieRoundsBatchSampler(n_movies=4, batch_size=1, n_grad_batches=5)


def test_train_dataloader_uses_rounds(tseries_dirs):
    dm = tseries_datamodule(tseries_dirs, tseries_dirs[:1], rounds_per_epoch=4, n_grad_batches=1)
    dm.setup("fit")
    batches = list(dm.train_dataloader())
    assert len(batches) == 4 * len(tseries_dirs)
    for r in range(4):
        movies = sorted(int(b["movie_idx"]) for b in batches[r * len(tseries_dirs) : (r + 1) * len(tseries_dirs)])
        assert movies == list(range(len(tseries_dirs)))
