"""Loading training data: crops, global statistics, discretisation bounds, fill values and clipping."""

import math
import random

import numpy as np
import pytest
import tifffile as tif
import torch

from cosdd import utils
from cosdd.data import DataModule, ImageDataset, global_mean_std, global_min_max, resolve_data_directories
from cosdd.images import ImageDirectory

from conftest import IMAGE_AXES, IMAGE_OFFSETS, IMAGE_SHAPES, RANGE

IMAGE_CROP = (16, 16)  # (Y, X)


def all_voxels(directories):
    return np.concatenate([tif.imread(f).ravel() for d in directories for f in sorted(d.glob("*.tif"))])


def datamodule(directories, **kwargs):
    kwargs = dict(dict(n_dimensions=2, axes=IMAGE_AXES, crop_size=IMAGE_CROP, train_split=0.5, num_workers=0), **kwargs)
    return DataModule(train_data_directories=directories, **kwargs)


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


def test_global_statistics_and_bounds(image_dirs):
    sources = [ImageDirectory(d, IMAGE_AXES, n_dimensions=2) for d in image_dirs]
    mean, std = global_mean_std(sources)
    voxels = all_voxels(image_dirs).astype(np.float64)
    assert float(mean) == pytest.approx(voxels.mean(), rel=1e-5)
    assert float(std) == pytest.approx(voxels.std(ddof=1), rel=1e-5)
    data_min, data_max = global_min_max(sources)
    assert (float(data_min), float(data_max)) == (min(IMAGE_OFFSETS), max(IMAGE_OFFSETS) + RANGE)
    # Cached in each directory
    assert all((d / "mean_std.pt").exists() and (d / "raw_min_max.pt").exists() for d in image_dirs)


def test_discrete_needs_integer_data(tmp_path):
    d = tmp_path / "float_session"
    d.mkdir()
    tif.imwrite(d / "image.tif", np.random.default_rng(0).normal(size=(2, 20, 20)).astype(np.float32))
    dm = DataModule([d], n_dimensions=2, axes="SYX", crop_size=IMAGE_CROP, train_split=0.5, discrete=True, num_workers=0)
    with pytest.raises(TypeError, match="integer"):
        dm.setup("fit")
    # Continuous noise models take any data
    dm = DataModule([d], n_dimensions=2, axes="SYX", crop_size=IMAGE_CROP, train_split=0.5, num_workers=0)
    dm.setup("fit")
    assert dm.data_min is None


def test_padding_with_min_stays_within_bounds(image_dirs):
    """The second file's images are smaller than the crop, so are padded, with the data's min."""
    dm = datamodule(image_dirs, discrete=True)
    dm.setup("fit")
    for dataset in (dm.train_set, dm.val_set):
        for idx in range(len(dataset.items)):
            x = dataset[idx]
            assert x.shape == (1, *IMAGE_CROP) and x.dtype == torch.float32
            assert (x >= dm.data_min).all() and (x <= dm.data_max).all()


def test_split_when_no_validation_directories(image_dirs):
    dm = datamodule(image_dirs, batch_size=2)
    dm.setup("fit")
    assert dm.val_set.sources == dm.train_set.sources
    train, val = set(dm.train_set.items), set(dm.val_set.items)
    n_images = sum(s[1] for s in IMAGE_SHAPES)
    assert not train & val
    assert train | val == {(d, s) for d in range(len(image_dirs)) for s in range(n_images)}
    # The split is the same every time
    again = datamodule(image_dirs, batch_size=2)
    again.setup("fit")
    assert again.train_set.items == dm.train_set.items
    # Statistics of all the training directories' images, which both splits are normalised with
    assert torch.equal(dm.data_mean, global_mean_std(dm.train_set.sources)[0])

    batch = next(iter(dm.train_dataloader()))
    assert batch.shape == (2, 1, *IMAGE_CROP)


def test_validation_directories(image_dirs):
    dm = datamodule(image_dirs[:1], val_data_directories=image_dirs[1:], discrete=True)
    dm.setup("fit")
    n_images = sum(s[1] for s in IMAGE_SHAPES)
    assert len(dm.train_set.items) == len(dm.val_set.items) == n_images
    # Bounds and statistics come from the training directories only
    assert (float(dm.data_min), float(dm.data_max)) == (IMAGE_OFFSETS[0], IMAGE_OFFSETS[0] + RANGE)


def test_split_without_validation_images_rejected(image_dirs):
    dm = datamodule(image_dirs, train_split=1.0)
    with pytest.raises(ValueError, match="no validation images"):
        dm.setup("fit")


def test_rounds_per_epoch(image_dirs):
    dm = datamodule(image_dirs)
    dm.setup("fit")
    # By default, as many crops per image as fit in an average image
    spatial_voxels = [np.prod(dm.train_set.sources[d]._spatial_sizes(s)) for d, s in dm.train_set.items]
    expected = max(1, int(np.mean(spatial_voxels) // np.prod(IMAGE_CROP)))
    assert dm.train_set.n_iters == dm.val_set.n_iters == expected
    assert len(dm.train_set) == expected * len(dm.train_set.items)

    dm = datamodule(image_dirs, rounds_per_epoch=3)
    dm.setup("fit")
    assert len(dm.train_set) == 3 * len(dm.train_set.items)


@pytest.mark.parametrize("discrete", [False, True])
def test_clipping_rounds_to_integers(image_dirs, discrete):
    dm = datamodule(image_dirs, clip=True, discrete=discrete)
    dm.setup("fit")
    clip_min, clip_max = dm.train_set.clip
    assert clip_min == math.floor(clip_min) and clip_max == math.ceil(clip_max)
    voxels = all_voxels(image_dirs).astype(np.float64)
    # Estimated from up to 100,000 voxels per file, which is all of them here
    assert clip_min == math.floor(np.percentile(voxels, 1))
    assert clip_max == math.ceil(np.percentile(voxels, 99))
    if discrete:
        assert (float(dm.data_min), float(dm.data_max)) == (clip_min, clip_max)
    for idx in range(len(dm.train_set.items)):
        x = dm.train_set[idx]
        assert (x >= clip_min).all() and (x <= clip_max).all()
        assert torch.equal(x, x.round())


@pytest.mark.parametrize("compression", [None, "zlib"])
def test_preloaded_image_crops_match_disk(tmp_path, compression):
    """Includes an image smaller than the crop, so padding, and compressed files, which can't be memory mapped."""
    d = tmp_path / "session"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i, shape in enumerate(IMAGE_SHAPES):
        tif.imwrite(d / f"{i}.tif", rng.integers(0, 1000, size=shape, dtype=np.uint16), compression=compression)
    source = ImageDirectory(d, IMAGE_AXES, n_dimensions=2, fill_value=-1.0)

    def draws():
        out = []
        for seed in range(4):
            random.seed(seed)
            out.append([source.load(i, IMAGE_CROP) for i in range(len(source))] + [source.load(0, None)])
        return out

    from_disk = draws()
    assert source.arrays is None
    source.preload()
    assert len(source.arrays) == len(IMAGE_SHAPES)
    for disk, memory in zip(from_disk, draws()):
        for a, b in zip(disk, memory):
            assert a.dtype == b.dtype == np.float32
            assert np.array_equal(a, b)


def test_datamodule_in_memory(image_dirs):
    dm = datamodule(image_dirs)
    dm.setup("fit")
    assert all(s.arrays is None for s in dm.train_set.sources)

    dm = datamodule(image_dirs, in_memory=True)
    dm.setup("fit")
    assert all(s.arrays is not None for s in dm.train_set.sources)
    assert next(iter(dm.train_dataloader())).shape[1:] == (1, *IMAGE_CROP)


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


def test_old_training_data_options_rejected():
    with pytest.raises(ValueError, match="train-dir"):
        utils.get_defaults({"data": {"paths": "data", "patterns": "*.tif"}})


def test_find_data_files_keeps_relative_paths(tmp_path):
    for name in ["a.tif", "sub/b.tif", "sub/c.txt"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    files, names = utils.find_data_files(str(tmp_path), ["*.tif", "*/*.tif"])
    assert [str(n) for n in names] == ["a.tif", "sub/b.tif"]
    assert files == [tmp_path / "a.tif", tmp_path / "sub" / "b.tif"]
