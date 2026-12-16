"""Supervised baseline: paired noisy/ground truth loading, the model, training and prediction."""

import math

import numpy as np
import pytest
import tifffile as tif
import torch
import yaml

from cosdd import utils
from cosdd.data import PairedDataModule, PairedImageDataset, global_mean_std
from cosdd.images import ImageDirectory
from cosdd.networks.get_models import get_models, get_supervised_model
from cosdd.networks.supervised import SupervisedDenoiser

from conftest import IMAGE_AXES, IMAGE_OFFSETS, make_image_dir, tiny_config

CROP = (16, 16)  # (Y, X); the second file of each session is smaller, so is padded
GAIN, OFFSET = 2.0, 7.0  # ground truth = GAIN * noisy + OFFSET
MODEL_NAME = "supervised-tiny"


def make_gt_dir(noisy_dir, gt_parent, transform=lambda image: GAIN * image + OFFSET):
    """Writes a ground truth directory mirroring `noisy_dir`, of `transform`ed copies of its files."""
    gt_dir = gt_parent / noisy_dir.name
    gt_dir.mkdir(parents=True)
    for file in sorted(noisy_dir.glob("*.tif")):
        image = tif.imread(file).astype(np.float32)
        tif.imwrite(gt_dir / file.name, transform(image), photometric="minisblack")
    return gt_dir


@pytest.fixture
def paired_dirs(tmp_path):
    noisy = [make_image_dir(tmp_path / "noisy" / f"session_{i}", o, seed=10 + i) for i, o in enumerate(IMAGE_OFFSETS)]
    gt = [make_gt_dir(d, tmp_path / "gt") for d in noisy]
    return noisy, gt


def paired_dataset(noisy, gt):
    sources = lambda dirs: [ImageDirectory(d, IMAGE_AXES, n_dimensions=2) for d in dirs]
    return PairedImageDataset(noisy, sources(noisy), gt, sources(gt), crop_size=CROP)


def all_voxels(directories):
    return np.concatenate([tif.imread(f).ravel() for d in directories for f in sorted(d.glob("*.tif"))])


def test_noisy_and_ground_truth_crops_align(paired_dirs):
    ds = paired_dataset(*paired_dirs)
    n_padded = 0
    for _ in range(5):
        for idx in range(len(ds)):
            item = ds[idx]
            assert item["x"].shape == item["y"].shape == (1, *CROP)
            # Raw intensities; the model normalises them
            x, y = item["x"].double(), item["y"].double()
            # Padding is filled with 0 in both, so compare only the images' voxels
            image = x.abs() > 1
            n_padded += int((~image).sum())
            torch.testing.assert_close(y[image], GAIN * x[image] + OFFSET, rtol=1e-4, atol=1e-2)
    assert n_padded > 0


def test_ground_truth_has_its_own_statistics(paired_dirs):
    noisy, gt = paired_dirs
    dm = PairedDataModule(noisy, gt, n_dimensions=2, axes=IMAGE_AXES, crop_size=CROP, num_workers=0, train_split=0.5)
    dm.setup("fit")
    gt_voxels = all_voxels(gt).astype(np.float64)
    assert float(dm.gt_mean) == pytest.approx(gt_voxels.mean(), rel=1e-5)
    assert float(dm.gt_std) == pytest.approx(gt_voxels.std(ddof=1), rel=1e-5)
    noisy_voxels = all_voxels(noisy).astype(np.float64)
    assert float(dm.data_mean) == pytest.approx(noisy_voxels.mean(), rel=1e-5)
    assert float(dm.data_std) == pytest.approx(noisy_voxels.std(ddof=1), rel=1e-5)


def test_mismatched_ground_truth_files_raise(paired_dirs, tmp_path):
    noisy, gt = paired_dirs
    # A ground truth file named differently
    renamed = make_gt_dir(noisy[0], tmp_path / "renamed")
    sorted(renamed.glob("*.tif"))[0].rename(renamed / "other.tif")
    with pytest.raises(AssertionError, match="differ"):
        paired_dataset([noisy[0]], [renamed])
    # A ground truth file cropped to a different shape
    cropped = make_gt_dir(noisy[0], tmp_path / "cropped", transform=lambda image: image[:-1])
    with pytest.raises(AssertionError, match="Shapes"):
        paired_dataset([noisy[0]], [cropped])
    # Directories paired out of order
    with pytest.raises(AssertionError, match="paired with"):
        paired_dataset(noisy, gt[::-1])


@pytest.mark.parametrize("held_out", [False, True])
@pytest.mark.parametrize("in_memory", [False, True])
def test_datamodule_validation_uses_training_statistics(paired_dirs, held_out, in_memory):
    noisy, gt = paired_dirs
    if held_out:
        kwargs = dict(val_data_directories=noisy[1:], val_gt_directories=gt[1:])
        noisy, gt = noisy[:1], gt[:1]
    else:
        kwargs = dict(train_split=0.5)
    dm = PairedDataModule(
        noisy, gt, n_dimensions=2, axes=IMAGE_AXES, crop_size=CROP, batch_size=2, num_workers=0,
        in_memory=in_memory, **kwargs
    )
    dm.setup("fit")
    sources = dm.train_set.sources + dm.train_set.gt_sources + dm.val_set.sources + dm.val_set.gt_sources
    assert all((s.arrays is not None) == in_memory for s in sources)
    # Statistics of the training pairs only, which the model normalises both splits with
    assert torch.equal(dm.data_mean, global_mean_std(noisy, dm.train_set.sources)[0])
    assert torch.equal(dm.gt_mean, global_mean_std(gt, dm.train_set.gt_sources)[0])
    if not held_out:
        # Training and validation images come from the same sessions without overlapping
        assert not set(dm.train_set.items) & set(dm.val_set.items)
    batch = next(iter(dm.train_dataloader()))
    assert batch["x"].shape == batch["y"].shape == (2, 1, *CROP)


def test_model_normalises_inputs_and_ground_truth_separately():
    model = SupervisedDenoiser(get_supervised_model(tiny_config(CROP), n_channels=1), checkpointed=False)
    x, y = torch.randn(2, 1, *CROP), torch.randn(2, 1, *CROP)
    with pytest.raises(AssertionError, match="no normalisation statistics"):
        model.on_after_batch_transfer(x, 0)
    for name, value in dict(data_mean=100.0, data_std=10.0, gt_mean=300.0, gt_std=20.0).items():
        getattr(model, name).fill_(value)
    batch = model.on_after_batch_transfer({"x": 100.0 + 10.0 * x, "y": 300.0 + 20.0 * y}, 0)
    torch.testing.assert_close(batch["x"], x)
    torch.testing.assert_close(batch["y"], y)
    torch.testing.assert_close(model.on_after_batch_transfer(100.0 + 10.0 * x, 0), x)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model.predict_step(x, 0), model.denoiser(x) * 20.0 + 300.0)


def test_validation_ground_truth_required_with_validation_directories(paired_dirs):
    noisy, gt = paired_dirs
    with pytest.raises(AssertionError, match="val-gt-dir"):
        PairedDataModule(noisy, gt, val_data_directories=noisy, n_dimensions=2, axes=IMAGE_AXES,
                         crop_size=CROP, num_workers=0)


@pytest.mark.parametrize("crop", [(32,), (16, 16), (4, 8, 8)])
def test_supervised_unet_matches_direct_denoiser(crop):
    cfg = tiny_config(crop)
    direct_denoiser = get_models(cfg, n_channels=2)[3]
    unet = get_supervised_model(cfg, n_channels=2)
    assert unet.loss_fn == "MSE"
    assert [(n, p.shape) for n, p in unet.named_parameters()] == [
        (n, p.shape) for n, p in direct_denoiser.named_parameters()
    ]


def tiny_supervised_config():
    cfg = tiny_config(CROP, precision="32")
    cfg["model-name"] = MODEL_NAME
    cfg["data"]["axes"] = IMAGE_AXES
    cfg["train-parameters"].update({"lr-warmup-steps": 100, "learning-rate": 0.01})
    return cfg


def test_training_and_prediction_in_ground_truth_units(paired_dirs, tmp_path, monkeypatch):
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import TensorBoardLogger
    from cosdd import predict as prediction

    monkeypatch.chdir(tmp_path)
    noisy, gt = paired_dirs
    cfg = tiny_supervised_config()
    dm = PairedDataModule(noisy, gt, n_dimensions=2, axes=IMAGE_AXES, crop_size=CROP, batch_size=2,
                          num_workers=0, train_split=0.5)
    dm.setup("fit")
    torch.manual_seed(0)
    model = SupervisedDenoiser(
        get_supervised_model(cfg, dm.n_channels), checkpointed=False,
        lr_warmup_steps=cfg["train-parameters"]["lr-warmup-steps"], lr=cfg["train-parameters"]["learning-rate"],
    )
    checkpoint_path = tmp_path / "checkpoints" / MODEL_NAME
    trainer = pl.Trainer(
        logger=TensorBoardLogger(checkpoint_path), accelerator="cpu", max_epochs=2,
        enable_checkpointing=False, enable_progress_bar=False,
    )
    trainer.fit(model, datamodule=dm)
    for key in ("mse/train", "mse/val"):
        assert math.isfinite(float(trainer.callback_metrics[key])), key
    assert model.gt_mean.item() == pytest.approx(float(dm.gt_mean))
    assert model.data_std.item() == pytest.approx(float(dm.data_std))
    # Still warming up: the learning rate has ramped linearly with the optimiser steps
    assert trainer.global_step > 0 and model.in_lr_warmup()
    lr = trainer.optimizers[0].param_groups[0]["lr"]
    assert lr == pytest.approx(0.01 * trainer.global_step / 100)

    trainer.save_checkpoint(checkpoint_path / "final_model.ckpt", weights_only=True)
    with open(checkpoint_path / "training-config.yaml", "w") as f:
        yaml.dump(dict(cfg, supervised=True), f, default_flow_style=False)

    # Prediction as cosdd-predict does it, on the CPU
    cpu_trainer = pl.Trainer
    monkeypatch.setattr(
        prediction.pl, "Trainer",
        lambda **kwargs: cpu_trainer(**dict(kwargs, accelerator="cpu", devices=1)),
    )
    predict_cfg = utils.get_defaults(
        {
            "model-name": MODEL_NAME,
            "use-direct-denoiser": False,  # ignored for supervised models
            "data": {"paths": str(noisy[0]), "patterns": "image_000.tif", "axes": IMAGE_AXES, "number-dimensions": 2},
            "memory": {"precision": "32", "gpu": [0]},
        },
        predict=True,
    )
    with open(checkpoint_path / "training-config.yaml") as f:
        train_cfg = yaml.load(f, Loader=yaml.FullLoader)
    low_snr, original_sizes, _ = prediction.load_predict_data(predict_cfg)
    loaded, predictor = prediction.load_predict_model(predict_cfg, train_cfg, low_snr[0].shape[0])
    assert isinstance(loaded, SupervisedDenoiser)
    assert loaded.gt_std.item() == pytest.approx(model.gt_std.item())
    denoised = prediction.predict(predict_cfg, low_snr, original_sizes, loaded, predictor)[0]

    image = tif.imread(noisy[0] / "image_000.tif")
    assert denoised.shape == image.shape
    assert np.isfinite(denoised).all()
    # A barely trained model won't denoise, but its output must be in ground truth units,
    # about GAIN times the input's, not the input's or normalised units
    gt_mean, gt_std = loaded.gt_mean.item(), loaded.gt_std.item()
    assert abs(denoised.mean() - (GAIN * image.mean() + OFFSET)) < 3 * gt_std
    assert abs(denoised.mean() - image.mean()) > 2 * gt_std
