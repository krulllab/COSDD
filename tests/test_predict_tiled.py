import numpy as np
import pytest
import torch

from cosdd import predict as prediction
from cosdd import utils


class IdentityHub:
    """Stands in for a trained Hub whose network returns its input unchanged. As Hub, it
    normalises batches in `on_after_batch_transfer` and maps predictions back to raw
    intensities in `predict_step`, so the output is the input only if both are applied."""

    data_mean, data_std = 1000.0, 50.0

    def to(self, device):
        return self

    def eval(self):
        return self

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return (batch - self.data_mean) / self.data_std

    def predict_step(self, batch, batch_idx):
        return batch.float() * self.data_std + self.data_mean


class IdentityPredictor:
    """Stands in for a pl.Trainer, which normalises each batch with the model's hook before predicting."""

    def predict(self, hub, loader):
        return [hub.predict_step(hub.on_after_batch_transfer(batch, 0), i) for i, batch in enumerate(loader)]


@pytest.mark.parametrize(
    "axes, shape, n_dimensions, patch_size",
    [
        ("SX", (3, 50), 1, [16]),
        ("SYX", (2, 37, 40), 2, [8, 16]),
        # Y is smaller than 1.5 patches, so it is padded and cropped back
        ("SYX", (2, 10, 33), 2, [8, 8]),
        ("SCYX", (2, 3, 21, 18), 2, [8, 8]),
        ("ZYX", (13, 20, 27), 3, [8, 8, 8]),
    ],
)
def test_predict_tiled_identity(axes, shape, n_dimensions, patch_size):
    """With a model that returns its input, the blended output must be the input."""
    rng = np.random.default_rng(0)
    images = [rng.normal(1000, 50, size=shape).astype(np.float32) for _ in range(2)]
    original_sizes = [np.array(i.shape) for i in images]
    low_snr = utils.axes_to_SCZYX([i.copy() for i in images], axes, n_dimensions)

    cfg = utils.get_defaults(
        {"data": {"axes": axes, "number-dimensions": n_dimensions, "patch-size": patch_size}},
        predict=True,
    )
    cfg["use-direct-denoiser"] = True
    hub = IdentityHub()
    denoised = prediction.predict_tiled(cfg, low_snr, original_sizes, hub, torch.device("cpu"))

    assert cfg["data"]["crop-leading-edge"] is None
    assert len(denoised) == len(images)
    for d, image in zip(denoised, images):
        assert d.shape == image.shape
        np.testing.assert_allclose(d, image, rtol=1e-5)


def test_predict_tiled_rejects_odd_patch_size():
    cfg = utils.get_defaults(
        {"data": {"axes": "SYX", "number-dimensions": 2, "patch-size": [8, 7]}},
        predict=True,
    )
    low_snr = [torch.zeros(1, 16, 16)]
    with pytest.raises(AssertionError, match="even"):
        prediction.predict_tiled(cfg, low_snr, [np.array((1, 16, 16))], IdentityHub(), torch.device("cpu"))


@pytest.mark.parametrize("patch_size", [None, [8, 8]])
def test_main_denoises_each_file(tmp_path, monkeypatch, patch_size):
    """cosdd-predict loads and saves one file at a time, keeping each file's relative path and shape."""
    import sys
    import tifffile
    import yaml

    rng = np.random.default_rng(0)
    data_dir = tmp_path / "data"
    images = {
        "a.tif": rng.normal(1000, 50, size=(2, 20, 24)),
        "sub/b.tif": rng.normal(1000, 50, size=(3, 17, 30)),
    }
    for name, image in images.items():
        (data_dir / name).parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(data_dir / name, image.astype(np.float32))

    monkeypatch.chdir(tmp_path)
    (tmp_path / "checkpoints" / "model").mkdir(parents=True)
    (tmp_path / "checkpoints" / "model" / "training-config.yaml").write_text("{}")
    config = {
        "model-name": "model",
        "data": {
            "paths": str(data_dir), "patterns": ["*.tif", "*/*.tif"], "save-path": str(tmp_path / "out"),
            "axes": "SYX", "number-dimensions": 2, "patch-size": patch_size,
        },
    }
    (tmp_path / "predict.yaml").write_text(yaml.dump(config))

    loaded = []
    monkeypatch.setattr(prediction.torch.cuda, "is_available", lambda: True)
    # Tiled prediction runs on the configured GPU; run it on the CPU here
    cpu = torch.device("cpu")
    monkeypatch.setattr(prediction.torch, "device", lambda name: cpu)
    monkeypatch.setattr(
        prediction, "load_predict_model",
        lambda cfg, train_cfg, n_channels: loaded.append(n_channels) or (IdentityHub(), IdentityPredictor()),
    )
    monkeypatch.setattr(sys, "argv", ["cosdd-predict", "predict.yaml"])
    prediction.main()

    assert loaded == [1], "the model is loaded once and reused for every file"
    (save_path,) = (tmp_path / "out").glob("denoised-*")
    for name, image in images.items():
        denoised = tifffile.imread(save_path / name)
        assert denoised.shape == image.shape
        np.testing.assert_allclose(denoised, image, rtol=1e-5)


@pytest.mark.parametrize("four_d", [False, True])
def test_recompute_mean_std_from_directories(image_dirs, tseries_dirs, four_d):
    """`normalisation-dirs` replaces the checkpoint's statistics with those of the given directories."""
    import tifffile as tif
    from types import SimpleNamespace

    from conftest import IMAGE_AXES

    dirs = tseries_dirs if four_d else image_dirs
    train_cfg = {"data": {"number-dimensions": 4, "axes": None} if four_d else {"number-dimensions": 2, "axes": IMAGE_AXES}}
    hub = SimpleNamespace(data_mean=torch.tensor(float("nan")), data_std=torch.tensor(float("nan")))
    # A glob, as for `train-dir`
    prediction.recompute_mean_std(hub, str(dirs[0].parent / ("movie_*" if four_d else "session_*")), train_cfg)
    voxels = np.concatenate([tif.imread(f).ravel() for d in dirs for f in sorted(d.glob("*.tif"))]).astype(np.float64)
    assert hub.data_mean.item() == pytest.approx(voxels.mean(), rel=1e-5)
    assert hub.data_std.item() == pytest.approx(voxels.std(ddof=1), rel=1e-5)
