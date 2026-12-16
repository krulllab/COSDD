import numpy as np
import pytest
import torch

from cosdd import prediction
from cosdd import utils


class IdentityHub:
    """Stands in for a trained Hub whose network returns its input unchanged. As Hub, its
    `predict_step` normalises its input and maps the prediction back to raw intensities."""

    data_mean, data_std = 1000.0, 50.0

    def to(self, device):
        return self

    def eval(self):
        return self

    def predict_step(self, batch, batch_idx):
        x = (batch - self.data_mean) / self.data_std
        return x.float() * self.data_std + self.data_mean


class IdentityPredictor:
    """Stands in for a pl.Trainer."""

    def predict(self, hub, loader):
        return [hub.predict_step(batch, i) for i, batch in enumerate(loader)]


@pytest.mark.parametrize(
    "axes, shape, n_dimensions, patch_size",
    [
        ("SX", (3, 50), 1, [16]),
        ("SYX", (2, 37, 40), 2, [8, 16]),
        ("SYX", (2, 10, 33), 2, [8, 8]),
        # Y is smaller than the patch, so its tiles span the whole of Y
        ("SYX", (2, 5, 33), 2, [8, 8]),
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
    denoised = prediction.predict_tiled(cfg, low_snr, original_sizes, IdentityHub(), torch.device("cpu"))

    assert len(denoised) == len(images)
    for d, image in zip(denoised, images):
        assert d.shape == image.shape
        np.testing.assert_allclose(d, image, rtol=1e-5)


def test_tiles_overlap_by_half_and_stay_inside():
    assert prediction.tile_starts(37, 8, 4) == [0, 4, 8, 12, 16, 20, 24, 28, 29]
    assert prediction.tile_starts(8, 8, 4) == [0]


def test_predict_tiled_rejects_odd_patch_size():
    cfg = utils.get_defaults(
        {"data": {"axes": "SYX", "number-dimensions": 2, "patch-size": [8, 7]}},
        predict=True,
    )
    low_snr = [torch.zeros(1, 16, 16)]
    with pytest.raises(AssertionError, match="even"):
        prediction.predict_tiled(cfg, low_snr, [np.array((1, 16, 16))], IdentityHub(), torch.device("cpu"))


def test_clip_outliers_rounds_to_integers():
    low_snr = [torch.from_numpy(np.random.default_rng(0).poisson(30, size=(1, 50, 50)).astype(np.uint16))]
    clipped = prediction.clip_outliers(low_snr)[0]
    assert clipped.dtype == torch.float32
    assert torch.equal(clipped, clipped.round())
    assert clipped.min() == np.floor(np.percentile(low_snr[0].numpy(), 1))
    assert clipped.max() == np.ceil(np.percentile(low_snr[0].numpy(), 99))


@pytest.mark.parametrize("patch_size", [None, [8, 8]])
def test_main_denoises_each_file(tmp_path, monkeypatch, patch_size):
    """cosdd-predict loads and saves one file at a time, keeping each file's path relative to the
    prediction directories' common parent, and its shape."""
    import sys
    import tifffile
    import yaml

    rng = np.random.default_rng(0)
    data_dir = tmp_path / "data"
    images = {
        # Directories with the same name, from different sessions, are kept apart
        "s1/raw/a.tif": rng.normal(1000, 50, size=(2, 20, 24)),
        "s2/raw/a.tif": rng.normal(1000, 50, size=(1, 16, 16)),
        "s2/raw/b.tiff": rng.normal(1000, 50, size=(3, 17, 30)),
    }
    for name, image in images.items():
        (data_dir / name).parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(data_dir / name, image.astype(np.float32), photometric="minisblack")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "checkpoints" / "model").mkdir(parents=True)
    (tmp_path / "checkpoints" / "model" / "training-config.yaml").write_text("{}")
    config = {
        "model-name": "model",
        "data": {
            "predict-dir": str(data_dir / "*" / "raw"), "save-path": str(tmp_path / "out"),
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


def test_predict_config_rejects_paths():
    """Prediction data are given by `predict-dir`, as in training."""
    with pytest.raises(ValueError, match="paths"):
        utils.get_defaults({"model-name": "model", "data": {"paths": "data/test"}}, predict=True)
