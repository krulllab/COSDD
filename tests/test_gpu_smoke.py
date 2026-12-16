"""Tier 2: short GPU runs of the real training and prediction code on synthetic 4D movies.

These check plumbing, not denoising quality: that training runs under bf16 with
checkpointing, that the checkpoint carries what prediction needs, and that
prediction returns data in the input's intensity units.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile as tif
import torch
import yaml

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]

from cosdd import utils
from cosdd.data import DataModule
from cosdd.networks.get_models import get_models
from cosdd.networks.hub import Hub
from cosdd.networks.utils import BatchRenorm
from cosdd.networks.probability_density_functions import DiscreteLogistic
from cosdd.networks.noise_params import INIT_LOG_SLOPE, INIT_INTERCEPT

from conftest import IMAGE_AXES, OFFSETS, tiny_config

CROP = (2, 4, 8, 8)  # (T, Z, Y, X)
EPOCHS = 2
# The gain test trains longer so the noise parameters have time to converge.
# At 60 epochs (240 steps) the fitted ratios were 1.79 (true 3) and 1.27 (true 2).
GAIN_EPOCHS = 300
MODEL_NAME = "gpu-smoke"


def train_tiny(train_dirs, val_dirs, crop, epochs, checkpoint_path, axes=None):
    """Trains a tiny model the way cosdd.train does."""
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import TensorBoardLogger

    cfg = tiny_config(crop, checkpointed=True, precision="bf16-mixed")
    cfg["model-name"] = MODEL_NAME
    datamodule = DataModule(
        train_data_directories=train_dirs, val_data_directories=val_dirs,
        n_dimensions=len(crop), axes=axes, crop_size=crop, batch_size=1,
        discrete=True, num_workers=0,
    )
    datamodule.setup("fit")
    torch.manual_seed(0)
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=datamodule.n_channels)
    hub = Hub(
        vae=lvae, ar_decoder=ar_decoder, s_decoder=s_decoder, direct_denoiser=direct_denoiser,
        n_grad_batches=1, free_bits=0.5, checkpointed=True,
        n_train_movies=datamodule.train_set.n_movies, n_val_movies=datamodule.val_set.n_movies,
        fit_val_noise_params=not datamodule.val_shares_train_noise_params,
        noise_fit_steps=cfg["train-parameters"]["noise-fit-steps"],
        noise_params_lr=cfg["train-parameters"]["noise-params-lr"],
        embedding_l2=cfg["train-parameters"]["movie-embedding-l2"],
    )
    trainer = pl.Trainer(
        logger=TensorBoardLogger(checkpoint_path), accelerator="gpu", devices=1,
        max_epochs=epochs, precision="bf16-mixed", enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(hub, datamodule=datamodule)
    return cfg, hub, trainer, datamodule


@pytest.fixture
def trained(tseries_dirs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_dirs, val_dirs = tseries_dirs[:2], tseries_dirs[2:]
    checkpoint_path = tmp_path / "checkpoints" / MODEL_NAME
    cfg, hub, trainer, datamodule = train_tiny(train_dirs, val_dirs, CROP, EPOCHS, checkpoint_path)
    trainer.save_checkpoint(checkpoint_path / "final_model.ckpt", weights_only=True)
    with open(checkpoint_path / "training-config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return SimpleNamespace(cfg=cfg, hub=hub, trainer=trainer, datamodule=datamodule, train_dirs=train_dirs)


def test_training_runs(trained):
    metrics = trained.trainer.callback_metrics
    for key in ("elbo/val", "nll/val", "kl_div/val", "sd_loss/val", "logscale/val", "dd_loss/val"):
        assert math.isfinite(float(metrics[key])), key

    assert trained.hub.data_mean.item() == pytest.approx(float(trained.datamodule.data_mean))
    assert trained.hub.data_std.item() == pytest.approx(float(trained.datamodule.data_std))

    # One running-statistics update per training step despite checkpointing, and
    # none from fitting the validation movies' noise parameters
    steps = EPOCHS * len(trained.train_dirs)
    norms = [m for m in trained.hub.modules() if isinstance(m, BatchRenorm)]
    assert norms and all(m.num_batches_tracked == steps for m in norms)

    # Validation movies' noise parameters were fitted
    assert trained.hub.val_codes_started
    val_sd_table = trained.hub.val_sd_noise_params
    assert (val_sd_table.log_slope != INIT_LOG_SLOPE).any() or (val_sd_table.intercept != INIT_INTERCEPT).any()


def test_2d_training_with_split_sessions(image_dirs, tmp_path, monkeypatch):
    """1-3D sessions without validation directories: validation images come from the
    training sessions and are evaluated with their noise parameters, so nothing is fitted."""
    monkeypatch.chdir(tmp_path)
    crop = (16, 16)
    _, hub, trainer, datamodule = train_tiny(
        image_dirs, None, crop, EPOCHS, tmp_path / "checkpoints" / MODEL_NAME, axes=IMAGE_AXES
    )
    assert datamodule.val_shares_train_noise_params and not hub.fit_val_noise_params
    metrics = trainer.callback_metrics
    for key in ("elbo/val", "nll/val", "sd_loss/val", "dd_loss/val"):
        assert math.isfinite(float(metrics[key])), key
    assert not hub.val_codes_started
    # Validation's tables were never touched
    assert (hub.val_sd_noise_params.log_slope == INIT_LOG_SLOPE).all()


def make_gain_dir(path, gain, offset, seed, frame_shape=(4, 32, 128), n_frames=8):
    """Frames of Poisson photon counts from a shared kind of signal, recorded with
    the given detector gain and offset, plus unit Gaussian read noise."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    z, y, x = np.meshgrid(*[np.arange(s) for s in frame_shape], indexing="ij")
    for t in range(n_frames):
        phase_y, phase_x = rng.uniform(0, 2 * np.pi, 2)
        photons_mean = 5 + 25 * (0.5 + 0.5 * np.sin(y / 3 + phase_y) * np.cos(x / 4 + phase_x))
        photons = rng.poisson(photons_mean)
        frame = np.rint(gain * photons + offset + rng.normal(0, 1, frame_shape))
        tif.imwrite(path / f"frame_{t:03d}.tif", frame.astype(np.uint16))
        np.save(path / f"frame_{t:03d}_motion_correction.npy", np.zeros(2))
    return path


@pytest.mark.slow
def test_fitted_gains_ordered_like_true_gains(tmp_path, monkeypatch):
    """Movies of the same kind of scene, recorded with different detector gains.

    The signal decoder's variance slopes should order the movies like their
    gains; the ratios are printed to judge how closely they match. The AR
    decoder's codes have no prescribed meaning, so only their distances are
    printed.

    Needs a model that denoises: the slopes are fitted to the signal decoder's
    residuals, which include the denoising error (lab notebook, 24th Sept).
    """
    monkeypatch.chdir(tmp_path)
    gains = [1.0, 1.0, 3.0, 3.0]
    train_dirs = [
        make_gain_dir(tmp_path / f"train_{i}", gain, offset, seed=i)
        for i, (gain, offset) in enumerate(zip(gains, [100, 200, 100, 200]))
    ]
    val_dirs = [make_gain_dir(tmp_path / "val_0", 2.0, 150, seed=10)]
    # Rows (64) longer than the AR decoder's receptive field (40), as in real
    # training; otherwise it sees whole rows and needs the latent less
    crop = (2, 4, 16, 64)
    _, hub, trainer, _ = train_tiny(train_dirs, val_dirs, crop, GAIN_EPOCHS, tmp_path / "checkpoints" / MODEL_NAME)

    # Free bits are off after epoch 20, so this is the real KL
    kl = float(trainer.callback_metrics["kl_div/val"])
    print(f"Final KL per pixel: {kl:.4f}")
    assert kl > 1e-3, "the latent collapsed, so the fitted gains mean nothing"

    # The AR decoder's codes have no prescribed meaning, so they are only printed:
    # movies with the same gain should sit closer together than movies with different gains
    codes = hub.noise_params.weight.detach().float().cpu()
    val_code = hub.val_noise_params.weight.detach().float().cpu()[0]
    same_gain = (torch.dist(codes[0], codes[1]) + torch.dist(codes[2], codes[3])) / 2
    different_gain = torch.cdist(codes[:2], codes[2:]).mean()
    print(f"AR decoder codes: mean distance between same-gain movies {same_gain:.3f}, "
          f"between different-gain movies {different_gain:.3f}; held-out (gain 2) distance to "
          f"gain-1 movies {torch.cdist(val_code[None], codes[:2]).mean():.3f}, "
          f"to gain-3 movies {torch.cdist(val_code[None], codes[2:]).mean():.3f}")

    # With variance = gain * (signal - offset) + read noise, the slope ratios equal the gain ratios
    log_slope = hub.sd_noise_params.log_slope.detach().cpu()
    val_log_slope = hub.val_sd_noise_params.log_slope.detach().cpu()[0]
    low, high = log_slope[:2].mean(), log_slope[2:].mean()
    print(f"Signal decoder slope ratios: high/low {torch.exp(high - low):.2f} (true 3), "
          f"val/low {torch.exp(val_log_slope - low):.2f} (true 2)")
    assert high > low
    assert low < val_log_slope < high


CLIP_GAIN, CLIP_OFFSET, CLIP_MAX = 3.0, 100, 215
BRIGHT_PHOTONS = 40  # Blob interiors: true intensity 3 * 40 + 100 = 220, above the clip


def make_clipped_dir(path, seed, frame_shape=(4, 32, 128), n_frames=8):
    """Frames with bright blobs whose true intensity is above the saturation
    level, so most of their pixels are clipped. The true (noise-free, unclipped)
    intensity of each frame is saved next to it."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    _, y, x = np.meshgrid(*[np.arange(s) for s in frame_shape], indexing="ij")
    for t in range(n_frames):
        blobs = np.zeros(frame_shape)
        for _ in range(3):
            cy, cx = rng.uniform(0, frame_shape[1]), rng.uniform(0, frame_shape[2])
            r = np.hypot(y - cy, x - cx)
            blobs = np.maximum(blobs, np.clip((9 - r) / 2, 0, 1))  # plateau of radius ~8, soft edge
        photons_mean = 8 + (BRIGHT_PHOTONS - 8) * blobs
        truth = CLIP_GAIN * photons_mean + CLIP_OFFSET
        frame = np.rint(CLIP_GAIN * rng.poisson(photons_mean) + CLIP_OFFSET + rng.normal(0, 1, frame_shape))
        frame = np.minimum(frame, CLIP_MAX)
        tif.imwrite(path / f"frame_{t:03d}.tif", frame.astype(np.uint16))
        np.save(path / f"frame_{t:03d}_motion_correction.npy", np.zeros(2))
        np.save(path / f"frame_{t:03d}_truth.npy", truth)
    return path


@torch.no_grad()
def denoise_windows(hub, loader, truth, crop, n_samples=10):
    """Denoises every crop-sized window of a movie, returning raw data, truth and
    denoised arrays for the pixels covered, all in raw intensity units."""
    hub.eval()
    mean, std = hub.data_mean.item(), hub.data_std.item()
    n_frames, _, size_y, size_x = truth.shape
    raws, truths, denoised = [], [], []
    for t0 in range(0, n_frames - crop[0] + 1, crop[0]):
        for y0 in range(0, size_y - crop[2] + 1, crop[2]):
            for x0 in range(0, size_x - crop[3] + 1, crop[3]):
                raw = loader.load_window(t0, (0, y0, x0), crop[1:])
                x = torch.from_numpy((raw - mean) / std)[None, None].float().to(hub.device)
                s_hat = torch.stack([hub.s_decoder(hub.vae(x)["s_code"]) for _ in range(n_samples)]).mean(0)
                raws.append(raw)
                truths.append(truth[t0 : t0 + crop[0], :, y0 : y0 + crop[2], x0 : x0 + crop[3]])
                denoised.append(s_hat[0, 0].float().cpu().numpy() * std + mean)
    return np.stack(raws), np.stack(truths), np.stack(denoised)


@pytest.mark.slow
def test_location_unbiased_where_clipped(tmp_path, monkeypatch):
    """Where the signal is near or above the saturation level, the mean of the
    clipped data underestimates it: that's what an MSE signal decoder would learn.
    The discretised signal decoder predicts the location instead, which should be
    less biased. The biases are printed."""
    monkeypatch.chdir(tmp_path)
    train_dirs = [make_clipped_dir(tmp_path / f"train_{i}", seed=i) for i in range(2)]
    val_dirs = [make_clipped_dir(tmp_path / "val_0", seed=10)]
    crop = (2, 4, 16, 64)
    _, hub, trainer, datamodule = train_tiny(
        train_dirs, val_dirs, crop, GAIN_EPOCHS, tmp_path / "checkpoints" / MODEL_NAME
    )
    kl = float(trainer.callback_metrics["kl_div/val"])
    print(f"Final KL per pixel: {kl:.4f}")
    assert kl > 1e-3, "the latent collapsed, so the denoised output means nothing"

    truth = np.stack([np.load(f) for f in sorted(train_dirs[0].glob("*_truth.npy"))])
    loader = datamodule.train_set.sources[0]
    raw, truth, denoised = denoise_windows(hub, loader, truth, crop)

    near_clip = truth >= CLIP_MAX - 15
    background = truth <= CLIP_OFFSET + CLIP_GAIN * 10
    assert near_clip.sum() > 100, "too few near-saturated pixels to measure"
    bias_mean = (raw - truth)[near_clip].mean()
    bias_location = (denoised - truth)[near_clip].mean()
    print(f"Near saturation ({near_clip.sum()} pixels, {(raw[near_clip] >= CLIP_MAX).mean():.0%} clipped): "
          f"mean of clipped data bias {bias_mean:.1f}, denoised location bias {bias_location:.1f}")
    print(f"Background: denoised location bias {(denoised - truth)[background].mean():.1f}")
    assert abs(bias_location) < abs(bias_mean)


@pytest.mark.parametrize("use_direct_denoiser", [True, False])
def test_prediction_in_input_units(trained, tmp_path, use_direct_denoiser):
    from cosdd import predict as prediction

    # A movie to denoise, stored as TZYX like the real data
    frames = sorted(trained.train_dirs[0].glob("*.tif"))[2:6]
    movie = np.stack([tif.imread(f) for f in frames])
    movie_dir = tmp_path / "movie"
    movie_dir.mkdir()
    tif.imwrite(movie_dir / "movie.tif", movie)

    cfg = utils.get_defaults(
        {
            "model-name": MODEL_NAME,
            "use-direct-denoiser": use_direct_denoiser,
            "n-samples": 2,
            "data": {
                "paths": str(movie_dir), "patterns": "movie.tif", "axes": "TZYX",
                "number-dimensions": 4, "patch-size": list(CROP),
            },
            "memory": {"precision": "bf16-mixed", "gpu": [0]},
        },
        predict=True,
    )
    low_snr, original_sizes, file_names = prediction.load_predict_data(cfg)
    hub, predictor = prediction.load_predict_model(cfg, trained.cfg, low_snr[0].shape[0])
    assert hub.data_mean.item() == pytest.approx(trained.hub.data_mean.item())
    denoised = prediction.predict(cfg, low_snr, original_sizes, hub, predictor)

    denoised = denoised[0]
    assert denoised.shape == movie.shape
    assert np.isfinite(denoised).all()
    # A barely trained model won't denoise, but its output must be in raw
    # intensity units (~1000s here) rather than normalised units (~0)
    std = hub.data_std.item()
    assert abs(denoised.mean() - movie.mean()) < 5 * std
    assert denoised.mean() > OFFSETS[0] / 2


def test_discrete_logistic_bf16_autocast_on_gpu():
    """As the CPU test, but with CUDA autocast, which is what training uses."""
    num_vals = 65536
    lo, hi = -1.5, 3.5
    bin_width = (hi - lo) / (num_vals - 1)
    g = torch.Generator().manual_seed(0)
    n = 1000
    loc = (lo + (hi - lo) * torch.rand(n, 1, generator=g)).cuda().bfloat16()
    log_scale = (math.log(bin_width) + 6 * torch.rand(n, 1, generator=g)).cuda().bfloat16()
    logits = torch.zeros(n, 1).cuda().bfloat16()
    y = (lo + torch.randint(0, num_vals, (n,), generator=g).float() * bin_width).cuda()

    pmf = DiscreteLogistic(lo, hi, num_vals)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        actual = pmf(y, loc, log_scale, logits)
    expected = pmf(y.double(), loc.double(), log_scale.double(), logits.double())
    assert actual.dtype == torch.float32
    assert torch.allclose(actual.double(), expected, atol=1e-4, rtol=1e-5)
