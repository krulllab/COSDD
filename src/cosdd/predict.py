"""Denoising with overlapping tiles that always lie fully inside the image.

No tile is ever padded: tiles start every half a patch, and the
last tile along each dimension is moved back so that it ends at the image's edge. Each
tile's blending weight falls linearly towards its edges, except on sides that touch the
image's edge, where it stays at 1 because no other tile covers those pixels. An image
the same size as a patch is therefore denoised in a single pass of the whole image.

Takes the same config files as `cosdd-predict`.
"""

import argparse
import contextlib
import functools
import itertools
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", ".*does not have many workers.*")

import tifffile
import pytorch_lightning as pl
import torch
import yaml
from tqdm import tqdm

from cosdd import utils
from cosdd.data import global_mean_std, resolve_data_directories
from cosdd.images import ImageDirectory
from cosdd.tseries import TseriesLoader
from cosdd.networks.get_models import get_models, get_supervised_model
from cosdd.networks.hub import Hub
from cosdd.networks.supervised import SupervisedDenoiser


def recompute_mean_std(hub, directories, train_cfg):
    """Sets `hub`'s normalisation statistics to the global mean and std of `directories`'
    raw intensities, computed as `cosdd-train` does (and using its per-directory caches)."""
    directories = resolve_data_directories(directories)
    n_dimensions = train_cfg["data"]["number-dimensions"]
    axes = train_cfg["data"].get("axes")
    if n_dimensions == 4:
        sources = [TseriesLoader(d, axes=axes or "ZYX") for d in directories]
    else:
        sources = [ImageDirectory(d, axes, n_dimensions) for d in directories]
    mean, std = global_mean_std(directories, sources)
    print(
        f"Normalising with the mean and std of {len(directories)} directories ({mean.item():.4g}, {std.item():.4g}) "
        f"in place of the checkpoint's ({hub.data_mean.item():.4g}, {hub.data_std.item():.4g})"
    )
    hub.data_mean.fill_(float(mean))
    hub.data_std.fill_(float(std))

def tile_starts(size, patch, stride):
    """Start positions of tiles along one dimension. The last tile ends at the image's edge."""
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def edge_aware_weight(patch_size, touches_start, touches_end):
    """Blending weight for one tile. Shape [z | y | x].

    Along each dimension it rises linearly from the tile's edges to 1 at its centre, as in
    `utils.triangular_weight_patch`, but the half on a side that touches the image's edge
    is flat at 1. The per-dimension ramps are multiplied together.
    """
    ramps = []
    for p, start, end in zip(patch_size, touches_start, touches_end):
        centre = p / 2
        pixel_centres = torch.arange(p, dtype=torch.float32) + 0.5
        ramp = 1 - torch.abs(pixel_centres - centre) / centre
        if start:
            ramp[: p // 2] = 1
        if end:
            ramp[p // 2 :] = 1
        ramps.append(ramp)
    return functools.reduce(lambda a, b: a[..., None] * b, ramps)


class TileDataset(torch.utils.data.Dataset):
    """Crops tiles out of images when they are requested, so they are not all copied up front."""

    def __init__(self, images, tiles):
        """`tiles` is a list of (image index, window to crop)."""
        self.images = images
        self.tiles = tiles

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        image_idx, window = self.tiles[idx]
        return self.images[image_idx][window].to(torch.float32)


def autocast_context(precision, device):
    """The autocast context Lightning would use for `precision` (only "*-mixed" and 32-bit are supported)."""
    precision = str(precision)
    if precision in ("32", "32-true"):
        return contextlib.nullcontext()
    if precision == "bf16-mixed":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    if precision == "16-mixed":
        return torch.autocast(device.type, dtype=torch.float16)
    raise ValueError(f"Precision {precision} is not supported; use 32, bf16-mixed or 16-mixed.")


def load_predict_model(cfg, train_cfg, n_channels):
    # Load models with trained parameters
    checkpoint_path = os.path.join("checkpoints", cfg["model-name"])
    if train_cfg.get("supervised", False):
        # Trained by cosdd-train-supervised: one deterministic pass of its UNet
        hub = SupervisedDenoiser.load_from_checkpoint(
            os.path.join(checkpoint_path, "final_model.ckpt"),
            denoiser=get_supervised_model(train_cfg, n_channels),
        )
        cfg["use-direct-denoiser"] = True
    else:
        lvae, ar_decoder, s_decoder, direct_denoiser = get_models(train_cfg, n_channels)
        hub = Hub.load_from_checkpoint(
            os.path.join(checkpoint_path, "final_model.ckpt"),
            vae=lvae,
            ar_decoder=ar_decoder,
            s_decoder=s_decoder,
            direct_denoiser=direct_denoiser,
        )

    if cfg["data"]["normalisation-dirs"] is not None:
        recompute_mean_std(hub, cfg["data"]["normalisation-dirs"], train_cfg)

    if isinstance(cfg["memory"]["gpu"], int):
        cfg["memory"]["gpu"] = [cfg["memory"]["gpu"]]
    # TODO: does this work for all possible scenarios?
    if isinstance(hub, SupervisedDenoiser):
        enable_progress_bar = True
    elif cfg["use-direct-denoiser"]:
        assert hub.direct_denoiser is not None, "Direct denoiser not trained. Set `use-direct-denoiser: False`."
        enable_progress_bar = True
        hub.direct_pred = True
    else:
        enable_progress_bar = False
        hub.direct_pred = False

    predictor = pl.Trainer(
        accelerator="gpu",
        devices=cfg["memory"]["gpu"],
        enable_progress_bar=enable_progress_bar,
        enable_checkpointing=False,
        logger=False,
        precision=cfg["memory"]["precision"],
    )
    return hub, predictor


def predict(cfg, low_snr, original_sizes, hub, predictor, compute_weight=False):
    if compute_weight:
        assert cfg["data"]["patch-size"] is not None, "`compute_weight` requires `patch-size` to be set."

    if cfg["data"]["crop-leading-edge"] is not None:
        assert len(cfg["data"]["crop-leading-edge"]) == cfg["data"]["number-dimensions"]
        for i in range(len(low_snr)):
            for j, c in enumerate(cfg["data"]["crop-leading-edge"]):
                if c > 0:
                    crop = [slice(None) for _ in range(cfg["data"]["number-dimensions"] + 1)]
                    crop[j + 1] = slice(c, None)
                    low_snr[i] = low_snr[i][tuple(crop)]

    low_snr_original_shapes = [l.shape for l in low_snr]
    if cfg["data"]["patch-size"] is not None:
        # Split data into non-overlapping patches
        low_snr = utils.patchify(low_snr, patch_size=cfg["data"]["patch-size"])
        if compute_weight:
            # Same blending weight for every patch: highest at a patch's
            # centre, falling linearly to zero at its edges.
            patch_weight = utils.triangular_weight_patch(cfg["data"]["patch-size"])
            weight_patches = [patch_weight.unsqueeze(0) for _ in range(len(low_snr))]

    # Use data to create pytorch dataset. The model normalises it with the statistics
    # it was trained with, and returns denoised images in raw intensity units.
    predict_set = utils.PredictDataset(low_snr)
    # Use dataset to create pytorch dataloader
    predict_loader = torch.utils.data.DataLoader(
        predict_set,
        batch_size=cfg["predict-parameters"]["batch-size"],
        shuffle=False,
    )

    if cfg["use-direct-denoiser"]:
        denoised_batches = predictor.predict(hub, predict_loader)
        denoised = torch.cat(denoised_batches, dim=0)
        # Free the batches now rather than holding a second copy of the output until we return
        del denoised_batches
    else:
        # If direct denoiser was not trained, randomly sample solutions and average
        # them. Accumulate as a running sum instead of keeping every sample in
        # memory at once (n-samples defaults to 100 full-size copies of the data).
        # Accumulating in float32 also avoids the extra rounding error of summing
        # many bf16 values.
        n_samples = cfg["n-samples"]
        running_sum = None
        for _ in tqdm(range(n_samples)):
            out = predictor.predict(hub, predict_loader)
            out = torch.cat(out, dim=0).float()
            if running_sum is None:
                running_sum = out
            else:
                running_sum += out
            del out
        denoised = running_sum.div_(n_samples)
    # bfloat16 can't be saved as tiff
    denoised = denoised.float()
    if cfg["data"]["patch-size"] is not None:
        # If data was patched into non-overlapping windows, restore original shape.
        denoised = utils.unpatchify(denoised, original_shapes=low_snr_original_shapes, patch_size=cfg["data"]["patch-size"])
        if compute_weight:
            weight = utils.unpatchify(weight_patches, original_shapes=low_snr_original_shapes, patch_size=cfg["data"]["patch-size"])

    if cfg["data"]["crop-leading-edge"] is not None:
        # Undo cropping by padding both sides
        denoised = utils.pad_leading_edge(denoised, cfg["data"]["crop-leading-edge"], cfg["data"]["number-dimensions"])
        if compute_weight:
            weight = utils.pad_leading_edge(weight, cfg["data"]["crop-leading-edge"], cfg["data"]["number-dimensions"])
    denoised = [d.numpy() for d in denoised]
    if compute_weight:
        weight = [w.numpy() for w in weight]

    # Restore dimensions to how they were stored before converting to pytorch [S, C, Z | Y | X]
    denoised = utils.SCZYX_to_axes(
        denoised, original_axes=cfg["data"]["axes"], original_sizes=original_sizes, n_dimensions=cfg["data"]["number-dimensions"]
    )
    if compute_weight:
        weight = utils.SCZYX_to_axes(
            weight, original_axes=cfg["data"]["axes"], original_sizes=original_sizes, n_dimensions=cfg["data"]["number-dimensions"]
        )
        return denoised, weight

    return denoised


def predict_tiled(cfg, low_snr, original_sizes, hub, device):
    """Denoises every tile and adds each batch into the output image as soon as it is
    predicted, so tile outputs never pile up in RAM."""
    patch_size = cfg["data"]["patch-size"]
    n_dimensions = cfg["data"]["number-dimensions"]
    assert len(patch_size) == n_dimensions
    assert all([s % 2 == 0 for s in patch_size]), "patch size must be even in all directions"
    assert cfg["data"]["crop-leading-edge"] is None, "`crop-leading-edge` is not used by tiled prediction."
    strides = [p // 2 for p in patch_size]

    # Every tile as (image index, window to crop, blending weight)
    tiles = []
    weight_cache = {}
    for i in range(len(low_snr)):
        sizes = low_snr[i].shape[1:]
        for d, (n, p) in enumerate(zip(sizes, patch_size)):
            assert n >= p, f"Spatial dimension {d} of the image ({n}) is smaller than the patch size ({p})."
        starts_per_dim = [tile_starts(n, p, s) for n, p, s in zip(sizes, patch_size, strides)]
        for starts in itertools.product(*starts_per_dim):
            window = (slice(None),) + tuple(slice(s, s + p) for s, p in zip(starts, patch_size))
            touches_start = tuple(s == 0 for s in starts)
            touches_end = tuple(s + p == n for s, p, n in zip(starts, patch_size, sizes))
            key = (touches_start, touches_end)
            if key not in weight_cache:
                weight_cache[key] = edge_aware_weight(patch_size, touches_start, touches_end).unsqueeze(0)
            tiles.append((i, window, weight_cache[key]))

    weighted_sum = [torch.zeros(x.shape, dtype=torch.float32) for x in low_snr]
    weight_total = [torch.zeros((1, *x.shape[1:]), dtype=torch.float32) for x in low_snr]
    for image_idx, window, weight in tiles:
        weight_total[image_idx][window] += weight

    batch_size = cfg["predict-parameters"]["batch-size"]
    predict_loader = torch.utils.data.DataLoader(
        TileDataset(low_snr, [(i, w) for i, w, _ in tiles]),
        batch_size=batch_size,
        shuffle=False,
    )
    # Without the direct denoiser, average many sampled solutions. Blending is linear, so
    # adding every sample's tiles into the same sum and dividing once at the end gives
    # the same result as averaging the samples first.
    n_samples = 1 if cfg["use-direct-denoiser"] else cfg["n-samples"]
    with tqdm(total=n_samples * len(predict_loader)) as progress, torch.inference_mode():
        for _ in range(n_samples):
            for batch_idx, batch in enumerate(predict_loader):
                # Lightning normalises batches in this hook, but isn't driving this loop.
                # Outside autocast, so in float32.
                batch = hub.on_after_batch_transfer(batch.to(device), 0)
                with autocast_context(cfg["memory"]["precision"], device):
                    # float32 on the CPU: bfloat16 can't be saved as tiff, and is only
                    # accurate to tens of counts at raw intensities in the thousands
                    out = hub.predict_step(batch, batch_idx).float().cpu()
                first = batch_idx * batch_size
                for (image_idx, window, weight), tile in zip(tiles[first : first + len(out)], out):
                    weighted_sum[image_idx][window] += tile * weight
                progress.update()

    denoised = [(s / (w * n_samples)).numpy() for s, w in zip(weighted_sum, weight_total)]
    # Restore dimensions to how they were stored before converting to pytorch [S, C, Z | Y | X]
    return utils.SCZYX_to_axes(
        denoised, original_axes=cfg["data"]["axes"], original_sizes=original_sizes, n_dimensions=n_dimensions
    )

def main():
    assert torch.cuda.is_available()

    # Load configuration options
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file")
    args = parser.parse_args()

    with open(args.config_file) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    # Sets configuration options not given to defaults and checks given arguments
    cfg = utils.get_defaults(cfg, predict=True)

    # Load training configurations that were stored with checkpoint
    # Used to load models with correct hyperparameters
    checkpoint_path = os.path.join("checkpoints", cfg["model-name"])
    with open(os.path.join(checkpoint_path, "training-config.yaml")) as f:
        train_cfg = yaml.load(f, Loader=yaml.FullLoader)

    # Saves denoised images using date and time as directory name
    # Each image that was an individual file before denoising will be saved as an individual denoised image
    current_time = time.strftime("%d-%m-%y_%H-%M-%S", time.localtime())
    save_path = Path(os.path.join(cfg["data"]["save-path"], f"denoised-{current_time}"))
    if not os.path.exists(save_path):
        print(f"Creating directory: {save_path}")
        os.makedirs(save_path)
    print(f"Saving denoised images to {save_path}")

    # Denoised one file at a time, so peak memory scales with the largest file rather than the whole dataset
    files, file_names = utils.find_data_files(cfg["data"]["paths"], cfg["data"]["patterns"])
    hub, predictor, device = None, None, None
    for i, (file, file_name) in enumerate(zip(files, file_names)):
        print(f"Denoising {file_name} ({i + 1} of {len(files)})...")
        low_snr, original_sizes = utils.load_files(
            [file], axes=cfg["data"]["axes"], n_dimensions=cfg["data"]["number-dimensions"]
        )
        if hub is None:
            # The Lightning trainer is only used when `patch-size` is not set
            hub, predictor = load_predict_model(cfg, train_cfg, low_snr[0].shape[0])
            assert len(cfg["memory"]["gpu"]) == 1, "Tiled prediction runs on a single GPU."
            device = torch.device(f"cuda:{cfg['memory']['gpu'][0]}")
            hub = hub.to(device).eval()
        if cfg["data"]["patch-size"] is not None:
            denoised = predict_tiled(cfg, low_snr=low_snr, original_sizes=original_sizes, hub=hub, device=device)
        else:
            # No tiling: each image goes through the network whole
            denoised = predict(cfg, low_snr=low_snr, original_sizes=original_sizes, hub=hub, predictor=predictor)
        del low_snr

        save_file_name = save_path / str(file_name)
        save_file_name.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(save_file_name, denoised[0])
        del denoised


if __name__ == "__main__":
    main()
