"""Denoise images with a trained COSDD model from a YAML config file.

The tifs to denoise are found as in training: `data: predict-dir` is a directory of tifs, or a
glob pattern of directories, e.g. "data/test/*". Each denoised file is saved under its
directory's path relative to the directories' common parent, with its original file name.
Files are denoised one at a time, so memory use scales with the largest file rather than the
whole dataset. With `data: patch-size` set, images are denoised in overlapping tiles that
always lie fully inside the image, so no tile is ever padded: tiles start every half a patch,
and the last tile along each dimension is moved back so that it ends at the image's edge.
Each tile's blending weight falls linearly towards its edges, except on sides that touch the
image's edge, where it stays at 1 because no other tile covers those pixels.
"""

import argparse
import contextlib
import functools
import itertools
import math
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", ".*does not have many workers.*")

import numpy as np
import pytorch_lightning as pl
import tifffile
import torch
import yaml
from pytorch_lightning.plugins.environments import LightningEnvironment
from tqdm import tqdm

from cosdd import utils
from cosdd.data import resolve_data_directories
from cosdd.images import list_tifs
from cosdd.models.get_models import get_models
from cosdd.models.hub import Hub


def tile_starts(size, patch, stride):
    """Start positions of tiles along one dimension. The last tile ends at the image's edge."""
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def edge_aware_weight(patch_size, touches_start, touches_end):
    """Blending weight for one tile. Shape [z | y | x].

    Along each dimension it rises linearly from the tile's edges to 1 at its centre, but
    the half on a side that touches the image's edge is flat at 1. The per-dimension
    ramps are multiplied together.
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
    raise ValueError(f"Precision {precision} is not supported for tiled prediction; use 32, bf16-mixed or 16-mixed.")


def clip_outliers(low_snr):
    """Clamps images between their 1st and 99th percentiles, rounded out to integers as in training."""
    clip_min = math.floor(utils.percentile(low_snr, 1))
    clip_max = math.ceil(utils.percentile(low_snr, 99))
    # In float32, which torch supports more fully than unsigned integer types like uint16
    return [torch.clamp(l.to(torch.float32), clip_min, clip_max) for l in low_snr]


def load_predict_model(cfg, train_cfg, n_channels):
    """The trained Hub, set to use the direct denoiser or not, and a Lightning trainer to run it."""
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(train_cfg, n_channels)
    checkpoint_path = os.path.join("checkpoints", cfg["model-name"])
    hub = Hub.load_from_checkpoint(
        os.path.join(checkpoint_path, "final_model.ckpt"),
        vae=lvae,
        ar_decoder=ar_decoder,
        s_decoder=s_decoder,
        direct_denoiser=direct_denoiser,
    )

    if isinstance(cfg["memory"]["gpu"], int):
        cfg["memory"]["gpu"] = [cfg["memory"]["gpu"]]
    if cfg["use-direct-denoiser"]:
        assert hub.direct_denoiser is not None, "Direct denoiser not trained. Set `use-direct-denoiser: False`."
        hub.direct_pred = True
    else:
        hub.direct_pred = False

    predictor = pl.Trainer(
        accelerator="gpu",
        devices=cfg["memory"]["gpu"],
        enable_progress_bar=cfg["use-direct-denoiser"],
        enable_checkpointing=False,
        logger=False,
        precision=cfg["memory"]["precision"],
        plugins=[LightningEnvironment()],
    )
    return hub, predictor


def predict(cfg, low_snr, original_sizes, hub, predictor):
    """Denoises whole images, each passed through the network in one go."""
    predict_loader = torch.utils.data.DataLoader(
        utils.PredictDataset(low_snr),
        batch_size=cfg["predict-parameters"]["batch-size"],
        shuffle=False,
    )
    # Without the direct denoiser, average many sampled solutions, as a running sum rather
    # than keeping every sample in memory. Summing in float32 also avoids bf16 rounding.
    n_samples = 1 if cfg["use-direct-denoiser"] else cfg["n-samples"]
    denoised = None
    for _ in tqdm(range(n_samples), disable=n_samples == 1):
        out = torch.cat(predictor.predict(hub, predict_loader), dim=0).float()
        denoised = out if denoised is None else denoised.add_(out)
        del out
    denoised = [d.numpy() for d in denoised.div_(n_samples)]
    # Restore dimensions to how they were stored before converting to pytorch [S, C, Z | Y | X]
    return utils.SCZYX_to_axes(
        denoised, original_axes=cfg["data"]["axes"], original_sizes=original_sizes,
        n_dimensions=cfg["data"]["number-dimensions"],
    )


def predict_tiled(cfg, low_snr, original_sizes, hub, device):
    """Denoises overlapping tiles of `data: patch-size` and blends them back together.

    Each batch is added into the output images as soon as it is predicted, so tile outputs
    never pile up in RAM. Along dimensions where an image is smaller than the patch, its
    tiles span the whole image.
    """
    patch_size = cfg["data"]["patch-size"]
    n_dimensions = cfg["data"]["number-dimensions"]
    assert len(patch_size) == n_dimensions, f"patch-size {patch_size} must have {n_dimensions} dimensions"
    assert all(p % 2 == 0 for p in patch_size), f"patch-size {patch_size} must be even in all dimensions"

    # Every tile as (image index, window to crop, blending weight)
    tiles = []
    weight_cache = {}
    for i in range(len(low_snr)):
        sizes = low_snr[i].shape[1:]
        image_patch = [min(p, n) for p, n in zip(patch_size, sizes)]
        starts_per_dim = [tile_starts(n, p, max(p // 2, 1)) for n, p in zip(sizes, image_patch)]
        for starts in itertools.product(*starts_per_dim):
            window = (slice(None),) + tuple(slice(s, s + p) for s, p in zip(starts, image_patch))
            touches_start = tuple(s == 0 for s in starts)
            touches_end = tuple(s + p == n for s, p, n in zip(starts, image_patch, sizes))
            key = (tuple(image_patch), touches_start, touches_end)
            if key not in weight_cache:
                weight_cache[key] = edge_aware_weight(image_patch, touches_start, touches_end).unsqueeze(0)
            tiles.append((i, window, weight_cache[key]))

    weighted_sum = [torch.zeros(x.shape, dtype=torch.float32) for x in low_snr]
    weight_total = [torch.zeros((1, *x.shape[1:]), dtype=torch.float32) for x in low_snr]
    for image_idx, window, weight in tiles:
        weight_total[image_idx][window] += weight

    # Tiles of different shapes can't be batched together, so batch only images of one shape
    batch_size = cfg["predict-parameters"]["batch-size"]
    if len({tuple(x.shape) for x in low_snr}) > 1:
        batch_size = 1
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
                with autocast_context(cfg["memory"]["precision"], device):
                    # The Hub normalises inputs and returns raw intensities. float32 on the
                    # CPU: bfloat16 can't be saved as tiff, and is only accurate to tens of
                    # counts at raw intensities in the thousands.
                    out = hub.predict_step(batch.to(device), batch_idx).float().cpu()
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
    # Load configuration options
    parser = argparse.ArgumentParser(description="Denoise images with a trained COSDD model from a YAML config file.")
    parser.add_argument("config_file")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("COSDD requires a CUDA-capable GPU, but none was found.")

    with open(args.config_file) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    # Sets configuration options not given to defaults and checks given arguments
    cfg = utils.get_defaults(cfg, predict=True)
    if cfg["data"]["predict-dir"] is None:
        parser.error('Set `data: predict-dir` to the directories of tifs to denoise, e.g. "data/test/*"')

    # Load training configurations that were stored with checkpoint
    # Used to load models with correct hyperparameters
    checkpoint_path = os.path.join("checkpoints", cfg["model-name"])
    with open(os.path.join(checkpoint_path, "training-config.yaml")) as f:
        train_cfg = yaml.load(f, Loader=yaml.FullLoader)

    # Saves denoised images using date and time as directory name
    # Each image that was an individual file before denoising will be saved as an individual denoised image
    current_time = time.strftime("%y-%m-%d_%H-%M-%S", time.localtime())
    save_path = Path(os.path.join(cfg["data"]["save-path"], f"denoised-{current_time}"))
    if not os.path.exists(save_path):
        print(f"Creating directory: {save_path}")
        os.makedirs(save_path)
    print(f"Saving denoised images to {save_path}")

    # Denoised one file at a time, so peak memory scales with the largest file rather than the whole dataset
    directories = [d.resolve() for d in resolve_data_directories(cfg["data"]["predict-dir"])]
    # Saved relative to the directories' common parent, so directories with the same name don't collide
    root = Path(os.path.commonpath(directories))
    files = [f for d in directories for f in list_tifs(d)]
    file_names = [f.relative_to(root) for f in files]
    hub, predictor, device = None, None, None
    for i, (file, file_name) in enumerate(zip(files, file_names)):
        print(f"Denoising {file_name} ({i + 1} of {len(files)})...")
        low_snr, original_sizes = utils.load_files(
            [file], axes=cfg["data"]["axes"], n_dimensions=cfg["data"]["number-dimensions"]
        )
        if cfg["data"]["clip-outliers"]:
            low_snr = clip_outliers(low_snr)
        if hub is None:
            hub, predictor = load_predict_model(cfg, train_cfg, low_snr[0].shape[0])
            if cfg["data"]["patch-size"] is not None:
                assert len(cfg["memory"]["gpu"]) == 1, "Tiled prediction (`patch-size` set) runs on a single GPU."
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
        # minisblack, so that e.g. a stack of 3 images isn't stored as an RGB image
        tifffile.imwrite(save_file_name, denoised[0], photometric="minisblack")
        del denoised


if __name__ == "__main__":
    main()
