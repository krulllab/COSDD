"""Scale invariant PSNR (or plain PSNR, or SSIM) of images denoised by cosdd-predict, measured against their ground truth.

cosdd-predict saves each denoised image with the file name, relative to its data directory,
of the noisy image it came from. The ground truth of an image must be stored with that same
relative file name in the ground truth directory.

Uses CAREamics' `SampleSIPSNR`, so the PSNR of every image is computed with that image's
own data range, then averaged over images and channels.

With --scale-variant, measures plain PSNR instead: the denoised images are compared with the
ground truth as they are, without rescaling, still with each ground truth image's own data range.

With --ssim, measures SSIM instead, with scikit-image's `structural_similarity` as in CAREamics'
`avg_ssim`: on the images as they are, with each ground truth image's own data range, per image
and channel (over Z too for 3D images), then averaged over images and channels.

With --first-frames, a denoised stack (axes starting with S) holding fewer frames than its ground
truth is compared with the ground truth's first frames, for when only part of the test data is denoised.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile
import torch
from skimage.metrics import structural_similarity

from cosdd import utils

try:
    from careamics.metrics import SampleSIPSNR
except ImportError as e:
    # Not a dependency of cosdd, as it pins older versions of torch
    raise ImportError(
        "Evaluation needs CAREamics. Run with `uv run --with careamics cosdd-evaluate ...`, or install it with `pip install careamics`."
    ) from e


def to_batch(image, axes, n_dimensions):
    """Every image stored in a file, as a float32 tensor of shape [S, C, *spatial]."""
    batch = torch.stack(utils.axes_to_SCZYX([image.astype(np.float32)], axes, n_dimensions))
    if n_dimensions == 1:
        # CAREamics' metrics take 2D or 3D images. A singleton Y axis leaves the PSNR of 1D images unchanged.
        batch = batch.unsqueeze(-2)
    return batch


def ssim(denoised, groundtruth):
    """SSIM of every image and channel in [S, C, *spatial] batches, with the ground truth's data range."""
    denoised, groundtruth = denoised.double().numpy(), groundtruth.double().numpy()
    return [
        structural_similarity(g, d, data_range=g.max() - g.min())
        for gs, ds in zip(groundtruth, denoised)
        for g, d in zip(gs, ds)
    ]


def evaluate(denoised_dir, groundtruth_dir, axes, n_dimensions, patterns=("**/*.tif", "**/*.tiff"), scale_invariant=True, use_ssim=False, first_frames=False):
    """Scale invariant PSNR of every denoised image against its ground truth.

    Args:
        denoised_dir (str | Path): Directory of images saved by cosdd-predict.
        groundtruth_dir (str | Path): Directory of ground truth, with the same relative file names.
        axes (str): Axes of the images as they are stored, e.g. "SYX".
        n_dimensions (int): Number of spatial dimensions, 1, 2 or 3.
        patterns (sequence of str): Glob patterns matching the denoised images in `denoised_dir`.
        scale_invariant (bool): If False, plain PSNR without rescaling the denoised images.
        use_ssim (bool): If True, SSIM instead of PSNR. `scale_invariant` is then ignored.
        first_frames (bool): If True, a denoised stack with fewer frames than its ground truth is compared
            with the ground truth's first frames. `axes` must then start with S.
    Returns:
        list: (relative file name, number of images in the file, metric averaged over them) for each file.
        float: Metric averaged over every image.
    """
    denoised_dir, groundtruth_dir = Path(denoised_dir), Path(groundtruth_dir)
    axes = utils.axes_check_and_normalize(axes, n_dimensions)
    denoised_files = sorted({f for p in patterns for f in denoised_dir.glob(p)})
    assert len(denoised_files) > 0, f"No images matching {list(patterns)} in {denoised_dir}"
    file_names = [f.relative_to(denoised_dir) for f in denoised_files]
    missing = [str(n) for n in file_names if not (groundtruth_dir / n).is_file()]
    assert len(missing) == 0, f"No ground truth in {groundtruth_dir} for: {', '.join(missing)}"

    per_file, overall, ssims = [], None, []
    for denoised_file, file_name in zip(denoised_files, file_names):
        denoised = tifffile.imread(denoised_file)
        groundtruth = tifffile.imread(groundtruth_dir / file_name)
        if first_frames and denoised.shape[1:] == groundtruth.shape[1:] and len(denoised) < len(groundtruth):
            assert axes[0] == "S", f"--first-frames needs axes starting with S, not {axes}"
            groundtruth = groundtruth[: len(denoised)]
        assert denoised.shape == groundtruth.shape, (
            f"{file_name}: denoised image has shape {denoised.shape} but ground truth has shape {groundtruth.shape}"
        )
        denoised = to_batch(denoised, axes, n_dimensions)
        groundtruth = to_batch(groundtruth, axes, n_dimensions)
        if use_ssim:
            if n_dimensions == 1:
                denoised, groundtruth = denoised.squeeze(-2), groundtruth.squeeze(-2)
            file_ssims = ssim(denoised, groundtruth)
            ssims += file_ssims
            per_file.append((str(file_name), len(groundtruth), float(np.mean(file_ssims))))
            continue
        n_channels = groundtruth.shape[1]
        if overall is None:
            overall = SampleSIPSNR(n_channels=n_channels, use_scale_invariance=scale_invariant)
        file_metric = SampleSIPSNR(n_channels=n_channels, use_scale_invariance=scale_invariant)
        file_metric.update(denoised, groundtruth)
        overall.update(denoised, groundtruth)
        per_file.append((str(file_name), len(groundtruth), file_metric.compute().item()))
    if use_ssim:
        return per_file, float(np.mean(ssims))
    return per_file, overall.compute().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("denoised", help="Directory of denoised images saved by cosdd-predict.")
    parser.add_argument("groundtruth", help="Directory of ground truth, stored with the same file names as the noisy data.")
    parser.add_argument("--axes", required=True, help='Axes of the images as they are stored, e.g. "SYX". As in the predict config.')
    parser.add_argument("--number-dimensions", type=int, default=2, choices=[1, 2, 3], help="Number of spatial dimensions. As in the predict config.")
    parser.add_argument("--patterns", nargs="+", default=["**/*.tif", "**/*.tiff"], help="Glob patterns matching the denoised images.")
    parser.add_argument("--output", default=None, help="CSV file to save results to. Defaults to si-psnr.csv (psnr.csv with --scale-variant, ssim.csv with --ssim) in the denoised directory.")
    metrics = parser.add_mutually_exclusive_group()
    metrics.add_argument("--scale-variant", action="store_true", help="Measure plain PSNR, without rescaling the denoised images to the ground truth.")
    metrics.add_argument("--ssim", action="store_true", help="Measure SSIM, on the images as they are.")
    parser.add_argument("--first-frames", action="store_true", help="Compare a denoised stack with fewer frames than its ground truth with the ground truth's first frames.")
    args = parser.parse_args()

    scale_invariant = not args.scale_variant
    per_file, mean = evaluate(
        args.denoised, args.groundtruth, args.axes, args.number_dimensions, args.patterns,
        scale_invariant=scale_invariant, use_ssim=args.ssim, first_frames=args.first_frames,
    )
    metric = "SSIM" if args.ssim else "SI-PSNR" if scale_invariant else "PSNR"
    unit = "" if args.ssim else " dB"

    width = max(len(name) for name, _, _ in per_file)
    for name, n_images, value in per_file:
        print(f"{name:<{width}}  {n_images:>5} images  {value:8.3f}{unit}")
    print(f"{metric} averaged over {sum(n for _, n, _ in per_file)} images: {mean:.4f}{unit}")

    default_output = metric.lower() + ".csv"
    output = Path(args.output) if args.output is not None else Path(args.denoised) / default_output
    with open(output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "n_images", metric.lower().replace("-", "_")])
        writer.writerows(per_file)
        writer.writerow(["mean", sum(n for _, n, _ in per_file), mean])
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
