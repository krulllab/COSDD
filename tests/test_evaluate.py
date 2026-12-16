"""Scale invariant PSNR of denoised images saved by cosdd-predict against ground truth with the same file names."""

import numpy as np
import pytest
import tifffile as tif

pytest.importorskip("careamics")
from careamics.metrics.metrics import scale_invariant_psnr

from cosdd.evaluate import evaluate


def write_pair(denoised_dir, groundtruth_dir, name, groundtruth, denoised):
    for directory, image in [(denoised_dir, denoised), (groundtruth_dir, groundtruth)]:
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        tif.imwrite(directory / name, image, photometric="minisblack")


@pytest.mark.parametrize(
    "axes, shape, n_dimensions",
    [
        ("SX", (3, 64), 1),
        ("SYX", (3, 32, 40), 2),
        ("YXC", (32, 40, 2), 2),
        ("SZYX", (2, 8, 16, 16), 3),
    ],
)
def test_matches_per_image_si_psnr(tmp_path, axes, shape, n_dimensions):
    """Average of CAREamics' numpy scale invariant PSNR over every image and channel, with sub directories."""
    rng = np.random.default_rng(0)
    denoised_dir, groundtruth_dir = tmp_path / "denoised", tmp_path / "gt"
    expected = []
    for name in ["a.tif", "sub/b.tif"]:
        groundtruth = rng.integers(0, 4000, size=shape).astype(np.uint16)
        # Scaled and offset, so only a scale invariant PSNR is high
        denoised = (0.5 * groundtruth + 100 + rng.normal(0, 200, size=shape)).astype(np.float32)
        write_pair(denoised_dir, groundtruth_dir, name, groundtruth, denoised)
        # One [C, *spatial] image per sample, as cosdd loads them
        spatial = [a for a in "TZYX" if a in axes][-n_dimensions:]
        order = [axes.index(a) for a in axes if a not in spatial and a != "C"]
        order += [axes.index("C")] if "C" in axes else []
        order += [axes.index(a) for a in spatial]
        gt_t = groundtruth.astype(np.float64).transpose(order)
        dn_t = denoised.astype(np.float64).transpose(order)
        if "S" not in axes:
            gt_t, dn_t = gt_t[None], dn_t[None]
        if "C" not in axes:
            gt_t, dn_t = gt_t[:, None], dn_t[:, None]
        expected.append(
            np.mean([[scale_invariant_psnr(g, d) for g, d in zip(gs, ds)] for gs, ds in zip(gt_t, dn_t)])
        )

    per_file, mean = evaluate(denoised_dir, groundtruth_dir, axes, n_dimensions)

    assert [name for name, _, _ in per_file] == ["a.tif", "sub/b.tif"]
    np.testing.assert_allclose([psnr for _, _, psnr in per_file], expected, atol=1e-3)
    np.testing.assert_allclose(mean, np.mean(expected), atol=1e-3)


def test_rescaled_ground_truth_scores_highly(tmp_path):
    rng = np.random.default_rng(0)
    groundtruth = rng.normal(1000, 100, size=(2, 32, 32)).astype(np.float32)
    write_pair(tmp_path / "denoised", tmp_path / "gt", "a.tif", groundtruth, 3 * groundtruth - 50)
    _, mean = evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2)
    assert mean > 60


def test_missing_ground_truth(tmp_path):
    image = np.zeros((2, 8, 8), dtype=np.float32)
    write_pair(tmp_path / "denoised", tmp_path / "gt", "a.tif", image, image)
    tif.imwrite(tmp_path / "denoised" / "b.tif", image)
    with pytest.raises(AssertionError, match="b.tif"):
        evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2)


def test_shape_mismatch(tmp_path):
    write_pair(
        tmp_path / "denoised", tmp_path / "gt", "a.tif", np.zeros((2, 8, 8), np.float32), np.zeros((2, 8, 9), np.float32)
    )
    with pytest.raises(AssertionError, match="shape"):
        evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2)


def test_scale_variant_matches_per_image_psnr(tmp_path):
    """Plain PSNR with each ground truth image's data range, averaged over images."""
    rng = np.random.default_rng(1)
    groundtruth = rng.normal(1000, 100, size=(3, 32, 32)).astype(np.float32)
    denoised = (groundtruth + rng.normal(0, 20, size=groundtruth.shape)).astype(np.float32)
    write_pair(tmp_path / "denoised", tmp_path / "gt", "a.tif", groundtruth, denoised)
    expected = np.mean([
        10 * np.log10((g.max() - g.min()) ** 2 / np.mean((g.astype(np.float64) - d) ** 2))
        for g, d in zip(groundtruth, denoised)
    ])
    _, mean = evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2, scale_invariant=False)
    np.testing.assert_allclose(mean, expected, atol=1e-3)


def test_scale_variant_penalises_rescaling(tmp_path):
    """Unlike SI-PSNR, plain PSNR is low for a rescaled and offset copy of the ground truth."""
    rng = np.random.default_rng(0)
    groundtruth = rng.normal(1000, 100, size=(2, 32, 32)).astype(np.float32)
    write_pair(tmp_path / "denoised", tmp_path / "gt", "a.tif", groundtruth, 3 * groundtruth - 50)
    _, scale_invariant = evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2)
    _, scale_variant = evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2, scale_invariant=False)
    assert scale_invariant > 60 and scale_variant < 10


@pytest.mark.parametrize(
    "axes, shape, n_dimensions", [("SX", (2, 64), 1), ("SYX", (3, 32, 40), 2), ("SZYX", (2, 8, 16, 16), 3)]
)
def test_ssim_matches_per_image_ssim(tmp_path, axes, shape, n_dimensions):
    """scikit-image's SSIM with each ground truth image's data range, averaged over images."""
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(2)
    groundtruth = rng.normal(1000, 100, size=shape).astype(np.float32)
    denoised = (groundtruth + rng.normal(0, 50, size=shape)).astype(np.float32)
    write_pair(tmp_path / "denoised", tmp_path / "gt", "a.tif", groundtruth, denoised)
    expected = np.mean([
        structural_similarity(g.astype(np.float64), d.astype(np.float64), data_range=g.max() - g.min())
        for g, d in zip(groundtruth, denoised)
    ])
    per_file, mean = evaluate(tmp_path / "denoised", tmp_path / "gt", axes, n_dimensions, use_ssim=True)
    np.testing.assert_allclose(mean, expected, atol=1e-6)
    np.testing.assert_allclose(per_file[0][2], expected, atol=1e-6)
    assert 0 < mean < 1


def test_ssim_of_ground_truth_is_one(tmp_path):
    groundtruth = np.random.default_rng(0).normal(1000, 100, size=(2, 32, 32)).astype(np.float32)
    write_pair(tmp_path / "denoised", tmp_path / "gt", "a.tif", groundtruth, groundtruth)
    _, mean = evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2, use_ssim=True)
    np.testing.assert_allclose(mean, 1, atol=1e-6)


def test_first_frames(tmp_path):
    """Only with first_frames is a denoised stack of the first frames compared with the start of its ground truth."""
    rng = np.random.default_rng(3)
    groundtruth = rng.normal(1000, 100, size=(5, 32, 32)).astype(np.float32)
    denoised = (groundtruth[:2] + rng.normal(0, 20, size=(2, 32, 32))).astype(np.float32)
    write_pair(tmp_path / "denoised", tmp_path / "gt", "a.tif", groundtruth, denoised)
    with pytest.raises(AssertionError, match="shape"):
        evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2)
    write_pair(tmp_path / "full", tmp_path / "gt2", "a.tif", groundtruth[:2], denoised)
    per_file, mean = evaluate(tmp_path / "denoised", tmp_path / "gt", "SYX", 2, first_frames=True)
    _, expected = evaluate(tmp_path / "full", tmp_path / "gt2", "SYX", 2)
    assert per_file[0][1] == 2
    np.testing.assert_allclose(mean, expected)
