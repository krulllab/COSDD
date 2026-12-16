"""Tier 1: the discretised logistic mixture used by both noise models."""

import math

import pytest
import torch
import torch.nn.functional as F

from cosdd.networks.probability_density_functions import DiscreteLogistic


def normalised_bounds(num_vals, mean_frac=0.3, std_frac=0.2):
    """Bounds of integer data 0..num_vals-1 after normalisation with realistic statistics."""
    mean = mean_frac * (num_vals - 1)
    std = std_frac * (num_vals - 1)
    lo = (0 - mean) / std
    hi = (num_vals - 1 - mean) / std
    return lo, hi, (hi - lo) / (num_vals - 1)


def reference_log_prob(y, loc, scale, logits, lo, hi, num_vals):
    """Direct float64 CDF differences. Accurate unless a bin's two CDF values nearly cancel."""
    y, loc, scale, logits = (t.double() for t in (y, loc, scale, logits))
    half_bin = 0.5 * (hi - lo) / (num_vals - 1)
    y = y.unsqueeze(-1)
    cdf_upper = torch.where(y > hi - half_bin, 1.0, torch.sigmoid((y + half_bin - loc) / scale))
    cdf_lower = torch.where(y < lo + half_bin, 0.0, torch.sigmoid((y - half_bin - loc) / scale))
    log_mass = torch.log(cdf_upper - cdf_lower)
    return torch.logsumexp(log_mass + F.log_softmax(logits, -1), -1)


@pytest.mark.parametrize("num_vals", [256, 4096, 65536])
def test_sums_to_one(num_vals):
    lo, hi, bin_width = normalised_bounds(num_vals)
    locs = [lo - 1, lo, lo + 0.37 * bin_width, (lo + hi) / 2, hi, hi + 1]
    scales = [0.01 * bin_width, bin_width, 30 * bin_width, 10 * (hi - lo)]
    params = torch.tensor([(l, s) for l in locs for s in scales], dtype=torch.float64)
    loc = params[:, 0, None]  # (P, K=1)
    log_scale = params[:, 1, None].log()
    logits = torch.zeros_like(loc)
    y = lo + torch.arange(num_vals, dtype=torch.float64)[:, None] * bin_width  # (V, 1)

    pmf = DiscreteLogistic(lo, hi, num_vals)
    log_p = pmf(y, loc, log_scale, logits)  # (V, P)
    total = torch.logsumexp(log_p, dim=0)
    assert torch.allclose(total, torch.zeros_like(total), atol=1e-6), total


def test_mixture_sums_to_one():
    num_vals = 4096
    lo, hi, bin_width = normalised_bounds(num_vals)
    loc = torch.tensor([[lo, (lo + hi) / 2, hi + 0.5]], dtype=torch.float64)
    log_scale = torch.tensor([[math.log(bin_width), math.log(50 * bin_width), 0.0]], dtype=torch.float64)
    logits = torch.tensor([[0.3, -1.0, 2.0]], dtype=torch.float64)
    y = lo + torch.arange(num_vals, dtype=torch.float64)[:, None] * bin_width

    log_p = DiscreteLogistic(lo, hi, num_vals)(y, loc, log_scale, logits)
    assert abs(torch.logsumexp(log_p, dim=0).item()) < 1e-6


def test_matches_reference_float32():
    """Narrow bins near the centre of wide distributions: CDF differences cancel
    badly in float32, so this checks the stable formula."""
    num_vals = 65536
    lo, hi, bin_width = normalised_bounds(num_vals)
    g = torch.Generator().manual_seed(0)
    n, k = 2000, 3
    loc = lo + (hi - lo) * torch.rand(n, k, generator=g, dtype=torch.float64)
    scale = bin_width * 10 ** (3 * torch.rand(n, k, generator=g, dtype=torch.float64))
    logits = torch.randn(n, k, generator=g, dtype=torch.float64)
    # Data within a few scales of the first component, snapped to the lattice
    y = loc[:, 0] + 3 * scale[:, 0] * (2 * torch.rand(n, generator=g, dtype=torch.float64) - 1)
    y = lo + torch.round((y - lo) / bin_width).clamp(0, num_vals - 1) * bin_width
    # Quantise the inputs first so only the internal arithmetic is being compared
    y, loc, log_scale, logits = (t.float() for t in (y, loc, scale.log(), logits))

    expected = reference_log_prob(y, loc, log_scale.double().exp(), logits, lo, hi, num_vals)
    actual = DiscreteLogistic(lo, hi, num_vals)(y, loc, log_scale, logits)
    assert actual.dtype == torch.float32
    assert torch.allclose(actual.double(), expected, atol=1e-4, rtol=0), (actual.double() - expected).abs().max()


def test_far_tail_matches_reference():
    """Bins with tiny mass must be exact, not a density approximation with a
    range-dependent constant."""
    num_vals = 4096
    lo, hi, bin_width = normalised_bounds(num_vals)
    loc = torch.full((31, 1), lo + 1000 * bin_width, dtype=torch.float64)
    scale = torch.full((31, 1), 0.5 * bin_width, dtype=torch.float64)
    logits = torch.zeros_like(loc)
    # Left tail, where the float64 reference doesn't cancel. Masses down to ~e^-80
    y = loc[:, 0] - torch.arange(10, 41, dtype=torch.float64) * bin_width

    expected = reference_log_prob(y, loc, scale, logits, lo, hi, num_vals)
    actual = DiscreteLogistic(lo, hi, num_vals)(y, loc, scale.log(), logits)
    assert (expected < math.log(1e-5)).all()
    assert torch.allclose(actual, expected, atol=1e-6, rtol=0)


def test_edges_scale_with_bin_width():
    """With a large std, bins are much narrower than any fixed tolerance. Only
    the values at the bounds should take the tail mass."""
    num_vals = 65536
    mean, std = 30000.0, 1e4  # bin width 1e-4 in normalised units
    lo, hi = (0 - mean) / std, (num_vals - 1 - mean) / std
    bin_width = (hi - lo) / (num_vals - 1)
    y = torch.tensor([lo, lo + bin_width, lo + 2 * bin_width, hi - bin_width, hi], dtype=torch.float64)
    loc = y[:, None] + 3 * bin_width
    scale = torch.full_like(loc, 5 * bin_width)
    logits = torch.zeros_like(loc)

    expected = reference_log_prob(y, loc, scale, logits, lo, hi, num_vals)
    actual = DiscreteLogistic(lo, hi, num_vals)(y, loc, scale.log(), logits)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=0)


def test_invariant_to_normalisation():
    """The pmf of the raw integers must not depend on how the data were normalised."""
    num_vals = 4096
    g = torch.Generator().manual_seed(1)
    n, k = 500, 2
    y_raw = torch.randint(0, num_vals, (n,), generator=g).double()
    loc_raw = y_raw[:, None] + 200 * torch.randn(n, k, generator=g, dtype=torch.float64)
    log_scale_raw = math.log(30) + torch.randn(n, k, generator=g, dtype=torch.float64)
    logits = torch.randn(n, k, generator=g, dtype=torch.float64)
    raw = DiscreteLogistic(0.0, num_vals - 1.0, num_vals)(y_raw, loc_raw, log_scale_raw, logits)

    m, s = 1000.0, 300.0
    norm = DiscreteLogistic(-m / s, (num_vals - 1 - m) / s, num_vals)(
        (y_raw - m) / s, (loc_raw - m) / s, log_scale_raw - math.log(s), logits
    )
    assert torch.allclose(raw, norm, atol=1e-7, rtol=1e-12)


def test_batched_bounds_broadcast():
    """Bounds shaped [B, 1, ...] as they come from the dataloader, one set per movie."""
    lo = torch.tensor([-1.0, -2.0]).view(2, 1, 1, 1)
    hi = torch.tensor([3.0, 4.0]).view(2, 1, 1, 1)
    num_vals = torch.tensor([101.0, 301.0]).view(2, 1, 1, 1)
    y = torch.stack([torch.full((1, 4, 4), -1.0), torch.full((1, 4, 4), 4.0)])  # each at a bound
    loc = torch.zeros(2, 1, 4, 4, 2)
    log_scale = torch.zeros_like(loc)
    logits = torch.zeros_like(loc)

    log_p = DiscreteLogistic(lo, hi, num_vals)(y, loc, log_scale, logits)
    assert log_p.shape == y.shape
    # Lower edge of the first movie: log sigmoid((lo + half_bin - loc) / scale)
    half_bin_0 = 0.5 * 4.0 / 100
    assert torch.allclose(log_p[0], F.logsigmoid(torch.tensor(-1.0 + half_bin_0)))
    # Upper edge of the second movie: log(1 - sigmoid((hi - half_bin - loc) / scale))
    half_bin_1 = 0.5 * 6.0 / 300
    assert torch.allclose(log_p[1], F.logsigmoid(-torch.tensor(4.0 - half_bin_1)))


@pytest.mark.parametrize("log_scale", [-25.0, -10.0, 0.0, 10.0])
@pytest.mark.parametrize("loc", [-1e3, 0.0, 1e3])
def test_gradients_finite(loc, log_scale):
    num_vals = 4096
    lo, hi, bin_width = normalised_bounds(num_vals)
    y = torch.tensor([lo, lo + bin_width, 0.0, hi - bin_width, hi])
    means = torch.full((5, 2), loc, requires_grad=True)
    log_scales = torch.full((5, 2), log_scale, requires_grad=True)
    logits = torch.zeros(5, 2, requires_grad=True)

    log_p = DiscreteLogistic(lo, hi, num_vals)(y, means, log_scales, logits)
    assert torch.isfinite(log_p).all()
    log_p.sum().backward()
    for t in (means, log_scales, logits):
        assert torch.isfinite(t.grad).all()


def test_bf16_autocast_computes_in_float32():
    """Under bf16-mixed training the parameters arrive in bf16; the pmf must still be float32-accurate."""
    num_vals = 65536
    lo, hi, bin_width = normalised_bounds(num_vals)
    g = torch.Generator().manual_seed(2)
    n = 1000
    loc = (lo + (hi - lo) * torch.rand(n, 1, generator=g)).bfloat16()
    log_scale = (math.log(bin_width) + 6 * torch.rand(n, 1, generator=g)).bfloat16()
    logits = torch.zeros(n, 1).bfloat16()
    y = lo + torch.randint(0, num_vals, (n,), generator=g).float() * bin_width

    pmf = DiscreteLogistic(lo, hi, num_vals)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = pmf(y, loc, log_scale, logits)
    expected = pmf(y.double(), loc.double(), log_scale.double(), logits.double())
    assert actual.dtype == torch.float32
    # Far-tail log probabilities are large, so allow float32's relative error there
    assert torch.allclose(actual.double(), expected, atol=1e-4, rtol=1e-5)
