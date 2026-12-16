"""Tier 1: the noise models the AR decoder can use besides the discretised logistic
(see test_discrete_logistic.py), and sampling from all of them."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import AffineTransform, SigmoidTransform, TransformedDistribution, Uniform, Normal

from cosdd.networks.probability_density_functions import (
    DiscreteGaussian,
    DiscreteLogistic,
    log_logistic_pdf,
    log_normal_pdf,
)
from cosdd.networks.utils import sample_mixture_model

from test_discrete_logistic import normalised_bounds


def lattice(lo, hi, num_vals):
    """Every value of the support, as (V, 1) so it broadcasts against (P, K) parameters."""
    bin_width = (hi - lo) / (num_vals - 1)
    return lo + torch.arange(num_vals, dtype=torch.float64)[:, None] * bin_width


def reference_gaussian_log_prob(y, loc, scale, logits, lo, hi, num_vals):
    """Direct float64 CDF differences."""
    y, loc, scale, logits = (t.double() for t in (y, loc, scale, logits))
    half_bin = 0.5 * (hi - lo) / (num_vals - 1)
    y = y.unsqueeze(-1)
    normal = Normal(loc, scale)
    cdf_upper = torch.where(y > hi - half_bin, 1.0, normal.cdf(y + half_bin))
    cdf_lower = torch.where(y < lo + half_bin, 0.0, normal.cdf(y - half_bin))
    log_mass = torch.log(cdf_upper - cdf_lower)
    return torch.logsumexp(log_mass + F.log_softmax(logits, -1), -1)


# ---------------------------------------------------------------- discretised Gaussian


@pytest.mark.parametrize("num_vals", [256, 4096, 65536])
def test_discrete_gaussian_sums_to_one(num_vals):
    lo, hi, bin_width = normalised_bounds(num_vals)
    locs = [lo - 1, lo, lo + 0.37 * bin_width, (lo + hi) / 2, hi, hi + 1]
    # From much narrower than a bin to wider than the range. Bins narrower than about
    # a tenth of a scale use the midpoint approximation, wider ones CDF differences.
    scales = [0.01 * bin_width, bin_width, 30 * bin_width, 3000 * bin_width, 10 * (hi - lo)]
    params = torch.tensor([(l, s) for l in locs for s in scales], dtype=torch.float64)
    loc = params[:, 0, None]  # (P, K=1)
    log_scale = params[:, 1, None].log()
    logits = torch.zeros_like(loc)

    log_p = DiscreteGaussian(lo, hi, num_vals)(lattice(lo, hi, num_vals), loc, log_scale, logits)  # (V, P)
    total = torch.logsumexp(log_p, dim=0)
    assert torch.allclose(total, torch.zeros_like(total), atol=1e-6), total


@pytest.mark.parametrize("num_vals", [256, 65536])
def test_discrete_gaussian_matches_reference_float32(num_vals):
    """Covers both the CDF-difference and the midpoint paths, and both tails."""
    lo, hi, bin_width = normalised_bounds(num_vals)
    g = torch.Generator().manual_seed(0)
    n, k = 2000, 3
    loc = lo + (hi - lo) * torch.rand(n, k, generator=g, dtype=torch.float64)
    scale = bin_width * 10 ** (4 * torch.rand(n, k, generator=g, dtype=torch.float64) - 0.5)
    logits = torch.randn(n, k, generator=g, dtype=torch.float64)
    # Data within 6 scales of the first component, snapped to the lattice
    y = loc[:, 0] + 6 * scale[:, 0] * (2 * torch.rand(n, generator=g, dtype=torch.float64) - 1)
    y = lo + torch.round((y - lo) / bin_width).clamp(0, num_vals - 1) * bin_width
    # Quantise the inputs first so only the internal arithmetic is being compared
    y, loc, log_scale, logits = (t.float() for t in (y, loc, scale.log(), logits))

    expected = reference_gaussian_log_prob(y, loc, log_scale.double().exp(), logits, lo, hi, num_vals)
    actual = DiscreteGaussian(lo, hi, num_vals)(y, loc, log_scale, logits)
    assert actual.dtype == torch.float32
    assert torch.allclose(actual.double(), expected, atol=1e-4, rtol=0), (actual.double() - expected).abs().max()


def test_discrete_gaussian_far_tail_finite():
    """Values tens of scales from the mean, where Phi underflows unless computed in log space."""
    num_vals = 256
    lo, hi, bin_width = normalised_bounds(num_vals)
    y = torch.tensor([lo + 10 * bin_width, (lo + hi) / 2, hi - 10 * bin_width])
    loc = torch.full((3, 1), (lo + hi) / 2) + torch.tensor([[0.0], [40 * bin_width], [0.0]])
    log_scale = torch.full((3, 1), math.log(bin_width))
    log_p = DiscreteGaussian(lo, hi, num_vals)(y, loc, log_scale, torch.zeros(3, 1))
    assert torch.isfinite(log_p).all(), log_p
    assert (log_p < -100).all()


def test_discrete_gaussian_bf16_autocast():
    num_vals = 4096
    lo, hi, bin_width = normalised_bounds(num_vals)
    g = torch.Generator().manual_seed(0)
    # Parameters as a bf16 network would output them
    loc = (lo + (hi - lo) * torch.rand(64, 3, generator=g)).bfloat16()
    log_scale = (math.log(bin_width) + 5 * torch.rand(64, 3, generator=g)).bfloat16()
    logits = torch.zeros(64, 3).bfloat16()
    y = lo + torch.randint(0, num_vals, (64,), generator=g).float() * bin_width
    pmf = DiscreteGaussian(lo, hi, num_vals)
    expected = pmf(y, loc.float(), log_scale.float(), logits.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = pmf(y, loc, log_scale, logits)
    # Computed in float32 despite autocast
    assert actual.dtype == torch.float32
    assert torch.allclose(actual, expected, atol=1e-5), (actual - expected).abs().max()


# ---------------------------------------------------------------- continuous logistic


def test_log_logistic_pdf_matches_reference():
    loc = torch.tensor([0.0, 1.5, -3.0], dtype=torch.float64)
    scale = torch.tensor([1.0, 0.1, 7.0], dtype=torch.float64)
    # Logistic(loc, scale) is loc + scale * logit(U)
    reference = TransformedDistribution(
        Uniform(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
        [SigmoidTransform().inv, AffineTransform(loc=loc, scale=scale)],
    )
    x = torch.tensor([[0.3, 1.4, 10.0], [-5.0, 3.0, -3.0]], dtype=torch.float64)
    assert torch.allclose(log_logistic_pdf(x, loc, scale), reference.log_prob(x), atol=1e-10)


def test_log_logistic_pdf_finite_far_out():
    x = torch.tensor([-1e4, 1e4])
    log_p = log_logistic_pdf(x, torch.zeros(2), torch.ones(2))
    assert torch.isfinite(log_p).all()
    assert torch.allclose(log_p, torch.tensor([-1e4, -1e4]), rtol=1e-4)


# ---------------------------------------------------------------- sampling


@pytest.mark.parametrize("distribution, pmf_class", [("gaussian", DiscreteGaussian), ("logistic", DiscreteLogistic)])
def test_discretised_samples_follow_pmf(distribution, pmf_class):
    """A mixture with mass on both edges: the samples' frequencies match the pmf,
    and every sample is a value of the support."""
    num_vals = 20
    lo, hi, bin_width = normalised_bounds(num_vals, mean_frac=0.3, std_frac=0.25)
    loc = torch.tensor([lo + 1.3 * bin_width, (lo + hi) / 2, hi - 0.4 * bin_width], dtype=torch.float64)
    scale = torch.tensor([1.5, 3.0, 0.7], dtype=torch.float64) * bin_width
    logits = torch.tensor([0.2, -0.5, 0.0], dtype=torch.float64)

    n = 200_000
    torch.manual_seed(0)
    expand = lambda t: t.expand(n, 3)
    samples = sample_mixture_model(
        expand(logits), expand(loc), expand(scale), distribution=distribution,
        bounds=(torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64), num_vals),
    )
    index = (samples - lo) / bin_width
    assert torch.allclose(index, index.round(), atol=1e-9)
    assert index.min() >= 0 and index.max() <= num_vals - 1

    frequencies = torch.bincount(index.round().long(), minlength=num_vals).double() / n
    log_pmf = pmf_class(lo, hi, num_vals)(lattice(lo, hi, num_vals), loc[None], scale.log()[None], logits[None])
    pmf = log_pmf[:, 0].exp()  # (V,)
    assert abs(pmf.sum().item() - 1) < 1e-6
    # Each frequency's standard error is at most sqrt(0.25 / n) ~ 0.0011
    assert torch.allclose(frequencies, pmf, atol=0.005), (frequencies - pmf).abs().max()


@pytest.mark.parametrize("distribution, variance", [("gaussian", 4.0), ("logistic", math.pi**2 / 3 * 4.0)])
def test_continuous_samples_moments(distribution, variance):
    n = 400_000
    torch.manual_seed(0)
    logits = torch.tensor([[0.0, -1e9]]).expand(n, 2)  # All mass on the first component
    loc = torch.tensor([[3.0, -50.0]]).expand(n, 2)
    scale = torch.tensor([[2.0, 1.0]]).expand(n, 2)
    samples = sample_mixture_model(logits, loc, scale, distribution=distribution)
    assert abs(samples.mean().item() - 3.0) < 0.03
    assert abs(samples.var().item() / variance - 1) < 0.02


def test_unknown_distribution_rejected():
    with pytest.raises(ValueError, match="Unknown distribution"):
        sample_mixture_model(torch.zeros(1, 1), torch.zeros(1, 1), torch.ones(1, 1), distribution="laplace")


def test_continuous_densities_agree_on_scale_of_zero_mean_unit_variance():
    """Sanity check of the Gaussian density helper the continuous models share."""
    x = torch.linspace(-3, 3, 7)
    expected = Normal(0.0, 1.0).log_prob(x)
    assert torch.allclose(log_normal_pdf(x, torch.zeros(7), torch.ones(7)), expected, atol=1e-6)
