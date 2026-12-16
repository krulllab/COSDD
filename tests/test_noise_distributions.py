"""The logistic density, sampling the noise models, and the Gaussian noise model being unchanged."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import AffineTransform, SigmoidTransform, TransformedDistribution, Uniform

from cosdd.models.pixelcnn import PixelCNN
from cosdd.models.probability_density_functions import DiscreteLogistic, log_logistic_pdf
from cosdd.models.utils import sample_mixture_model

from test_discrete_logistic import normalised_bounds


def lattice(lo, hi, num_vals):
    """Every value of the support, as (V, 1) so it broadcasts against (P, K) parameters."""
    bin_width = (hi - lo) / (num_vals - 1)
    return lo + torch.arange(num_vals, dtype=torch.float64)[:, None] * bin_width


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


def test_discretised_samples_follow_pmf():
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
        expand(logits), expand(loc), expand(scale), distribution="logistic",
        bounds=(torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64), num_vals),
    )
    index = (samples - lo) / bin_width
    assert torch.allclose(index, index.round(), atol=1e-9)
    assert index.min() >= 0 and index.max() <= num_vals - 1

    frequencies = torch.bincount(index.round().long(), minlength=num_vals).double() / n
    log_pmf = DiscreteLogistic(lo, hi, num_vals)(lattice(lo, hi, num_vals), loc[None], scale.log()[None], logits[None])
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


def make_pixelcnn(discretised):
    torch.manual_seed(0)
    return PixelCNN(colour_channels=1, s_code_channels=4, kernel_size=5, n_filters=8, n_layers=2,
                    n_components=3, discretised=discretised)


def test_gaussian_noise_model_unchanged():
    """The continuous noise model is a mixture of Gaussians with softplus scales, as before
    the discretised model was added, so models trained before then behave the same."""
    model = make_pixelcnn(discretised=False)
    x = torch.randn(2, 1, 8, 8)
    params = model(x, torch.randn(2, 4, 8, 8))
    logits, loc, log_scale = model.extract_params(params)
    scale = F.softplus(log_scale)
    log_p_components = -torch.log(scale) - 0.5 * math.log(2 * math.pi) - 0.5 * ((x[..., None] - loc) / scale) ** 2
    expected = torch.logsumexp(F.log_softmax(logits, -1) + log_p_components, -1)
    assert torch.allclose(model.loglikelihood(x, params), expected, atol=1e-5)


def test_discretised_noise_model_needs_bounds():
    model = make_pixelcnn(discretised=True)
    x = torch.randn(1, 1, 8, 8)
    params = model(x, torch.randn(1, 4, 8, 8))
    with pytest.raises(ValueError, match="data_min"):
        model.loglikelihood(x, params)
    with pytest.raises(ValueError, match="data_min"):
        model.sample(torch.randn(1, 4, 8, 8))


def test_discretised_pixelcnn_samples_on_lattice():
    model = make_pixelcnn(discretised=True)
    lo, hi, num_vals = torch.tensor(-1.0), torch.tensor(2.0), torch.tensor(31.0)
    samples = model.sample(torch.randn(2, 4, 8, 8), data_min=lo, data_max=hi, num_vals=num_vals)
    index = (samples - lo) / ((hi - lo) / (num_vals - 1))
    assert torch.allclose(index, index.round(), atol=1e-4)
    assert samples.min() >= lo - 1e-6 and samples.max() <= hi + 1e-6
