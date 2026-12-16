"""Tier 1: the signal decoder's noise model and the autoregressive decoder's receptive field
and per-movie noise parameters."""

import math

import pytest
import torch

from cosdd.networks.pixelcnn import PixelCNN
from cosdd.networks.s_decoder import SDecoder

from conftest import discrete_batch


# ---------------------------------------------------------------- signal decoder


def test_s_decoder_loss_without_discretisation():
    sd = SDecoder(colour_channels=1, s_code_channels=4, n_filters=8, discretised=False)
    x = torch.randn(2, 1, 8, 8)
    s_hat = torch.randn(2, 1, 8, 8)
    loss, log_scale = sd.loss(x, s_hat)
    assert loss.shape == x.shape
    assert log_scale is None


def test_s_decoder_discretised_loss_and_gradients():
    torch.manual_seed(0)
    sd = SDecoder(colour_channels=1, s_code_channels=4, n_filters=8, discretised=True)
    batch = discrete_batch((2, 1, 8, 8))
    log_slope = torch.tensor([-2.0, -1.0], requires_grad=True)
    intercept = torch.tensor([-8.0, -5.0], requires_grad=True)
    s_hat = sd(torch.randn(2, 4, 8, 8))
    loss, log_scale = sd.loss(
        batch["x"], s_hat, data_min=batch["min"], data_max=batch["max"],
        num_vals=batch["num_vals"], log_slope=log_slope, intercept=intercept,
    )
    assert loss.shape == batch["x"].shape
    assert torch.isfinite(loss).all() and torch.isfinite(log_scale).all()
    loss.mean().backward()
    for name, p in sd.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    # This loss trains the movies' noise parameters
    for p in (log_slope, intercept):
        assert p.grad is not None and (p.grad != 0).all()


def _log_scale(s_hat, log_slope, intercept, level=0.01):
    """The signal decoder's log scale at signals `s_hat`, for data with intensity levels `level` apart."""
    sd = SDecoder(colour_channels=1, s_code_channels=4, discretised=True)
    shape = s_hat.shape
    full = lambda v: torch.full((shape[0],) + (1,) * (len(shape) - 1), float(v))
    _, log_scale = sd.loss(
        torch.zeros(shape), s_hat, data_min=full(-10), data_max=full(10), num_vals=full(20 / level + 1),
        log_slope=torch.full((shape[0],), float(log_slope)), intercept=torch.full((shape[0],), float(intercept)),
    )
    return log_scale[..., 0]  # drop the mixture component axis


def test_s_decoder_variance_linear_in_signal():
    """Wherever the noise is more than a few intensity levels wide, the squared scale
    is exactly slope * (s - intercept)."""
    s = torch.linspace(-4.0, 6.0, 50, dtype=torch.float64).reshape(1, 1, 5, 10)
    log_slope, intercept = math.log(0.3), -5.0
    log_scale = _log_scale(s, log_slope, intercept)
    expected = 0.5 * torch.log(math.exp(log_slope) * (s - intercept))
    assert torch.allclose(log_scale.double(), expected, rtol=0, atol=1e-6)


def test_s_decoder_variance_positive_below_intercept():
    """The softplus only acts near and below the intercept, keeping the scale finite."""
    s = torch.linspace(-7.0, -4.0, 30).reshape(1, 1, 3, 10)
    log_scale = _log_scale(s, log_slope=math.log(0.3), intercept=-5.0)
    assert torch.isfinite(log_scale).all()
    # Monotonic in the signal: brighter never means less noise
    assert (log_scale.flatten().diff() >= 0).all()


# ---------------------------------------------------------------- AR decoder

LENGTH = 48  # Along the noise direction
AXIS = {"x": -1, "y": -2, "z": -3}


@pytest.mark.parametrize(
    "dimensions, direction",
    [(1, "x"), (2, "x"), (2, "y"), (2, "none"), (3, "x"), (3, "y"), (3, "z"), (4, "x"), (4, "y"), (4, "z")],
)
def test_ar_decoder_receptive_field(dimensions, direction):
    """Each output pixel may only see strictly earlier pixels along the noise
    direction, and nothing along other axes. This is what stops the AR decoder
    modelling signal. Checked with a non-zero movie code, whose
    conditioning channels must not open another path."""
    torch.manual_seed(0)
    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, noise_direction=direction,
        n_filters=16, n_layers=4, n_components=2, dimensions=dimensions,
    )
    axis = AXIS.get(direction, -1)
    shape = [3] * dimensions
    shape[axis] = LENGTH
    x = torch.randn(1, 1, *shape, requires_grad=True)
    s_code = torch.randn(1, 4, *shape)
    position = [1] * dimensions
    position[axis] = LENGTH - 3

    out = model(x, s_code, torch.randn(1, model.embedding_dim))
    out[(0, slice(None), *position)].sum().backward()
    grad = x.grad[0, 0]

    if direction == "none":
        assert (grad == 0).all()
        return
    nonzero = grad.nonzero()
    assert len(nonzero) > 0
    other_axes = [a for a in range(dimensions) if a != axis % dimensions]
    for a in other_axes:
        assert (nonzero[:, a] == position[a]).all(), f"leaks along axis {a}"
    assert (nonzero[:, axis] < position[axis]).all(), "sees the current or later pixels"


def test_ar_decoder_uses_movie_code():
    """Different movie codes give different noise models for the same data and latent code,
    and a code changes the output the same way at every pixel's context."""
    torch.manual_seed(0)
    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, n_filters=16, n_layers=4,
        n_components=2, discretised=True, embedding_dim=3,
    )
    batch = discrete_batch((1, 1, 4, 16))
    s_code = torch.randn(1, 4, 4, 16)
    code_a, code_b = torch.zeros(1, 3), torch.tensor([[1.0, -1.0, 0.5]])

    def log_likelihood(code):
        params = model(batch["x"], s_code, code)
        return model.loglikelihood(batch["x"], params, **{
            "data_min": batch["min"], "data_max": batch["max"], "num_vals": batch["num_vals"]
        })

    assert not torch.allclose(log_likelihood(code_a), log_likelihood(code_b))
    # No code means a zero code
    assert torch.equal(model(batch["x"], s_code), model(batch["x"], s_code, code_a))


@pytest.mark.parametrize("distribution", ["gaussian", "logistic"])
def test_ar_decoder_discretised_samples_on_lattice(distribution):
    torch.manual_seed(0)
    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, noise_direction="x",
        n_filters=16, n_layers=4, n_components=2, discretised=True, distribution=distribution,
        dimensions=2,
    )
    batch = discrete_batch((2, 1, 4, 16))
    samples = model.sample(
        torch.randn(2, 4, 4, 16), data_min=batch["min"], data_max=batch["max"], num_vals=batch["num_vals"]
    )
    bin_width = (batch["max"] - batch["min"]) / (batch["num_vals"] - 1)
    steps = (samples - batch["min"]) / bin_width
    assert torch.allclose(steps, steps.round(), atol=1e-3)
    assert (samples >= batch["min"] - 1e-5).all() and (samples <= batch["max"] + 1e-5).all()


def test_ar_decoder_continuous_samples_need_no_bounds():
    torch.manual_seed(0)
    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, noise_direction="x",
        n_filters=16, n_layers=4, n_components=2, discretised=False, distribution="logistic",
        dimensions=2,
    )
    samples = model.sample(torch.randn(2, 4, 4, 16))
    assert samples.shape == (2, 1, 4, 16)
    assert torch.isfinite(samples).all()


def test_ar_decoder_discretised_sampling_needs_bounds():
    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, n_filters=16,
        n_layers=4, n_components=2, discretised=True, dimensions=2,
    )
    with pytest.raises(ValueError, match="needs `data_min`"):
        model.sample(torch.randn(1, 4, 4, 16))


@pytest.mark.parametrize("discretised", [False, True])
@pytest.mark.parametrize("distribution", ["gaussian", "logistic"])
def test_ar_decoder_loglikelihood_all_noise_models(discretised, distribution):
    torch.manual_seed(0)
    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, n_filters=16, n_layers=4,
        n_components=3, discretised=discretised, distribution=distribution, dimensions=2,
    )
    batch = discrete_batch((2, 1, 4, 16))
    params = model(batch["x"], torch.randn(2, 4, 4, 16))
    log_p = model.loglikelihood(
        batch["x"], params, data_min=batch["min"], data_max=batch["max"], num_vals=batch["num_vals"]
    )
    assert log_p.shape == batch["x"].shape
    assert torch.isfinite(log_p).all()
    if discretised:
        assert (log_p <= 0).all()  # A probability mass
    log_p.sum().backward()


def test_ar_decoder_rejects_bad_noise_model_options():
    kwargs = dict(colour_channels=1, s_code_channels=4, kernel_size=5, dimensions=2)
    with pytest.raises(ValueError, match="distribution"):
        PixelCNN(**kwargs, distribution="laplace")
    with pytest.raises(ValueError, match="dequantised"):
        PixelCNN(**kwargs, discretised=True, dequantise=True)


@pytest.mark.parametrize("discretised", [False, True])
def test_ar_decoder_exp_scales_for_every_noise_model(discretised):
    """All variants read the same scale from the network's output, so they differ only in distribution."""
    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, n_components=1,
        discretised=discretised, distribution="gaussian", dimensions=2,
    )
    log_scale = torch.tensor([-30.0, -1.0, 0.0, 2.0])
    torch.testing.assert_close(model.scales(log_scale), torch.exp(log_scale.clamp(min=-20.0)))


def test_ar_decoder_continuous_loglikelihood_uses_exp_scale():
    from cosdd.networks.probability_density_functions import log_normal_pdf

    model = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, n_components=1,
        discretised=False, distribution="gaussian", dimensions=2,
    )
    x = torch.randn(1, 1, 2, 3)
    loc, log_scale = torch.randn(1, 1, 2, 3), torch.randn(1, 1, 2, 3)
    params = torch.cat([torch.zeros_like(loc), loc, log_scale], dim=1)  # (logit, loc, log scale)
    expected = log_normal_pdf(x, loc, log_scale.exp())
    torch.testing.assert_close(model.loglikelihood(x, params), expected)
