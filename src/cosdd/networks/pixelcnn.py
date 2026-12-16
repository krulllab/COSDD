import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from .nn import PixelCNNLayers as Layers
from .nn import Conv
from .utils import sample_mixture_model
from .probability_density_functions import (
    MIN_LOG_SCALE,
    log_normal_pdf,
    log_logistic_pdf,
    DiscreteGaussian,
    DiscreteLogistic,
)

DISCRETE_PMFS = {"gaussian": DiscreteGaussian, "logistic": DiscreteLogistic}
CONTINUOUS_LOG_PDFS = {"gaussian": log_normal_pdf, "logistic": log_logistic_pdf}


class PixelCNN(nn.Module):
    """Autoregressive decoder.

    Causal convolutions are one dimensional, with shape (1, kernel_size).
    To implement veritcal kernels, input is rotated 90 degrees on entry and
    rotated back on exit.

    Each movie's noise can differ (e.g. different detector gains), so the
    network is conditioned on a learned code per movie as well as the latent
    code. The movie's code is the same at every pixel, so it carries nothing
    about the image and doesn't change the receptive field.
    Args:
        colour_channels (int): Number of colour channels in the target image.
        s_code_channels (int): Number of channels in the decoded signal code.
        kernel_size (int): Size of the kernel in the convolutional layers.
        noise_direction (str): Axis along which receptive field runs.
        n_filters (int): Number of filters in the convolutional layers. Choose 'x', 'y', 'z' or 'none'
        n_layers (int): Number of layers.
        n_components (int): Number of components in the predictive mixture model.
        discretised (bool): Whether the mixture is discretised to the data's
            integer values (`DiscreteGaussian`/`DiscreteLogistic`), or continuous.
        distribution (str): Mixture components, 'gaussian' or 'logistic'.
        dequantise (bool): Whether the (continuous) mixture is fitted to data
            dequantised with uniform noise, which the Hub applies.
        gated (int): Whether to use gated activations (A. Oord 2016).
        checkpointed (bool): Whether to use activation checkpointing in the forward pass.
        dimensions (int): Dimensionality of the data (1, 2 or 3)
        embedding_dim (int): Length of each movie's code.

    """

    def __init__(
        self,
        colour_channels,
        s_code_channels,
        kernel_size,
        noise_direction="x",
        n_filters=64,
        n_layers=4,
        n_components=5,
        discretised=False,
        distribution="gaussian",
        dequantise=False,
        gated=False,
        checkpointed=False,
        dimensions=2,
        embedding_dim=4,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        noise_direction = noise_direction.lower()
        assert noise_direction in ("x", "y", "z", "none")
        self.n_components = n_components
        self.colour_channels = colour_channels
        self.noise_direction = noise_direction
        if distribution not in DISCRETE_PMFS:
            raise ValueError(f"`distribution` must be one of {list(DISCRETE_PMFS)}, not {distribution!r}")
        if dequantise and discretised:
            raise ValueError("Only continuous noise models are dequantised")
        self.discretised = discretised
        self.distribution = distribution
        self.dequantise = dequantise

        if noise_direction == 'none':
            kernel_size = 1

        # Uses grouped convolutions to ensure that each colour channel is
        # processed separately.
        if n_filters % colour_channels != 0:
            n_filters += colour_channels - (n_filters % colour_channels)

        self.layers = Layers(
            colour_channels=colour_channels,
            s_code_channels=s_code_channels + embedding_dim,
            kernel_size=kernel_size,
            n_filters=n_filters,
            n_layers=n_layers,
            direction=noise_direction,
            gated=gated,
            checkpointed=checkpointed,
            dimensions=dimensions,
        )

        c_out = n_components * colour_channels * 3
        self.out_conv = Conv(
            in_channels=n_filters,
            out_channels=c_out,
            kernel_size=1,
            groups=colour_channels,
            dimensions=dimensions,
        )

    def forward(self, x, s_code, embedding=None):
        """Mixture parameters, in (normalised) data units, for each pixel of x.

        Args:
            x: Data in (normalised) data units. [B, C, *spatial]
            s_code: Latent code. [B, s_code_channels, *spatial]
            embedding: Each movie's code, [B, embedding_dim]. Defaults to zeros.
        """
        if embedding is None:
            embedding = s_code.new_zeros(s_code.shape[0], self.embedding_dim)
        # Constant over space, so the conditioning carries nothing between pixels
        spatial = s_code.shape[2:]
        embedding = embedding.to(s_code.dtype).reshape(*embedding.shape, *[1] * len(spatial))
        embedding = embedding.expand(-1, -1, *spatial)
        out = self.layers(x, torch.cat([s_code, embedding], dim=1))

        return self.out_conv(out)

    def extract_params(self, params):
        logits = params[:, 0::3].unfold(1, self.n_components, self.n_components)
        loc = params[:, 1::3].unfold(1, self.n_components, self.n_components)
        log_scale = params[:, 2::3].unfold(1, self.n_components, self.n_components)
        return logits, loc, log_scale

    def loglikelihood(self, x, params, data_min=None, data_max=None, num_vals=None):
        logits, loc, log_scale = self.extract_params(params)
        if self.discretised:
            pmf = DISCRETE_PMFS[self.distribution](min_bound=data_min, max_bound=data_max, num_vals=num_vals)
            log_p = pmf(x, loc, log_scale, logits)
        else:
            scale = self.scales(log_scale)
            logits = nn.functional.log_softmax(logits, dim=-1)
            log_p_per_component = CONTINUOUS_LOG_PDFS[self.distribution](x[..., None], loc, scale)
            log_weighted_p_per_component = logits + log_p_per_component
            log_p = torch.logsumexp(log_weighted_p_per_component, dim=-1)
        return log_p

    @staticmethod
    def scales(log_scale):
        """The components' scales from the network's `log_scale` outputs, as `loglikelihood` uses them.

        Every noise model uses exp scales, clamped as the discretised pmfs clamp them,
        so that the variants of the noise model differ only in their distribution.
        """
        return torch.exp(log_scale.clamp(min=MIN_LOG_SCALE))

    @torch.no_grad()
    def sample(self, s_code, embedding=None, data_min=None, data_max=None, num_vals=None):
        """Samples images, one pixel at a time along the noise direction.

        Discretised models need the data's bounds, as passed to `loglikelihood`,
        and their samples are on the data's lattice of values.
        """
        if self.discretised:
            if data_min is None or data_max is None or num_vals is None:
                raise ValueError("Sampling a discretised noise model needs `data_min`, `data_max` and `num_vals`")
            bounds = (data_min, data_max, num_vals)
        else:
            bounds = None
        image = torch.zeros(
            s_code.shape[0], self.colour_channels, *s_code.shape[2:], device=s_code.device
        )

        def sample_pixels(params):
            logweights, loc, log_scale = self.extract_params(params.float())
            return sample_mixture_model(
                logweights, loc, self.scales(log_scale), distribution=self.distribution, bounds=bounds
            )

        if self.noise_direction == "x":
            for i in tqdm(range(s_code.shape[-1]), bar_format="{l_bar}{bar}|"):
                params = self(image[..., : i + 1], s_code[..., : i + 1], embedding)
                image[..., i : i + 1] = sample_pixels(params[..., i : i + 1])
        elif self.noise_direction == "y":
            for i in tqdm(range(s_code.shape[-2]), bar_format="{l_bar}{bar}|"):
                params = self(image[..., : i + 1, :], s_code[..., : i + 1, :], embedding)
                image[..., i : i + 1, :] = sample_pixels(params[..., i : i + 1, :])
        elif self.noise_direction == "z":
            for i in tqdm(range(s_code.shape[-3]), bar_format="{l_bar}{bar}|"):
                params = self(image[..., : i + 1, :, :], s_code[..., : i + 1, :, :], embedding)
                image[..., i : i + 1, :, :] = sample_pixels(params[..., i : i + 1, :, :])

        return image
