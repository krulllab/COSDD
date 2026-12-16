import torch
from torch import nn
import torch.nn.functional as F
from .utils import checkpoint

from .nn import Conv
from .probability_density_functions import DiscreteLogistic
from .noise_params import per_sample, default_signal_noise_params


def softplus(x, beta=1):
    return 1/beta * torch.log(1 + torch.exp(beta * x))


class SDecoder(nn.Module):
    """Simple network for predicting noisy image from the signal code.
    Args:
        colour_channels (int): Number of colour channels in the target image.
        s_code_channels (int): Number of channels in the input signal code.
        n_filters (int): Number of filters in the convolutional layers.
        n_layers (int): Number of layers in the network.
        kernel_size (int): Size of the convolutional kernel.
        discretised (bool): Whether the loss is a discretised logistic's negative log
            likelihood of the data, rather than MSE.
        predict_scale (bool): Whether the network also outputs the discretised logistic's
            log scale, as `colour_channels` more channels. Otherwise the scale comes from
            each movie's noise parameters (see `loss`). Needs `discretised`.
        checkpointed (bool): Whether to use activation checkpointing in the forward pass.
        dimensions (int): Dimensionality of the data (1, 2 or 3)
    """

    def __init__(
        self,
        colour_channels,
        s_code_channels,
        n_filters=64,
        n_layers=4,
        kernel_size=3,
        discretised=False,
        predict_scale=False,
        checkpointed=False,
        dimensions=2,
    ):
        super().__init__()
        self.checkpointed = checkpointed
        self.discretised = discretised
        if predict_scale and not discretised:
            raise ValueError("A predicted scale is only used by the discretised loss (`discretised=True`)")
        self.predict_scale = predict_scale
        self.colour_channels = colour_channels
        if n_layers < 2:
            raise ValueError("n_layers must be greater than 2")

        self.net = nn.ModuleList()
        self.net.append(
            nn.Sequential(
                Conv(
                    s_code_channels,
                    n_filters,
                    kernel_size,
                    padding=kernel_size // 2,
                    padding_mode="reflect",
                    dimensions=dimensions,
                ),
                nn.ReLU(),
            )
        )
        for _ in range(n_layers - 2):
            self.net.append(
                nn.Sequential(
                    Conv(
                        n_filters,
                        n_filters,
                        kernel_size,
                        padding=kernel_size // 2,
                        padding_mode="reflect",
                        dimensions=dimensions,
                    ),
                    nn.ReLU(),
                )
            )
        self.net.append(
            Conv(
                n_filters,
                colour_channels * (2 if predict_scale else 1),
                kernel_size,
                padding=kernel_size // 2,
                padding_mode="reflect",
                dimensions=dimensions,
            )
        )

    @property
    def uses_noise_table(self):
        """Whether the loss takes its scale from each movie's noise parameters."""
        return self.discretised and not self.predict_scale

    def forward(self, s_code, return_log_scale=False):
        """The signal estimate. With `return_log_scale`, also the predicted log scale
        (None unless `predict_scale`)."""
        for i, layer in enumerate(self.net):
            if i % 2 == 0 and self.checkpointed:
                s_code = checkpoint(
                    layer,
                    s_code,
                    use_reentrant=False,
                )
            else:
                s_code = layer(s_code)
        if self.predict_scale:
            s_hat, log_scale = s_code.split(self.colour_channels, dim=1)
        else:
            s_hat, log_scale = s_code, None
        return (s_hat, log_scale) if return_log_scale else s_hat

    def loss(
        self, x, s_hat, data_min=None, data_max=None, num_vals=None, log_slope=None, intercept=None, log_scale=None
    ):
        """Returns the per-pixel loss and the log scale used (None when not discretised).

        `log_slope` and `intercept` [B] are each movie's noise parameters, trained by this loss.
        With `predict_scale`, `log_scale` is the predicted log scale from `forward` and they're unused.
        """
        if self.predict_scale:
            assert log_scale is not None, "A signal decoder that predicts its scale needs `log_scale`"
            discrete_logistic_pmf = DiscreteLogistic(min_bound=data_min, max_bound=data_max, num_vals=num_vals)
            # The pmf works in float32 and clamps the log scale from below
            s_hat = s_hat[..., None]
            log_scale = log_scale.float()[..., None]
            loss = -discrete_logistic_pmf(x, s_hat, log_scale, torch.ones_like(s_hat))
        elif self.discretised:
            discrete_logistic_pmf = DiscreteLogistic(min_bound=data_min, max_bound=data_max, num_vals=num_vals)
            log_slope, intercept = default_signal_noise_params(x, log_slope, intercept)
            log_slope = per_sample(log_slope, s_hat.ndim)
            intercept = per_sample(intercept, s_hat.ndim)
            # The squared scale is linear in the (detached) signal:
            #   var = exp(log_slope) * (s - intercept)
            # made positive with a softplus whose elbow is the variance of one
            # intensity level, level**2, so it only acts where the noise is
            # about one level wide, finer than the data can resolve:
            #   var = level**2 * softplus(exp(log_slope) * (s - intercept) / level**2)
            level_var = ((data_max - data_min) / (num_vals - 1)) ** 2
            linear_var = torch.exp(log_slope) * (s_hat.detach().float() - intercept)
            var = level_var * F.softplus(linear_var / level_var)
            # Clamped so that a pixel far below the intercept gives a large but finite loss
            log_scale = 0.5 * torch.log(torch.clamp(var, min=torch.finfo(var.dtype).tiny))
            # Add mixture dimension even though we're only using one component
            s_hat = s_hat[..., None]
            log_scale = log_scale[..., None]
            mixture_logits = torch.ones_like(s_hat)
            loss = -discrete_logistic_pmf(x, s_hat, log_scale, mixture_logits)
        else:
            log_scale = None
            loss = F.mse_loss(x, s_hat, reduction="none")

        return loss, log_scale
