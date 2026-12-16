import torch
from torch import nn
import torch.nn.functional as F


# The discretised noise model's scales are exp(log_scale), with log_scale clamped
# below this to keep exp(-log_scale) finite. A scale of exp(-20) is far narrower
# than an intensity level for any realistic data.
MIN_LOG_SCALE = -20.0


def log_logistic_pdf(x, loc, scale):
    z = (x - loc) / scale
    # log(e^-z / (1 + e^-z)^2), written so that it doesn't overflow for large |z|
    return -z - torch.log(scale) - 2 * F.softplus(-z)


class _DiscreteMixture(nn.Module):
    """Mixture of discretised distributions, as in PixelCNN++ (Salimans et al. 2017).

    Support is `num_vals` evenly spaced values from `min_bound` to `max_bound`.
    Each value takes the component's mass over its bin, with the bins at
    the bounds extended to +-infinity so that clipped (saturated) values take
    the tail mass. The bounds can be given in normalised units; everything
    here is relative to the bin width, so no constants assume a data range.

    Subclasses give the log masses of a standardised component below `upper`
    (`_log_cdf`), above `lower` (`_log_sf`) and between them (`_log_bin_mass`),
    where `width = upper - lower` is the bin width in units of the scale.

    Args:
        min_bound, max_bound, num_vals (float or torch.Tensor): broadcastable
            against the data `y` passed to forward.
    """

    min_log_scale = MIN_LOG_SCALE

    def __init__(self, min_bound, max_bound, num_vals):
        super().__init__()
        # Add component axis
        self.min_bound = torch.as_tensor(min_bound).unsqueeze(-1)
        self.max_bound = torch.as_tensor(max_bound).unsqueeze(-1)
        self.num_vals = torch.as_tensor(num_vals).unsqueeze(-1)

    def forward(self, y, means, log_scales, mixture_logits):
        """Log probability of `y` under the mixture.

        `means`, `log_scales` and `mixture_logits` have the shape of `y` plus
        a trailing mixture component axis.
        """
        # Bin masses can be tiny differences of CDFs, so never compute them in
        # reduced precision, even under bf16 autocast.
        dtype = torch.promote_types(y.dtype, torch.float32)
        with torch.autocast(device_type=y.device.type, enabled=False):
            y = y.to(dtype).unsqueeze(-1)
            means = means.to(dtype)
            log_scales = log_scales.to(dtype).clamp(min=self.min_log_scale)
            mixture_logits = mixture_logits.to(dtype)
            min_bound = self.min_bound.to(y.device, dtype)
            max_bound = self.max_bound.to(y.device, dtype)
            num_vals = self.num_vals.to(y.device, dtype)

            half_bin = 0.5 * (max_bound - min_bound) / (num_vals - 1)
            inv_scales = torch.exp(-log_scales)
            centered_y = y - means
            upper = inv_scales * (centered_y + half_bin)
            lower = inv_scales * (centered_y - half_bin)
            # upper - lower, computed directly rather than by subtraction so it keeps its precision
            width = 2 * half_bin * inv_scales

            log_cdf_upper = self._log_cdf(upper)
            log_sf_lower = self._log_sf(lower)
            log_bin_mass = self._log_bin_mass(lower, upper, width, log_cdf_upper, log_sf_lower)

            # Tolerances are half a bin, so they scale with the data
            is_min = y < min_bound + half_bin
            is_max = y > max_bound - half_bin
            log_probs = torch.where(
                is_min, log_cdf_upper, torch.where(is_max, log_sf_lower, log_bin_mass)
            )

            log_probs = log_probs + F.log_softmax(mixture_logits, dim=-1)
            return torch.logsumexp(log_probs, dim=-1)


class DiscreteLogistic(_DiscreteMixture):
    """Mixture of discretised logistic distributions. See `_DiscreteMixture`."""

    @staticmethod
    def _log_cdf(upper):
        # The logistic CDF is sigmoid, so log P(Y <= upper) = log sigmoid(upper)
        return -F.softplus(-upper)

    @staticmethod
    def _log_sf(lower):
        # log P(Y > lower) = log(1 - sigmoid(lower))
        return -F.softplus(lower)

    @staticmethod
    def _log_bin_mass(lower, upper, width, log_cdf_upper, log_sf_lower):
        # sigmoid(u) - sigmoid(l) = sigmoid(u) * (1 - sigmoid(l)) * (1 - exp(l - u)),
        # which, unlike the difference itself, doesn't lose precision when
        # the bin is narrow compared to the scale or far out in a tail.
        log_width_term = torch.log(
            torch.clamp(-torch.expm1(-width), min=torch.finfo(width.dtype).tiny)
        )
        return log_cdf_upper + log_sf_lower + log_width_term
