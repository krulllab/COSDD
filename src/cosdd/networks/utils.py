import contextlib
import math
from numbers import Number

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.distributions import Categorical
import numpy as np
import matplotlib.pyplot as plt


# (state, recomputing) for the checkpointed segment currently running, or None.
# A module-level global rather than thread-local because recomputation runs on
# the autograd thread, not the thread that ran the forward pass.
_active_checkpoint = None


@contextlib.contextmanager
def _checkpoint_segment(state, recomputing):
    global _active_checkpoint
    previous = _active_checkpoint
    _active_checkpoint = (state, recomputing)
    try:
        yield
    finally:
        _active_checkpoint = previous


def _checkpoint_contexts():
    # Called once per checkpoint call, so the forward pass and its later
    # recomputation share `state` and nothing else does.
    state = {}
    return _checkpoint_segment(state, False), _checkpoint_segment(state, True)


def checkpoint(fn, *args, **kwargs):
    """Non-reentrant activation checkpointing that modules can detect.

    Modules with side effects in their forward pass (e.g. BatchRenorm updating
    running statistics) call `checkpoint_context()` to find out whether they
    are being recomputed, and to share values between the two passes.
    """
    if kwargs.setdefault("use_reentrant", False):
        raise ValueError("Only non-reentrant checkpointing is supported")
    return torch.utils.checkpoint.checkpoint(
        fn, *args, context_fn=_checkpoint_contexts, **kwargs
    )


def checkpoint_context():
    """Returns (state, recomputing) inside a `checkpoint` segment, else None."""
    return _active_checkpoint


class Rotate90(nn.Module):
    def __init__(self, k, dims):
        super().__init__()
        self.k = k
        self.dims = dims

    def forward(self, x, s_code):
        x = torch.rot90(x, k=self.k, dims=self.dims)
        s_code = torch.rot90(s_code, k=self.k, dims=self.dims)
        return x, s_code


def sample_mixture_model(logweights, loc, scale, distribution="gaussian", bounds=None):
    """Samples a mixture of Gaussians or logistics over the trailing component axis.

    With `bounds` (min, max, num_vals), broadcastable against the samples, samples
    are snapped to the nearest of the `num_vals` values from min to max. This samples
    the discretised mixture exactly, as its edge bins take the tail mass beyond the bounds.
    """
    component = Categorical(logits=logweights).sample()[..., None]
    loc = torch.gather(loc, -1, component)[..., 0]
    scale = torch.gather(scale, -1, component)[..., 0]
    if distribution == "gaussian":
        sample = loc + scale * torch.randn_like(loc)
    elif distribution == "logistic":
        u = torch.rand_like(loc).clamp(torch.finfo(loc.dtype).tiny, 1 - torch.finfo(loc.dtype).eps)
        sample = loc + scale * (torch.log(u) - torch.log1p(-u))
    else:
        raise ValueError(f"Unknown distribution {distribution!r}")
    if bounds is not None:
        data_min, data_max, num_vals = bounds
        bin_width = (data_max - data_min) / (num_vals - 1)
        index = torch.round((sample - data_min) / bin_width)
        last = torch.as_tensor(num_vals - 1, dtype=index.dtype, device=index.device)
        index = torch.minimum(torch.clamp(index, min=0), last)
        sample = data_min + index * bin_width
    return sample


def interleave(tensor1, tensor2):
    """
    Interleaves two tensors along the channel dimension.

    Args:
        tensor1 (torch.Tensor): The first input tensor.
        tensor2 (torch.Tensor): The second input tensor.

    Returns:
        torch.Tensor: The interleaved tensor.

    Raises:
        AssertionError: If the shapes of tensor1 and tensor2 do not match.
    """
    assert tensor1.shape == tensor2.shape,  f"{tensor1.shape}, {tensor2.shape}"

    result = torch.stack((tensor1, tensor2), dim=2)

    N, C = result.shape[:2]
    result = result.reshape(N, 2 * C, *result.shape[3:])

    return result


def get_padded_size(size, n_downsc):
    """
    Calculates the necessary padded size of an image for a number of downscaling steps.

    Args:
        size (tuple): The desired size of the image as a tuple of (height, width).
        n_downsc (int): The number of downscaling steps.

    Returns:
        tuple: The padded size of the image as a tuple of (padded_height, padded_width).
    """
    dwnsc = [2 ** d for d in n_downsc]
    padded_size = [((s - 1) // d + 1) * d for s, d in zip(size, dwnsc)]

    return padded_size


def spatial_pad_crop(x, target_size):
    """
    Pads or crops the input tensor `x` to match the target size.

    Args:
        x (torch.Tensor): The input tensor to be padded or cropped.
        target_size (tuple): The target size to match.

    Returns:
        torch.Tensor: The padded or cropped tensor.
    """
    x_size = x.size()[2:]
    delta = [ts - xs for ts, xs in zip(target_size, x_size)]
    crop_delta = [(abs(d) // 2, abs(d) // 2 + abs(d) % 2) if d < 0 else (0, 0) for d in delta]
    pad_delta = [(d // 2, d // 2 + d % 2) if d > 0 else (0, 0) for d in delta]
    
    pad = []
    for d in reversed(pad_delta):
        pad.append(d[0])
        pad.append(d[1])
    x = nn.functional.pad(x, pad)
    x_size = x.size()[2:]
    crop = [slice(0, x.size(0)), slice(0,  x.size(1))]
    crop += [slice(d[0], xs - d[1]) for d, xs in zip(crop_delta, x_size)]
    return x[tuple(crop)]


def _to_4tuple(value, name):
    """Normalize an int/float-or-4-tuple argument into a 4-tuple."""
    if isinstance(value, Number):
        return (value, value, value, value)
    value = tuple(value)
    assert len(value) == 4, f"{name} must be a number or a 4-tuple, got {value!r}"
    return value


def _interp1d_along_dim(x, dim, out_size, align_corners):
    """
    Apply 1D linear interpolation along a single dimension `dim` of an
    arbitrary-rank tensor `x`, leaving all other dimensions untouched.

    This works by moving `dim` to the end, flattening every other dimension
    into a single "batch" axis, running ``F.interpolate(..., mode='linear')``
    (PyTorch's own audited 1D linear interpolation, so all of the
    align_corners / coordinate-mapping edge cases are handled exactly as
    PyTorch handles them), and then undoing the reshape/permute.
    """
    ndim = x.dim()
    if dim < 0:
        dim += ndim

    perm = [d for d in range(ndim) if d != dim] + [dim]
    x_perm = x.permute(perm).contiguous()
    lead_shape = x_perm.shape[:-1]
    in_size = x_perm.shape[-1]

    # F.interpolate(mode='linear') expects shape (N, C, W)
    x_flat = x_perm.reshape(1, -1, in_size)
    out_flat = F.interpolate(
        x_flat, size=out_size, mode="linear", align_corners=align_corners
    )
    out_perm = out_flat.reshape(*lead_shape, out_size)

    inv_perm = [0] * ndim
    for i, p in enumerate(perm):
        inv_perm[p] = i
    return out_perm.permute(inv_perm)


def quadlinear_interpolate(input, size=None, scale_factor=None, align_corners=False):
    """
    Quadrilinear ("quadlinear") interpolation of a tensor's four innermost
    spatial dimensions, extending ``torch.nn.functional.interpolate``'s
    ``linear`` / ``bilinear`` / ``trilinear`` modes (which handle 1, 2, and 3
    spatial dimensions respectively) to 4 spatial dimensions.

    Given an input of shape ``(b, c, t, d, h, w)``, each output value is a
    weighted average of the ``2**4 = 16`` nearest input corners, with weights
    equal to the product of the four per-axis linear-interpolation weights.
    This is mathematically identical to (and numerically matches) applying
    PyTorch's own 1D ``linear`` interpolation successively along each of the
    four axes, which is how this function is implemented -- interpolation
    weights are separable, so nesting the four 1D interpolations produces
    exactly the 16-corner weighted sum, without having to reimplement
    PyTorch's ``align_corners`` / coordinate-mapping logic by hand.

    Args:

        input (Tensor):

            Input tensor of shape ``(b, c, t, d, h, w)``.

        size (int or 4-tuple of int, optional):

            Output spatial size ``(t', d', h', w')``. Mutually exclusive
            with ``scale_factor``.

        scale_factor (float or 4-tuple of float, optional):

            Multiplier for the spatial size of each of the four dimensions.
            Mutually exclusive with ``size``. Output sizes are computed as
            ``floor(input_size * scale_factor)``, matching
            ``nn.functional.interpolate``'s default behavior.

        align_corners (bool, optional):

            Same meaning as in ``nn.functional.interpolate``: if ``True``,
            the corner pixels of input and output are aligned, preserving
            values at the corners. Default: ``False``.

    Returns:

        Tensor of shape ``(b, c, t', d', h', w')``.
    """
    assert input.dim() == 6, (
        "quadlinear_interpolate expects a 6D tensor of shape "
        f"(b, c, t, d, h, w), got shape {tuple(input.shape)}"
    )
    assert (size is None) != (scale_factor is None), (
        "Exactly one of `size` or `scale_factor` must be specified"
    )

    in_sizes = input.shape[2:]

    if size is not None:
        out_sizes = _to_4tuple(size, "size")
        out_sizes = tuple(int(s) for s in out_sizes)
    else:
        scale_factors = _to_4tuple(scale_factor, "scale_factor")
        out_sizes = tuple(
            int(math.floor(in_sizes[i] * scale_factors[i])) for i in range(4)
        )

    output = input
    # Interpolate each of the four spatial dims (2, 3, 4, 5) in turn. Order
    # doesn't matter mathematically since the operation is separable.
    for axis, out_size in zip((2, 3, 4, 5), out_sizes):
        if out_size == output.shape[axis]:
            continue
        output = _interp1d_along_dim(output, axis, out_size, align_corners)

    return output


class LinearUpsample(nn.Module):
    """
    Upsamples the input tensor `x` using linear/bilinear/trilinear interpolation.

    Args:
        x (torch.Tensor): The input tensor to be upsampled.
        scale_factor (int or tuple): The scale factor for the upsampling operation.

    Returns:
        torch.Tensor: The upsampled tensor.
    """
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor
        self.modes = {1: 'linear', 2: 'bilinear', 3: 'trilinear'}

    def forward(self, x):
        d = x.dim() - 2
        if d <= 3:
            mode = self.modes[d]
            return nn.functional.interpolate(x, scale_factor=self.scale_factor, mode=mode)
        elif d == 4:
            return quadlinear_interpolate(x, scale_factor=self.scale_factor)


def plot_to_image(figure):
    """Converts the matplotlib plot specified by 'figure' to a PNG image and
    returns it. The supplied figure is closed and inaccessible after this call."""
    canvas = figure.canvas
    width, height = canvas.get_width_height()
    canvas.draw()
    image = (
        np.frombuffer(canvas.buffer_rgba(), dtype="uint8")
        .reshape(height, width, 4)
        .transpose(2, 0, 1)
    )
    image = image / 255
    plt.close(figure)
    return image


class BatchRenorm(nn.Module):
    """Batch Renormalization layer for inputs of shape (N, C, *).

    Args:
        num_features: number of channels C (size of dim=1 of the input).
        eps: numerical-stability term added under the square root when
            computing the standard deviation.
        momentum: update rate ``alpha`` for the running mean/std
            (``running = running + alpha * (batch - running)``, matching
            the paper's notation; NOT the ``1 - alpha`` convention used
            by nn.BatchNorm).
        affine: if True, apply a learnable per-channel affine transform
            (gamma, beta) after normalization, as in standard batchnorm.
        r_max: final maximum value for r (and 1/r_max is the minimum).
        d_max: final maximum absolute value for d.
        warmup_steps: number of initial training steps during which
            r_max/d_max are held at (1, 0), i.e. the layer behaves as
            plain batchnorm while the running statistics stabilize.
        r_max_steps: training step at which r_max linearly reaches its
            final value (ramp starts at warmup_steps).
        d_max_steps: training step at which d_max linearly reaches its
            final value (ramp starts at warmup_steps).

    Shape:
        Input: (N, C, *) for any number of trailing dimensions.
        Output: same shape as input.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.01,
        affine: bool = True,
        r_max: float = 3.0,
        d_max: float = 5.0,
        warmup_steps: int = 50,
        r_max_steps: int = 40000,
        d_max_steps: int = 25000,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

        self.r_max_final = r_max
        self.d_max_final = d_max
        self.warmup_steps = warmup_steps
        self.r_max_steps = r_max_steps
        self.d_max_steps = d_max_steps

        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        # Running mean / std (note: std, not var -- the paper's
        # recursion is defined directly on sigma).
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_std", torch.ones(num_features))
        self.register_buffer(
            "num_batches_tracked", torch.tensor(0, dtype=torch.long)
        )

    def _current_r_max(self) -> float:
        t = self.num_batches_tracked.item()
        if t <= self.warmup_steps:
            return 1.0
        if t >= self.r_max_steps:
            return self.r_max_final
        progress = (t - self.warmup_steps) / (self.r_max_steps - self.warmup_steps)
        return 1.0 + progress * (self.r_max_final - 1.0)

    def _current_d_max(self) -> float:
        t = self.num_batches_tracked.item()
        if t <= self.warmup_steps:
            return 0.0
        if t >= self.d_max_steps:
            return self.d_max_final
        progress = (t - self.warmup_steps) / (self.d_max_steps - self.warmup_steps)
        return progress * self.d_max_final

    def _reduce_dims(self, x: torch.Tensor):
        # All dims except the channel dim (dim=1): batch dim + any
        # trailing spatial/sequence dims.
        return [0] + list(range(2, x.dim()))

    def _reshape_for_broadcast(self, t: torch.Tensor, ndim: int) -> torch.Tensor:
        # (C,) -> (1, C, 1, 1, ...) matching input rank.
        shape = [1, self.num_features] + [1] * (ndim - 2)
        return t.reshape(shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 2 or x.size(1) != self.num_features:
            raise ValueError(
                f"expected input of shape (N, {self.num_features}, *), got {tuple(x.shape)}"
            )

        ndim = x.dim()

        if not self.training:
            mean = self._reshape_for_broadcast(self.running_mean, ndim)
            std = self._reshape_for_broadcast(self.running_std, ndim)
            x_hat = (x - mean) / std
        else:
            reduce_dims = self._reduce_dims(x)

            batch_mean = x.mean(dim=reduce_dims)
            batch_var = x.var(dim=reduce_dims, unbiased=False)
            batch_std = torch.sqrt(batch_var + self.eps)

            ctx = checkpoint_context()
            if ctx is not None and ctx[1]:
                # Recomputation under activation checkpointing. The running
                # statistics were already updated by the original forward
                # pass, so reuse the r and d it used instead of recomputing
                # them from the updated statistics, and don't update again.
                r, d = ctx[0][id(self)].pop(0)
            else:
                running_mean = self.running_mean.to(x.dtype)
                running_std = self.running_std.to(x.dtype)

                r_max = self._current_r_max()
                d_max = self._current_d_max()

                # r, d are computed from batch stats but detached from the
                # autograd graph (stop_gradient in Algorithm 1).
                r = (batch_std.detach() / running_std).clamp(1.0 / r_max, r_max)
                d = ((batch_mean.detach() - running_mean) / running_std).clamp(
                    -d_max, d_max
                )
                if ctx is not None:
                    ctx[0].setdefault(id(self), []).append((r, d))

                # Update running statistics: running += momentum * (batch - running)
                with torch.no_grad():
                    self.running_mean += self.momentum * (
                        batch_mean.detach() - self.running_mean
                    )
                    self.running_std += self.momentum * (
                        batch_std.detach() - self.running_std
                    )
                    self.num_batches_tracked += 1

            mean_b = self._reshape_for_broadcast(batch_mean, ndim)
            std_b = self._reshape_for_broadcast(batch_std, ndim)
            r_b = self._reshape_for_broadcast(r, ndim)
            d_b = self._reshape_for_broadcast(d, ndim)

            x_hat = (x - mean_b) / std_b * r_b + d_b

        if self.affine:
            weight = self._reshape_for_broadcast(self.weight, ndim)
            bias = self._reshape_for_broadcast(self.bias, ndim)
            return x_hat * weight + bias
        return x_hat

    def extra_repr(self) -> str:
        return (
            f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
            f"affine={self.affine}, r_max={self.r_max_final}, d_max={self.d_max_final}, "
            f"warmup_steps={self.warmup_steps}, r_max_steps={self.r_max_steps}, "
            f"d_max_steps={self.d_max_steps}"
        )

