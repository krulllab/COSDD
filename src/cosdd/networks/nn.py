"""
MIT License

Copyright (c) 2019 Andrea Dittadi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F
from .utils import checkpoint

from .utils import Rotate90, interleave, LinearUpsample, BatchRenorm, _to_4tuple


class BatchNorm4d(nn.modules.batchnorm._BatchNorm):
    """
    Batch normalization for four spatial dimensions.

    Extends ``nn.BatchNorm1d`` / ``nn.BatchNorm2d`` / ``nn.BatchNorm3d`` to
    inputs with four spatial dimensions, i.e. tensors of shape ``(b, c, t,
    d, h, w)`` as produced by ``Conv4d`` and consumed by
    ``quadlinear_interpolate``. Per channel, statistics are computed over
    the batch dimension and all four spatial dimensions.

    ``nn.modules.batchnorm._BatchNorm`` already implements ``__init__`` and
    ``forward`` (via ``F.batch_norm``) in a way that doesn't depend on the
    number of spatial dimensions; only ``_check_input_dim`` differs between
    ``BatchNorm1d``/``2d``/``3d``, so that's all that needs overriding here.

    Args:
        num_features (int): Number of channels `c` in the input.
        eps (float, optional): Value added to the denominator for numerical
            stability. Default: 1e-5.
        momentum (float, optional): Value used for the running_mean and
            running_var computation, i.e. the exponential moving average
            factor. Can be set to `None` for a cumulative moving average
            instead. Default: 0.1.
        affine (bool, optional): If `True`, this module has learnable
            per-channel scale and shift parameters. Default: True.
        track_running_stats (bool, optional): If `True`, tracks the running
            mean and variance and uses them in eval mode. If `False`, always
            uses batch statistics, in both training and eval mode.
            Default: True.
    """

    def _check_input_dim(self, input):
        if input.dim() != 6:
            raise ValueError(
                f"expected 6D input (b, c, t, d, h, w), got {input.dim()}D input"
            )


class Conv4d(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        padding_mode="zeros",
        dilation=1,
        groups=1,
        bias=True,
        device=None,
        dtype=None,
        bias_initializer=None,
        kernel_initializer=None,
    ):
        """
        Performs a 4D convolution of the ``(t, z, y, x)`` dimensions of a
        tensor with shape ``(b, c, t, d, h, w)`` with ``k`` filters. The output
        tensor will be of shape ``(b, k, t', d', h', w')``. ``(t', d', h',
        w')`` will be smaller than ``(t, d, h, w)`` if a padding smaller than
        half of the kernel size was chosen.

        Args:

            in_channels (int):

                Number of channels in the input image.

            out_channels (int):

                Number of channels produced by the convolution.

            kernel_size (int or tuple):

                Size of the convolving kernel.

            stride (int or tuple, optional):

                Stride of the convolution. Can be a single int (applied to all
                four dimensions) or a 4-tuple ``(stride_t, stride_d, stride_h,
                stride_w)``. Default: 1

            padding (int, tuple or str, optional):

                Padding added to all four sides of the input. Can be a single
                int, a 4-tuple ``(padding_t, padding_d, padding_h,
                padding_w)``, or one of the strings ``'valid'`` (no padding)
                or ``'same'`` (output has the same shape as the input; only
                supported with stride 1). Default: 0

            padding_mode (string, optional).

                Accepted values `zeros`, `reflect`, `replicate` and
                `circular`. Default: `zeros`

            dilation (int or tuple, optional):

                Spacing between kernel elements. Can be a single int or a
                4-tuple ``(dilation_t, dilation_d, dilation_h, dilation_w)``.
                Default: 1

            groups (int, optional):

                Number of blocked connections from input channels to output
                channels. ``in_channels`` and ``out_channels`` must both be
                divisible by ``groups``. Default: 1

            bias (bool, optional):

                If ``True``, adds a learnable bias to the output. A single
                bias is added once per output frame (the per-tap Conv3d layers
                have no bias). Default: ``True``

            bias_initializer, kernel_initializer (callable):

                An optional initializer for the bias and the kernel weights.

        This operator realizes a 4D convolution by performing several 3D
        convolutions. The following example demonstrates how this works for a
        2D convolution as a sequence of 1D convolutions::

            I.shape == (h, w)
            k.shape == (U, V) and U%2 = V%2 = 1

            # we assume kernel is indexed as follows:
            u in [-U/2,...,U/2]
            v in [-V/2,...,V/2]

            (k*I)[i,j] = Σ_u Σ_v k[u,v] I[i+u,j+v]
                       = Σ_u (k[u]*I[i+u])[j]
            (k*I)[i]   = Σ_u k[u]*I[i+u]
            (k*I)      = Σ_u k[u]*I_u, with I_u[i] = I[i+u] shifted I by u

            Example:

                I = [
                    [0,0,0],
                    [1,1,1],
                    [1,1,0],
                    [1,0,0],
                    [0,0,1]
                ]

                k = [
                    [1,1,1],
                    [1,2,1],
                    [1,1,3]
                ]

                # convolve every row in I with every row in k, comments show
                # output row the convolution contributes to
                (I*k[0]) = [
                    [0,0,0], # I[0] with k[0] ⇒ (k*I)[ 1] ✔
                    [2,3,2], # I[1] with k[0] ⇒ (k*I)[ 2] ✔
                    [2,2,1], # I[2] with k[0] ⇒ (k*I)[ 3] ✔
                    [1,1,0], # I[3] with k[0] ⇒ (k*I)[ 4] ✔
                    [0,1,1]  # I[4] with k[0] ⇒ (k*I)[ 5]
                ]
                (I*k[1]) = [
                    [0,0,0], # I[0] with k[1] ⇒ (k*I)[ 0] ✔
                    [3,4,3], # I[1] with k[1] ⇒ (k*I)[ 1] ✔
                    [3,3,1], # I[2] with k[1] ⇒ (k*I)[ 2] ✔
                    [2,1,0], # I[3] with k[1] ⇒ (k*I)[ 3] ✔
                    [0,1,2]  # I[4] with k[1] ⇒ (k*I)[ 4] ✔
                ]
                (I*k[2]) = [
                    [0,0,0], # I[0] with k[2] ⇒ (k*I)[-1]
                    [4,5,2], # I[1] with k[2] ⇒ (k*I)[ 0] ✔
                    [4,2,1], # I[2] with k[2] ⇒ (k*I)[ 1] ✔
                    [1,1,0], # I[3] with k[2] ⇒ (k*I)[ 2] ✔
                    [0,3,1]  # I[4] with k[2] ⇒ (k*I)[ 3] ✔
                ]

                # the sum of all valid output rows gives k*I (here shown for
                # row 2)
                (k*I)[2] = (
                    [2,3,2] +
                    [3,3,1] +
                    [1,1,0] +
                ) = [6,7,3]
        """

        super(Conv4d, self).__init__()

        # ---------------------------------------------------------------------
        # Normalize constructor arguments to 4-tuples (t, d, h, w)
        # ---------------------------------------------------------------------
        kernel_size = _to_4tuple(kernel_size, "kernel_size")
        stride = _to_4tuple(stride, "stride")
        dilation = _to_4tuple(dilation, "dilation")

        # ---------------------------------------------------------------------
        # Assertions for constructor arguments
        # ---------------------------------------------------------------------
        assert padding_mode in ("zeros", "reflect", "replicate", "circular"), (
            "padding_mode must be 'zeros', 'reflect', 'replicate' or "
            f"'circular', got {padding_mode!r}"
        )
        assert in_channels % groups == 0, "in_channels must be divisible by groups"

        # ---------------------------------------------------------------------
        # Resolve padding. Padding of (d, h, w) is handled by the Conv3d
        # layers; padding of t is handled in forward, and is stored as
        # (left, right) because 'same' can require asymmetric padding.
        # ---------------------------------------------------------------------
        (t_k, _, _, _) = kernel_size
        (dilation_t, _, _, _) = dilation
        if isinstance(padding, str):
            assert padding in ("valid", "same"), (
                f"padding string must be 'valid' or 'same', got {padding!r}"
            )
            if padding == "valid":
                padding = (0, 0, 0, 0)
                conv3d_padding = (0, 0, 0)
                self._pad_t = (0, 0)
            else:
                assert all(s == 1 for s in stride), (
                    "padding='same' is not supported for strided convolutions"
                )
                conv3d_padding = "same"
                total_t = dilation_t * (t_k - 1)
                self._pad_t = (total_t // 2, total_t - total_t // 2)
        else:
            padding = _to_4tuple(padding, "padding")
            conv3d_padding = padding[1:]
            self._pad_t = (padding[0], padding[0])
        assert out_channels % groups == 0, "out_channels must be divisible by groups"

        # ---------------------------------------------------------------------
        # Store constructor arguments
        # ---------------------------------------------------------------------

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.padding_mode = padding_mode
        self.dilation = dilation
        self.groups = groups

        self.bias_initializer = bias_initializer
        self.kernel_initializer = kernel_initializer

        # ---------------------------------------------------------------------
        # Construct 3D convolutional layers
        # ---------------------------------------------------------------------

        # Shortcut for kernel dimensions
        (t_k, d_k, h_k, w_k) = self.kernel_size
        (_, stride_d, stride_h, stride_w) = self.stride
        (_, dilation_d, dilation_h, dilation_w) = self.dilation

        # Use a ModuleList to store layers to make the Conv4d layer trainable.
        # Every 3D conv shares the same groups value, so channel-wise grouping
        # is respected consistently for the extra (l) dimension as well: since
        # each per-frame Conv3d already restricts connectivity to within a
        # channel group, summing grouped conv3d outputs across l keeps the
        # groups independent from one another.
        self.conv3d_layers = torch.nn.ModuleList()

        for i in range(t_k):
            # Initialize a Conv3D layer
            conv3d_layer = nn.Conv3d(
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_size=(d_k, h_k, w_k),
                stride=(stride_d, stride_h, stride_w),
                padding=conv3d_padding,
                padding_mode=self.padding_mode,
                dilation=(dilation_d, dilation_h, dilation_w),
                groups=self.groups,
                bias=False,
                device=device,
                dtype=dtype,
            )

            # Apply initializer function to weight tensor
            if self.kernel_initializer is not None:
                self.kernel_initializer(conv3d_layer.weight)

            # Store the layer
            self.conv3d_layers.append(conv3d_layer)

        # A single bias for the whole 4D kernel. Giving each Conv3d its own
        # bias would add it t_k times, and fewer times at zero-padded edges.
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_channels, device=device, dtype=dtype)
            )
            if self.bias_initializer is not None:
                self.bias_initializer(self.bias)
            else:
                # Same default as nn.Conv1d/2d/3d
                fan_in = (in_channels // groups) * t_k * d_k * h_k * w_k
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    # -------------------------------------------------------------------------

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints from before the shared bias have a bias in every Conv3d
        # layer. Their sum is the bias that was applied to interior frames, so
        # convert to that.
        old_keys = [
            f"{prefix}conv3d_layers.{i}.bias" for i in range(len(self.conv3d_layers))
        ]
        if old_keys[0] in state_dict:
            old_biases = [state_dict.pop(k) for k in old_keys]
            if self.bias is not None and f"{prefix}bias" not in state_dict:
                state_dict[f"{prefix}bias"] = torch.stack(old_biases).sum(0)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # -------------------------------------------------------------------------

    def forward(self, input):
        # Define shortcut names for dimensions of input and kernel
        (b, c_i, t_i, d_i, h_i, w_i) = tuple(input.shape)
        (t_k, d_k, h_k, w_k) = self.kernel_size
        (stride_t, _, _, _) = self.stride
        (pad_t_left, pad_t_right) = self._pad_t
        (dilation_t, _, _, _) = self.dilation

        # Compute the size of the output tensor along t using the standard
        # convolution output-size formula (identical to nn.Conv1d/2d/3d).
        t_o = (
            t_i + pad_t_left + pad_t_right - dilation_t * (t_k - 1) - 1
        ) // stride_t + 1

        # Output tensors for each 3D frame
        frame_results = t_o * [None]

        # Split into frames once. Indexing input[:, :, j] per call would make
        # backward allocate a zeroed input-sized gradient for every call.
        frames = input.unbind(2)

        # Convolve each kernel frame i with each input frame j. This mirrors
        # exactly how nn.Conv1d combines input positions with kernel taps:
        # for output position t_o and kernel tap i, the corresponding input
        # position (in unpadded coordinates) is
        #   j = t_o * stride_t - pad_t_left + i * dilation_t
        # Out-of-range j (i.e. taps landing in the padding) are mapped back
        # to a real frame according to padding_mode, matching F.pad.
        for i in range(t_k):
            conv3d_layer = self.conv3d_layers[i]

            for t in range(t_o):
                j = t * stride_t - pad_t_left + i * dilation_t

                if 0 <= j < t_i:
                    pass
                elif self.padding_mode == "zeros":
                    # Zero padding: out-of-range taps contribute nothing
                    continue
                elif self.padding_mode == "circular":
                    # Wrap around: any j maps to a valid index modulo t_i
                    j = j % t_i
                elif self.padding_mode == "reflect":
                    # Mirror about the edge frames, excluding the edge itself
                    j = -j if j < 0 else 2 * (t_i - 1) - j
                elif self.padding_mode == "replicate":
                    # Repeat the edge frames
                    j = min(max(j, 0), t_i - 1)

                frame_conv3d = conv3d_layer(frames[j])

                if frame_results[t] is None:
                    frame_results[t] = frame_conv3d
                else:
                    frame_results[t] = frame_results[t] + frame_conv3d

        # With zero padding wider than the kernel along t, some output frames
        # only see padding, so they get no contributions and should be zero
        if any(r is None for r in frame_results):
            filled = [r for r in frame_results if r is not None]
            if filled:
                zero_frame = torch.zeros_like(filled[0])
            else:
                zero_frame = self.conv3d_layers[0](
                    torch.zeros_like(input[:, :, 0])
                )
            frame_results = [
                zero_frame if r is None else r for r in frame_results
            ]

        output = torch.stack(frame_results, dim=2)
        # Free the per-frame tensors before adding the bias, and add it in
        # place, so no more than two output-sized tensors are alive at once
        del frame_results
        if self.bias is not None:
            output += self.bias.view(1, -1, 1, 1, 1, 1)
        return output
    

class Conv(nn.Module):
    """
    Convolutional layer for 1, 2, or 3D data.

    Same arugments as nn.Convxd but dimensionality of data is
    passed as argument.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",
        device=None,
        dtype=None,
        dimensions=2,
    ):
        super().__init__()
        self.args = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "kernel_size": kernel_size,
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "groups": groups,
            "bias": bias,
            "padding_mode": padding_mode,
            "device": device,
            "dtype": dtype,
        }
        if dimensions < 4:
            conv = getattr(nn, f"Conv{dimensions}d")
        elif dimensions == 4:
            conv = Conv4d
        else:
            raise NotImplementedError
        self.conv = conv(**self.args)

    def forward(self, x):
        return self.conv(x)


class GateLayer(nn.Module):
    def __init__(self, channels, kernel_size, dimensions=2):
        super().__init__()
        assert kernel_size % 2 == 1
        pad = kernel_size // 2
        self.conv = Conv(channels, 2 * channels, kernel_size, padding=pad, dimensions=dimensions)
        self.nonlin = nn.Tanh()

    def forward(self, x):
        x = self.conv(x)
        x, gate = torch.chunk(x, dim=1, chunks=2)
        x = self.nonlin(x)
        gate = torch.sigmoid(gate)
        return x * gate


class ResidualBlock(nn.Module):
    def __init__(
        self,
        channels,
        kernel_size=3,
        groups=1,
        gated=True,
        scale_initialisation=False,
        dimensions=2,
    ):
        super().__init__()
        self.channels = channels
        assert kernel_size % 2 == 1
        self.pad = kernel_size // 2
        self.kernel_size = kernel_size
        self.groups = groups
        self.gated = gated
        if scale_initialisation:
            self.rescale = channels ** 0.5
        else:
            self.rescale = 1.0

        self.block = nn.Sequential()
        for _ in range(2):
            self.block.append(BatchRenorm(self.channels))
            self.block.append(nn.ReLU())
            conv = Conv(
                self.channels,
                self.channels,
                self.kernel_size,
                padding=self.pad,
                padding_mode="reflect",
                groups=self.groups,
                dimensions=dimensions,
            )
            self.block.append(conv)
        if self.gated:
            self.block.append(GateLayer(self.channels, 1, dimensions=dimensions))

    def forward(self, x):
        block_out = self.block(x) / self.rescale
        out = block_out + x
        return out
    

class ResBlockWithResampling(nn.Module):
    """
    Residual Block with Resampling.

    Args:
        c_in (int): Number of input channels.
        c_out (int): Number of output channels.
        resample (str): Resampling method. Can be "up", "down", or None.
        res_block_kernel (int): Kernel size for the residual block.
        groups (int): Number of groups for grouped convolution.
        gated (bool): Whether to use gated activation.
        scale_initialisation (bool): For stability, scale the last layer in the residual block by 1/(depth**0.5). 
            See VDVAE, Child 2020.
        dimensions (int): Dimensionality of the data (1, 2 or 3).

    Attributes:
        pre_conv (nn.Module): Pre-convolutional layer.
        res_block (ResidualBlock): Residual block layer.

    """

    def __init__(
        self,
        c_in,
        c_out,
        resample=None,
        n_resample=None,
        res_block_kernel=3,
        groups=1,
        gated=True,
        scale_initialisation=False,
        dimensions=2,
    ):
        super().__init__()
        assert resample in ["up", "down", None]
        scale_factor = [2**n for n in n_resample]

        if resample == "up":
            self.pre_conv = nn.Sequential(
                LinearUpsample(scale_factor=scale_factor),
                Conv(c_in, c_out, 1, groups=groups, padding_mode="reflect", dimensions=dimensions),
            )
        elif resample == "down":
            self.pre_conv = Conv(
                c_in,
                c_out,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
                stride=scale_factor,
                groups=groups,
                dimensions=dimensions,
            )
        elif c_in != c_out:
            self.pre_conv = Conv(c_in, c_out, 1, groups=groups, padding_mode="reflect", dimensions=dimensions)
        else:
            self.pre_conv = nn.Identity()

        self.res_block = ResidualBlock(
            channels=c_out,
            kernel_size=res_block_kernel,
            groups=groups,
            gated=gated,
            scale_initialisation=scale_initialisation,
            dimensions=dimensions,
        )

    def forward(self, x):
        x = self.pre_conv(x)
        x = self.res_block(x)
        return x


class MergeLayer(nn.Module):
    """
    A module that merges two input tensors and applies a convolutional layer followed by a residual block.

    Args:
        channels (int or list[int]): The number of input channels for the convolutional layer and the residual block.
            If an integer is provided, it will be used for all three channels. If a list of integers is provided,
            it should have a length of 3, representing the number of channels for each input.
        scale_initialisation (bool): For stability, scale the last layer in the residual block by 1/(depth**0.5). 
            See VDVAE, Child 2020.
        dimensions (int): Dimensionality of the data (1, 2 or 3)

    Attributes:
        layer (nn.Sequential): The sequential module that consists of a convolutional layer and a residual block.

    """

    def __init__(self, channels, scale_initialisation=False, dimensions=2):
        super().__init__()
        try:
            iter(channels)
        except TypeError:  # it is not iterable
            channels = [channels] * 3
        else:  # it is iterable
            if len(channels) == 1:
                channels = [channels[0]] * 3
        assert len(channels) == 3

        self.layer = nn.Sequential(
            Conv(channels[0] + channels[1], channels[2], 1, dimensions=dimensions),
            ResidualBlock(
                channels[2],
                scale_initialisation=scale_initialisation,
                dimensions=dimensions,
            ),
        )

    def forward(self, x, y):
        x = interleave(x, y)
        return self.layer(x)


class BottomUpLayer(nn.Module):
    """
    Module that consists of multiple residual blocks.
    Each residual block can optionally perform downsampling.

    Args:
        n_res_blocks (int): The number of residual blocks in the layer.
        n_filters (int): The number of filters in each residual block.
        downsampling_steps (int, optional): The number of downsampling steps to perform. Defaults to 0.
        scale_initialisation (bool): For stability, scale the last layer in the residual block by 1/(depth**0.5). 
            See VDVAE, Child 2020.
        dimensions (int): Dimensionality of the data (1, 2 or 3)

    Attributes:
        bu_blocks (nn.Sequential): Sequential container for the residual blocks.

    """

    def __init__(
        self,
        n_res_blocks,
        n_filters,
        downsampling_steps=[0, 0, 0],
        scale_initialisation=False,
        dimensions=2,
    ):
        super().__init__()

        self.bu_blocks = nn.Sequential()
        for _ in range(n_res_blocks):
            self.bu_blocks.append(
                ResBlockWithResampling(
                    c_in=n_filters,
                    c_out=n_filters,
                    resample="down",
                    n_resample=downsampling_steps,
                    scale_initialisation=scale_initialisation,
                    dimensions=dimensions,
                )
            )

    def forward(self, x):
        return self.bu_blocks(x)


class TopDownLayer(nn.Module):
    """
    Module that consists of multiple residual blocks.
    Each residual block can optionally perform upsampling.

    Merges a bottom-up skip connection and optionally a skip connection from the previous layer.

    Args:
        n_res_blocks (int): The number of residual blocks in the layer.
        n_filters (int): The number of filters in each residual block.
        is_top_layer (bool): Whether the layer is the top layer.
        upsampling_steps (int, optional): The number of downsampling steps to perform. Defaults to 0.
        skip (bool, optional): Whether to use a skip connection from the previous layer. Defaults to False.
        scale_initialisation (bool): For stability, scale the last layer in the residual block by 1/(depth**0.5). 
            See VDVAE, Child 2020.
        dimensions (int): Dimensionality of the data (1, 2 or 3)
        
    Attributes:
        blocks (nn.Sequential): Sequential container for the residual blocks.
        merge (MergeLayer): Merge layer for combining the bottom-up and top-down paths.
        skip_connection_merger (MergeLayer): Merge layer for combining the skip connection and the output of the residual blocks.

    """

    def __init__(
        self,
        n_res_blocks,
        n_filters,
        is_top_layer=False,
        upsampling_steps=[0, 0, 0],
        skip=False,
        scale_initialisation=False,
        dimensions=2,
    ):
        super().__init__()

        self.is_top_layer = is_top_layer
        self.skip = skip

        self.blocks = nn.Sequential()
        for _ in range(n_res_blocks):
            self.blocks.append(
                ResBlockWithResampling(
                    n_filters,
                    n_filters,
                    resample="up",
                    n_resample=upsampling_steps,
                    scale_initialisation=scale_initialisation,
                    dimensions=dimensions,
                )
            )

        if not is_top_layer:
            self.merge = MergeLayer(
                channels=n_filters,
                scale_initialisation=scale_initialisation,
                dimensions=dimensions,
            )

            if skip:
                self.skip_connection_merger = MergeLayer(
                    channels=n_filters,
                    scale_initialisation=scale_initialisation,
                    dimensions=dimensions,
                )

    def forward(
        self,
        input_=None,
        skip_connection_input=None,
        bu_value=None,
    ):
        if self.is_top_layer:
            output = bu_value
        else:
            output = self.merge(bu_value, input_)

        # Skip connection from previous layer
        if self.skip and not self.is_top_layer:
            output = self.skip_connection_merger(output, skip_connection_input)

        # Last top-down block (sequence of residual blocks)
        output = self.blocks(output)

        return output


### Ladder VAE parts
class NormalStochasticBlock(nn.Module):
    """
    Stochastic layer for the inference/generation path of a Ladder VAE.

    Creates p(z{i}|z{i+1}) (and q(z{i}|z{i+1}, x)) for generation (or inference).

    Args:
        c_in (int): Number of input channels.
        c_vars (int): Number of latent variable channels.
        c_out (int): Number of output channels.
        kernel (int): Kernel size for the convolutional layers.
        transform_p_params (bool): Whether to double the channels of p(z) with a convolutional layer.
        dimensions (int): Dimensionality of the data (1, 2 or 3)

    """

    # Added to both standard deviations so that one can't underflow to 0, which
    # makes the KL's log(std) -inf and the KL NaN. Far below any useful std.
    min_std = 1e-5

    def __init__(self, c_in, c_vars, c_out, kernel=3, transform_p_params=True, dimensions=2):
        super().__init__()
        assert kernel % 2 == 1
        pad = kernel // 2
        self.transform_p_params = transform_p_params
        self.c_in = c_in
        self.c_out = c_out
        self.c_vars = c_vars

        if transform_p_params:
            self.conv_in_p = Conv(
                c_in,
                2 * c_vars,
                kernel,
                padding=pad,
                padding_mode="reflect",
                dimensions=dimensions,
            )
        self.conv_in_q = Conv(
            c_in,
            2 * c_vars,
            kernel,
            padding=pad,
            padding_mode="reflect",
            dimensions=dimensions,
        )
        self.conv_out = Conv(
            c_vars,
            c_out,
            kernel,
            padding=pad,
            padding_mode="reflect",
            dimensions=dimensions,
        )

    def forward(
        self,
        p_params,
        q_params=None,
    ):
        """
        Forward pass of the stochastic layer.

        Args:
            p_params (torch.Tensor): Parameters of the prior distribution p(z).
            q_params (torch.Tensor, optional): Parameters of the approximate posterior distribution q(z|x).

        Returns:
            torch.Tensor: Sample from either q(z|x) or p(z).
            torch.Distribution: q(z|x)
            torch.Distribution: p(z)
        """

        if self.transform_p_params:
            p_params = self.conv_in_p(p_params)
        else:
            assert p_params.size(1) == 2 * self.c_vars

        # Define p(z)
        p_mu, p_std_ = torch.chunk(p_params, dim=1, chunks=2)
        p_std = nn.functional.softplus(p_std_) + self.min_std

        if q_params is not None:
            # Define q(z)
            q_params = self.conv_in_q(q_params)
            q_mu, q_std_ = torch.chunk(q_params, dim=1, chunks=2)
            q_std = nn.functional.softplus(q_std_) + self.min_std

            # Sample from q(z)
            z = torch.empty(q_mu.shape, device=q_mu.device).normal_()
            z = z * q_std + q_mu
        else:
            # Sample from p(z)
            q_mu = q_std = None
            z = torch.empty(p_mu.shape, device=p_mu.device).normal_()
            z = z * p_std + p_mu

        # Output of stochastic layer
        z = self.conv_out(z)

        q_params = {"mu": q_mu, "std": q_std}
        p_params = {"mu": p_mu, "std": p_std}
        return z, q_params, p_params


class VAETopDownLayer(nn.Module):
    """
    Top-down layer for the generative path of a Ladder VAE.

    Merges a bottom-up skip connection for the approximate posterior
    and optionally a skip connection from the previous layer.

    Args:
        z_dim (int): Channels of the latent variable.
        n_res_blocks (int): Number of residual blocks in the layer.
        n_filters (int): Number of filters in each residual block.
        is_top_layer (bool): Whether the layer is the top layer.
        upsampling_steps (int): The number of upsampling steps to perform.
        stochastic_skip (bool): Whether to include a skip connection around the stochastic layer.
        learn_top_prior (bool): Whether to learn the parameters of the top prior.
        top_prior_param_size (int): Spatial size of the top prior parameters.
        scale_initialisation (bool): For stability, scale the last layer in the residual block by 1/(depth**0.5). 
            See VDVAE, Child 2020.
        dimensions (int): Dimensionality of the data (1, 2 or 3)
    """

    def __init__(
        self,
        z_dim,
        n_res_blocks,
        n_filters,
        is_top_layer=False,
        upsampling_steps=[0, 0, 0],
        stochastic_skip=False,
        learn_top_prior=False,
        top_prior_param_size=None,
        scale_initialisation=False,
        dimensions=2,
    ):
        super().__init__()

        self.is_top_layer = is_top_layer
        self.z_dim = z_dim
        self.stochastic_skip = stochastic_skip

        if is_top_layer:
            self.top_prior_params = nn.Parameter(
                torch.zeros(top_prior_param_size), requires_grad=learn_top_prior
            )

        self.deterministic_blocks = nn.Sequential()
        for _ in range(n_res_blocks):
            self.deterministic_blocks.append(
                ResBlockWithResampling(
                    n_filters,
                    n_filters,
                    resample="up",
                    n_resample=upsampling_steps,
                    scale_initialisation=scale_initialisation,
                    dimensions=dimensions,
                )
            )

        self.stochastic = NormalStochasticBlock(
            c_in=n_filters,
            c_vars=z_dim,
            c_out=n_filters,
            transform_p_params=(not is_top_layer),
            dimensions=dimensions,
        )

        if not is_top_layer:
            self.merge = MergeLayer(
                channels=n_filters,
                scale_initialisation=scale_initialisation,
                dimensions=dimensions,
            )

            if stochastic_skip:
                self.skip_connection_merger = MergeLayer(
                    channels=n_filters,
                    scale_initialisation=scale_initialisation,
                    dimensions=dimensions,
                )

    def forward(
        self,
        p_params=None,
        skip_connection_input=None,
        bu_value=None,
        n_img_prior=None,
    ):
        """
        Forward pass of the top-down layer.

        Args:
            p_params (torch.Tensor, optional): Parameters of the prior distribution p(z).
            skip_connection_input (torch.Tensor, optional): Skip connection from the previous layer.
            bu_value (torch.Tensor, optional): Inferred bottom-up value at this layer.
            n_img_prior (int, optional): Number of images to generate.

        Returns:
            torch.Tensor: Sample from either q(z|x) or p(z).
            torch.Distribution: q(z|x)
            torch.Distribution: p(z)
        """

        if self.is_top_layer:
            assert p_params is None
            p_params = self.top_prior_params

            # Sample specific number of images by expanding the prior
            if n_img_prior is not None:
                p_params = p_params.repeat_interleave(n_img_prior, dim=0)

        # In inference mode, get parameters of q from inference path,
        # merging with top-down path if it's not the top layer
        if bu_value is not None:
            if self.is_top_layer:
                q_params = bu_value
            else:
                q_params = self.merge(bu_value, p_params)
        # In generative mode, q is not used
        else:
            q_params = None

        # Samples from either q(z_i | z_{i+1}, x) or p(z_i | z_{i+1})
        # depending on whether q_params is None
        z, q, p = self.stochastic(
            p_params=p_params,
            q_params=q_params,
        )

        # Skip connection from previous layer
        if self.stochastic_skip and not self.is_top_layer:
            z = self.skip_connection_merger(z, skip_connection_input)

        z = self.deterministic_blocks(z)

        return z, q, p


### AR Decoder (PixelCNN) Parts
class ShiftedConv(nn.Module):
    """
    Convolutional layer with receptive field shifted left on the last dimension.

    Can be applied to 1, 2, or 3D tensors, with parameters initialised by
    passing a tensor of size (N, C, *dims) through the layer.
    The kernel spans only the last dimension.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int): Size of the convolutional kernel.
        dilation (int, optional): Dilation rate of the convolutional kernel. Default is 1.
        groups (int, optional): Number of groups for grouped convolution. Default is 1.
        first (bool, optional): Whether this is the first layer in the network. Default is False.
        dimensions (int): Dimensionality of the data (1, 2 or 3)
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation=1,
        groups=1,
        first=False,
        dimensions=2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.groups = groups
        self.first = first
        self.dimensions = dimensions

        shift = dilation * (kernel_size - 1)
        self.padding = (shift, 0)

        kernel_size = [1] * (dimensions - 1) + [self.kernel_size]
        self.conv = Conv(
            self.in_channels,
            self.out_channels,
            kernel_size,
            dilation=self.dilation,
            groups=self.groups,
            dimensions=dimensions,
        )

        if dimensions <= 3:
            kernel_mask = torch.ones((1, 1, *kernel_size))
        elif dimensions == 4:
            kernel_mask = torch.ones((1, 1, *kernel_size[1:]))
        if self.first:
            kernel_mask[..., -1] = 0
        self.register_buffer("kernel_mask", kernel_mask)

    def forward(self, x):
        x = F.pad(x, self.padding)
        if self.dimensions <= 3:
            self.conv.conv.weight.data *= self.kernel_mask
        elif self.dimensions == 4:
            for conv3d in self.conv.conv.conv3d_layers:
                conv3d.weight.data *= self.kernel_mask
        x = self.conv(x)
        return x


class PixelCNNBlock(nn.Module):
    """
    Residual block for autoregressive CNN.

    Uses ShiftedConv layers for the main convolutional layers.
    Conditions on a tensor with same spatial shape as the input.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        s_code_channels (int): Number of channels in the s_code.
        kernel_size (int): Size of the convolutional kernel.
        dilation (int, optional): Dilation rate of the convolutional kernel. Default is 1.
        groups (int, optional): Number of groups for grouped convolution. Default is 1.
        first (bool, optional): Whether this is the first layer in the network so should mask centre pixel. Default is False.
        dimensions (int): Dimensionality of the data (1, 2 or 3)

    """

    def __init__(
        self,
        in_channels,
        out_channels,
        s_code_channels,
        kernel_size,
        dilation=1,
        groups=1,
        gated=False,
        first=False,
        dimensions=2,
    ):
        super().__init__()
        mid_channels = out_channels * 2 if gated else out_channels

        self.in_conv = ShiftedConv(
            in_channels,
            mid_channels,
            kernel_size,
            dilation=dilation,
            groups=groups,
            first=first,
            dimensions=dimensions,
        )
        self.s_conv = Conv(s_code_channels, mid_channels, 1, dimensions=dimensions)
        if gated:
            self.act_fn = lambda x: torch.tanh(x[:, 0::2]) * torch.sigmoid(x[:, 1::2])
        else:
            self.act_fn = nn.ReLU()
        self.out_conv = Conv(out_channels, out_channels, 1, groups=groups, dimensions=dimensions)

        self.do_skip = out_channels == in_channels and not first

    def forward(self, x, s_code):
        """
        Forward pass of the PixelCNN block.

        Returns condiontal tensor to match other layers used in the PixelCNN.

        Args:
            x (torch.Tensor): Input tensor.
            s_code (torch.Tensor): Condition tensor.

        Returns:
            torch.Tensor: Output tensor.
            torch.Tensor: Condition tensor.
        """
        feat = self.in_conv(x) + self.s_conv(s_code)
        feat = self.act_fn(feat)
        out = self.out_conv(feat)

        if self.do_skip:
            out = out + x

        return out, s_code


class PixelCNNLayers(nn.Module):
    """
    Layers for autoregressive CNN.

    Used to model spatially correlated noise in the input tensor.
    Noise can be correlated along either x, y or z axis. Rotates input
    tensor to align noise with the x axis for simplicity.
    Assumes noise is not correlated along the channel axis by using
    grouped convolutions.

    Args:
        colour_channels (int): Number of input channels.
        s_code_channels (int): Number of channels in the conditioning tensor.
        kernel_size (int): Size of the convolutional kernel.
        n_filters (int): Number of filters in the convolutional layers.
        n_layers (int): Number of layers in the PixelCNN.
        direction (str): Axis along which noise is correlated. Default is 'x'.
        checkpointed (bool): Whether to use activation checkpointing in the forward pass.
        dimensions (int): Dimensionality of the data (1, 2 or 3)
    """

    def __init__(
        self,
        colour_channels,
        s_code_channels,
        kernel_size,
        n_filters,
        n_layers,
        direction="x",
        gated=False,
        checkpointed=False,
        dimensions=2,
    ):
        super().__init__()
        self.checkpointed = checkpointed

        middle_layer = n_layers // 2 + n_layers % 2

        self.layers = nn.ModuleList()
        if direction == "y":
            self.layers.append(Rotate90(k=1, dims=[-2, -1]))
        elif direction == "z":
            self.layers.append(Rotate90(k=1, dims=[-3, -1]))
        elif direction not in ("x", "none"):
            raise ValueError(
                f"Direction {direction} not supported. Use 'x', 'y', 'z' or 'none'"
            )

        groups = colour_channels
        for i in range(n_layers):
            c_in = colour_channels if i == 0 else n_filters
            first = i == 0
            dilation = 2**i if i < middle_layer else 2 ** (n_layers - i - 1)

            self.layers.append(
                PixelCNNBlock(
                    in_channels=c_in,
                    out_channels=n_filters,
                    s_code_channels=s_code_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    groups=groups,
                    gated=gated,
                    first=first,
                    dimensions=dimensions,
                )
            )
            self.layers.append(
                PixelCNNBlock(
                    in_channels=n_filters,
                    out_channels=n_filters,
                    s_code_channels=s_code_channels,
                    kernel_size=kernel_size,
                    groups=groups,
                    gated=gated,
                    dimensions=dimensions,
                )
            )

        if direction == "y":
            self.layers.append(Rotate90(k=-1, dims=[-2, -1]))
        elif direction == "z":
            self.layers.append(Rotate90(k=-1, dims=[-3, -1]))

    def forward(self, x, s_code):
        """
        Forward pass of the PixelCNN layers.

        Args:
            x (torch.Tensor): Input tensor.
            s_code (torch.Tensor): Condition tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        for i, layer in enumerate(self.layers):
            if i % 2 == 0 and self.checkpointed:
                x, s_code = checkpoint(
                    layer,
                    x, 
                    s_code,
                    use_reentrant=False,
                )
            else:
                x, s_code = layer(x, s_code)
        return x
