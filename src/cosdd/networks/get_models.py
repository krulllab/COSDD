import math

from .lvae import LadderVAE
from .pixelcnn import PixelCNN
from .s_decoder import SDecoder
from .unet import UNet


def signal_decoder_discretised(config):
    """Whether the signal decoder predicts a discretised logistic's location and scale.

    `hyper-parameters: signal-decoder-discretised` defaults to `discretised`, the
    AR decoder's setting. With a discretised AR decoder the signal decoder can
    instead be continuous: it then predicts the unclipped signal, trained with
    MSE as in the original COSDD. A discretised signal decoder needs the bounds
    that only discretised data provide, so it requires a discretised AR decoder.
    """
    hyper_parameters = config["hyper-parameters"]
    # .get: configs saved before the option existed don't have it
    discretised = hyper_parameters.get("signal-decoder-discretised")
    if discretised is None:
        discretised = hyper_parameters["discretised"]
    if discretised and not hyper_parameters["discretised"]:
        raise ValueError(
            "`signal-decoder-discretised: True` needs a discretised AR decoder (`discretised: True`)"
        )
    return discretised


def signal_decoder_predicts_scale(config):
    """Whether the signal decoder predicts its discretised logistic's log scale.

    `hyper-parameters: signal-decoder-scale` is 'table' (default), where each movie's
    scale is linear in the signal with a learned slope and intercept, or 'predicted',
    where the signal decoder outputs a log scale for every pixel as extra channels.
    'predicted' needs a discretised signal decoder.
    """
    # .get: configs saved before the option existed don't have it
    scale = config["hyper-parameters"].get("signal-decoder-scale") or "table"
    if scale not in ("table", "predicted"):
        raise ValueError(f"`signal-decoder-scale` must be 'table' or 'predicted', not {scale!r}")
    if scale == "predicted" and not signal_decoder_discretised(config):
        raise ValueError("`signal-decoder-scale: predicted` needs `signal-decoder-discretised: True`")
    return scale == "predicted"


def noise_distribution(config):
    """The AR decoder's mixture components, and whether its training data are dequantised.

    `hyper-parameters: noise-distribution` is 'gaussian' or 'logistic', and defaults
    to the original models: logistic when `discretised`, else Gaussian.
    `hyper-parameters: dequantise` (default False) adds uniform noise of one
    intensity level to the AR decoder's data, so that a continuous density
    can't put spikes on the integers. Discretised models don't need it.
    """
    hyper_parameters = config["hyper-parameters"]
    discretised = hyper_parameters["discretised"]
    # .get: configs saved before the options existed don't have them
    distribution = hyper_parameters.get("noise-distribution")
    if distribution is None:
        distribution = "logistic" if discretised else "gaussian"
    if distribution not in ("gaussian", "logistic"):
        raise ValueError(f"`noise-distribution` must be 'gaussian' or 'logistic', not {distribution!r}")
    dequantise = bool(hyper_parameters.get("dequantise", False))
    if dequantise and discretised:
        raise ValueError("`dequantise: True` is for continuous noise models (`discretised: False`)")
    return distribution, dequantise


def get_downsampling(config):
    """Per layer and spatial axis, whether the VAE and UNet downsample, so that no axis
    of the crop is halved below 2."""
    find_num_halves = lambda x: math.floor(math.log2(x)) - 1
    num_halves = [find_num_halves(s) for s in config["train-parameters"]["crop-size"]]
    find_difference = lambda nh: max(config["hyper-parameters"]["number-layers"] - nh, 0)
    difference = [find_difference(nh) for nh in num_halves]
    n_dim = len(config["train-parameters"]["crop-size"])
    downsampling = [[1 for _ in range(n_dim)] for _ in range(config["hyper-parameters"]["number-layers"])]
    for i in range(n_dim):
        j = 0
        while difference[i] > 0:
            for k in range(config["hyper-parameters"]["number-layers"] // 2):
                downsampling[j + k * 2][i] = 0
                difference[i] -= 1
                if difference[i] == 0:
                    break
            j += 1
    return downsampling


def get_unet(config, n_channels, loss_fn):
    """The UNet used as the direct denoiser, and as the supervised baseline."""
    return UNet(
        colour_channels=n_channels,
        n_filters=config["hyper-parameters"]["s-code-channels"],
        n_layers=config["hyper-parameters"]["number-layers"],
        downsampling=get_downsampling(config),
        loss_fn=loss_fn,
        dimensions=config["data"]["number-dimensions"],
    )


def get_supervised_model(config, n_channels):
    """The direct denoiser's UNet, trained with MSE against ground truth."""
    return get_unet(config, n_channels, loss_fn="MSE")


def get_models(config, n_channels, data_max=255, data_min=0, num_vals=256):
    z_dims = [config["hyper-parameters"]["s-code-channels"] // 2] * config[
        "hyper-parameters"
    ]["number-layers"]
    downsampling = get_downsampling(config)

    lvae = LadderVAE(
        colour_channels=n_channels,
        img_size=config["train-parameters"]["crop-size"],
        s_code_channels=config["hyper-parameters"]["s-code-channels"],
        n_filters=config["hyper-parameters"]["s-code-channels"],
        scale_initialisation=config["hyper-parameters"]["scale-initialisation"],
        z_dims=z_dims,
        downsampling=downsampling,
        dimensions=config["data"]["number-dimensions"],
    )

    distribution, dequantise = noise_distribution(config)
    ar_decoder = PixelCNN(
        colour_channels=n_channels,
        s_code_channels=config["hyper-parameters"]["s-code-channels"],
        kernel_size=5,
        noise_direction=config["hyper-parameters"]["noise-direction"],
        n_filters=64,
        n_layers=4,
        n_components=config["hyper-parameters"]["number-components"],
        discretised=config["hyper-parameters"]["discretised"],
        distribution=distribution,
        dequantise=dequantise,
        dimensions=config["data"]["number-dimensions"],
        embedding_dim=config["hyper-parameters"]["movie-embedding-dim"],
    )

    s_decoder = SDecoder(
        colour_channels=n_channels,
        s_code_channels=config["hyper-parameters"]["s-code-channels"],
        n_filters=config["hyper-parameters"]["s-code-channels"],
        discretised=signal_decoder_discretised(config),
        predict_scale=signal_decoder_predicts_scale(config),
        dimensions=config["data"]["number-dimensions"],
    )

    if config["train-parameters"]["use-direct-denoiser"]:
        direct_denoiser = get_unet(config, n_channels, loss_fn=config["train-parameters"]["direct-denoiser-loss"])
    else:
        direct_denoiser = None

    return lvae, ar_decoder, s_decoder, direct_denoiser
