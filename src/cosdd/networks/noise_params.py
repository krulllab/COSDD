import math

import torch
from torch import nn

# Starting signal decoder noise parameters: intercept below any realistic
# normalised intensity, so every pixel starts in the linear regime, and a slope
# giving a variance of about 1 at the data's mean.
INIT_LOG_SLOPE = math.log(0.1)
INIT_INTERCEPT = -10.0


def per_sample(v, ndim):
    """Reshapes a per-sample vector [B] to broadcast against a tensor with `ndim` dimensions."""
    return v.reshape(-1, *[1] * (ndim - 1))


def default_signal_noise_params(x, log_slope=None, intercept=None):
    """The starting values for any that aren't given."""
    if log_slope is None:
        log_slope = x.new_full((x.shape[0],), INIT_LOG_SLOPE, dtype=torch.float32)
    if intercept is None:
        intercept = x.new_full((x.shape[0],), INIT_INTERCEPT, dtype=torch.float32)
    return log_slope, intercept


class MovieEmbeddings(nn.Module):
    """Lookup table of a learned code for each movie, conditioning the AR decoder's noise model.

    The codes have no prescribed meaning: they let the AR decoder model each
    movie's noise differently (e.g. different detector gains), learned jointly
    with it. Codes of held-out movies are fitted with the decoder frozen, as in
    auto-decoders (Park et al. 2019, DeepSDF), and are kept compact with an L2
    penalty (a Gaussian prior) so that a new movie's code lands among the
    training movies' codes.

    Args:
        n_movies (int): Number of movies in the table.
        dim (int): Length of each movie's code.
        init_std (float): Standard deviation of the random starting codes.
    """

    def __init__(self, n_movies, dim, init_std=0.01):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_movies, dim) * init_std)

    def forward(self, movie_idx):
        """Returns the codes [B, dim] of the movies indexed by `movie_idx` [B]."""
        return self.weight[movie_idx]

    @torch.no_grad()
    def start_at_mean_of(self, other):
        """Sets every code to the mean of `other`'s codes, a starting point for fitting held-out movies."""
        self.weight.copy_(other.weight.mean(0, keepdim=True).expand_as(self.weight))


class SignalNoiseParams(nn.Module):
    """Lookup table of each movie's signal decoder noise variance, linear in the signal.

    Movie i's variance at signal s is exp(log_slope_i) * (s - intercept_i), made
    positive with a softplus whose elbow is the variance of one intensity level
    (see SDecoder.loss). There are no parameters shared between movies, so nothing
    needs centring.

    Args:
        n_movies (int): Number of movies in the table.
    """

    def __init__(self, n_movies):
        super().__init__()
        self.log_slope = nn.Parameter(torch.full((n_movies,), INIT_LOG_SLOPE))
        self.intercept = nn.Parameter(torch.full((n_movies,), INIT_INTERCEPT))

    def forward(self, movie_idx):
        """Returns the log slopes and intercepts, each [B], of the movies indexed by `movie_idx` [B]."""
        return self.log_slope[movie_idx], self.intercept[movie_idx]
