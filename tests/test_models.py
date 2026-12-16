"""Tier 1: the assembled model, the Hub's losses, and BatchRenorm under activation checkpointing."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cosdd.networks.get_models import get_models
from cosdd.networks.hub import Hub
from cosdd.networks.noise_params import MovieEmbeddings
from cosdd.networks.utils import BatchRenorm, checkpoint

from conftest import CROPS, discrete_batch, raw_discrete_batch, set_mean_std, tiny_config


def make_hub(dimensions, checkpointed=False, discretised=True, free_bits=0.0):
    torch.manual_seed(0)
    cfg = tiny_config(CROPS[dimensions], discretised=discretised)
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=1)
    return Hub(
        vae=lvae, ar_decoder=ar_decoder, s_decoder=s_decoder, direct_denoiser=direct_denoiser,
        free_bits=free_bits, checkpointed=checkpointed, n_train_movies=3, n_val_movies=2,
    )


def losses(hub, batch, held_out=False):
    """The three losses of a training step, computed as training_step does, or
    as validation_step does if `held_out`."""
    table = hub.val_noise_params if held_out else hub.noise_params
    sd_table = hub.val_sd_noise_params if held_out else hub.sd_noise_params
    x = batch["x"]
    embedding = table(batch["movie_idx"])
    out = hub.vae_forward(x, embedding)
    vae_losses = hub.vae_loss(x, out, embedding, **hub.bounds(batch))
    s_hat = hub.s_decoder_forward(out["s_code"])
    log_slope, intercept = sd_table(batch["movie_idx"])
    sd_loss, log_scale = hub.s_decoder_loss(x, s_hat, log_slope, intercept, **hub.bounds(batch))
    dd_loss = hub.direct_denoiser_loss(s_hat, hub.direct_denoiser_forward(x))
    return out, s_hat, vae_losses, sd_loss, log_scale, dd_loss


def grads(module):
    return [p.grad for p in module.parameters() if p.grad is not None and p.grad.abs().sum() > 0]


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("dimensions", [1, 2, 3, 4])
def test_forward_backward(dimensions, checkpointed):
    hub = make_hub(dimensions, checkpointed=checkpointed)
    batch = discrete_batch((1, 1, *CROPS[dimensions]))
    out, s_hat, vae_losses, sd_loss, log_scale, dd_loss = losses(hub, batch)

    assert out["s_code"].shape[2:] == batch["x"].shape[2:]
    assert s_hat.shape == batch["x"].shape
    for loss in (*vae_losses.values(), sd_loss, log_scale, dd_loss):
        assert torch.isfinite(loss), loss
    (vae_losses["elbo"] + sd_loss + dd_loss).backward()
    for name, p in hub.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_forward_without_discretisation():
    hub = make_hub(2, discretised=False)
    batch = discrete_batch((1, 1, *CROPS[2]))
    _, _, vae_losses, sd_loss, log_scale, _ = losses(hub, batch)
    assert torch.isfinite(vae_losses["elbo"]) and torch.isfinite(sd_loss)
    assert log_scale is None


def test_stop_gradients():
    """Only the AR decoder's loss trains the encoder (paper Sec. 4); the direct
    denoiser learns from the signal decoder without changing it."""
    hub = make_hub(2)
    batch = discrete_batch((1, 1, *CROPS[2]))

    _, _, _, sd_loss, _, _ = losses(hub, batch)
    sd_loss.backward()
    assert not grads(hub.vae) and not grads(hub.ar_decoder) and not grads(hub.noise_params)
    assert grads(hub.s_decoder) and grads(hub.sd_noise_params)

    hub.zero_grad(set_to_none=True)
    _, _, _, _, _, dd_loss = losses(hub, batch)
    dd_loss.backward()
    assert not grads(hub.vae) and not grads(hub.s_decoder)
    assert grads(hub.direct_denoiser)


def test_noise_params_trained_by_ar_decoder_loss():
    hub = make_hub(2)
    batch = discrete_batch((1, 1, *CROPS[2]))
    _, _, vae_losses, _, _, _ = losses(hub, batch)
    vae_losses["nll"].backward()
    assert grads(hub.noise_params)
    assert not grads(hub.val_noise_params) and not grads(hub.sd_noise_params)

    vae_optimizer, sd_optimizer, dd_optimizer = hub.configure_optimizers()[0]
    in_optimizer = lambda opt, module: all(
        any(p is q for group in opt.param_groups for q in group["params"]) for p in module.parameters()
    )
    assert in_optimizer(vae_optimizer, hub.noise_params)
    assert in_optimizer(sd_optimizer, hub.sd_noise_params)
    assert not in_optimizer(vae_optimizer, hub.sd_noise_params)
    assert not in_optimizer(sd_optimizer, hub.noise_params)
    # Held-out movies' parameters are only changed by the fitting phase
    for opt in (vae_optimizer, sd_optimizer, dd_optimizer):
        assert not any(in_optimizer(opt, m) for m in [hub.val_noise_params, hub.val_sd_noise_params])
    # The tables get their own learning rate
    for opt, table in ((vae_optimizer, hub.noise_params), (sd_optimizer, hub.sd_noise_params)):
        group = next(g for g in opt.param_groups if any(p is table.parameters().__next__() for p in g["params"]))
        assert group["lr"] == hub.noise_params_lr


def test_code_penalty_in_objective_not_elbo():
    """The L2 penalty on movie codes is trained on but kept out of the logged ELBO,
    so the ELBO stays comparable between runs."""
    hub = make_hub(2)
    hub.embedding_l2 = 0.5
    with torch.no_grad():
        hub.noise_params.weight.fill_(2.0)
    batch = discrete_batch((1, 1, *CROPS[2]))
    _, _, vae_losses, _, _, _ = losses(hub, batch)
    penalty = 0.5 * 4.0 * hub.ar_decoder.embedding_dim  # 0.5 * ||code||^2
    assert vae_losses["loss"].item() == pytest.approx(vae_losses["elbo"].item() + penalty, rel=1e-5)


def test_held_out_codes_start_at_training_mean_once():
    hub = _val_hub()
    hub.noise_params_lr = 0.0  # so the fitting phase leaves the codes where they start
    hub.noise_fit_steps = 1
    with torch.no_grad():
        hub.noise_params.weight.copy_(torch.randn_like(hub.noise_params.weight))
    items = [_val_item(1.0, 0.0, movie_idx=i) for i in range(2)]
    hub._trainer = SimpleNamespace(
        sanity_checking=False, precision="32", datamodule=SimpleNamespace(val_set=_Movies(items))
    )

    hub.on_validation_epoch_start()
    mean = hub.noise_params.weight.mean(0)
    for code in hub.val_noise_params.weight:
        assert torch.allclose(code, mean)
    assert hub.val_codes_started

    # Later epochs warm-start from the held-out codes instead of resetting them
    with torch.no_grad():
        hub.noise_params.weight.add_(1.0)
    hub.on_validation_epoch_start()
    for code in hub.val_noise_params.weight:
        assert torch.allclose(code, mean)


def test_movie_embeddings_start_at_mean_of():
    train = MovieEmbeddings(3, 2)
    with torch.no_grad():
        train.weight.copy_(torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]))
    held_out = MovieEmbeddings(2, 2)
    held_out.start_at_mean_of(train)
    assert torch.equal(held_out(torch.tensor([0, 1])), torch.tensor([[2.0, 3.0], [2.0, 3.0]]))


_VAL_BATCH, _VAL_MEAN, _VAL_STD = raw_discrete_batch((1, 1, *CROPS[2]))


def _val_hub(**kwargs):
    """A hub with the normalisation statistics of `_val_item`'s data."""
    hub = make_hub(2, **kwargs)
    set_mean_std(hub, _VAL_MEAN, _VAL_STD)
    return hub


def _val_item(scale, shift, movie_idx):
    """One raw crop of a held-out movie whose data are `raw_discrete_batch`'s,
    rescaled and then shifted by `shift` standard deviations."""
    item = {k: v[0] for k, v in _VAL_BATCH.items()}
    for key in ("x", "min", "max"):
        item[key] = item[key] * scale + shift * _VAL_STD
    item["movie_idx"] = torch.tensor(movie_idx)
    return item


class _Movies:
    """Stands in for a validation dataset when fitting noise parameters: one fixed crop per movie."""

    def __init__(self, items):
        self.items = items
        self.n_movies = len(items)

    def movie_item(self, movie_idx):
        return self.items[movie_idx]


def _val_losses(hub, item):
    """The held-out AR decoder NLL and signal decoder loss of `item`."""
    torch.manual_seed(0)
    batch = hub.normalise(torch.utils.data.default_collate([item]))
    hub.eval()
    with torch.no_grad():
        _, _, vae_losses, sd_loss, _, _ = losses(hub, batch, held_out=True)
    return vae_losses["nll"].item(), sd_loss.item()


HELD_OUT = ("val_noise_params", "val_sd_noise_params")


def test_validation_fitting_changes_only_held_out_parameters():
    hub = _val_hub()
    hub.noise_params_lr = 0.05
    item = _val_item(scale=3.0, shift=1.0, movie_idx=1)
    nll_before, sd_before = _val_losses(hub, item)
    state = {k: v.clone() for k, v in hub.state_dict().items() if not k.startswith(HELD_OUT)}
    tables = {
        name: {k: v.clone() for k, v in getattr(hub, name).state_dict().items()} for name in HELD_OUT
    }

    hub.train()
    hub.fit_noise_params(hub.val_noise_params, hub.val_sd_noise_params, _Movies([item]), steps_per_movie=50)

    assert hub.training, "should restore the training mode"
    nll_after, sd_after = _val_losses(hub, item)
    assert nll_after < nll_before
    assert sd_after < sd_before
    # Movie 1 was fitted in both tables, movie 0 untouched
    for name in HELD_OUT:
        table = getattr(hub, name)
        for key, before in tables[name].items():
            after = getattr(table, key)
            assert not torch.equal(after[1], before[1]), f"{name}.{key} not fitted"
            assert torch.equal(after[0], before[0]), f"{name}.{key} changed for another movie"
    # Everything else, including BatchRenorm statistics, unchanged, and no gradients left behind
    for k, v in hub.state_dict().items():
        if not k.startswith(HELD_OUT):
            torch.testing.assert_close(v, state[k], rtol=0, atol=0, msg=k)
    for name, p in hub.named_parameters():
        if not name.startswith(HELD_OUT):
            assert p.grad is None, name


def test_free_bits_block_kl_gradient():
    batch = discrete_batch((1, 1, *CROPS[2]))
    hub = make_hub(2, free_bits=1e6)
    _, _, vae_losses, _, _, _ = losses(hub, batch)
    vae_losses["kl_div"].backward()
    assert not grads(hub.vae)

    hub = make_hub(2, free_bits=0.0)
    _, _, vae_losses, _, _, _ = losses(hub, batch)
    vae_losses["kl_div"].backward()
    assert grads(hub.vae)


def test_free_bits_reset_is_saved():
    hub = make_hub(2, free_bits=1.0)
    hub._trainer = SimpleNamespace(current_epoch=20)
    hub.on_validation_epoch_end()
    assert hub.free_bits == 0

    reloaded = make_hub(2, free_bits=1.0)
    reloaded.load_state_dict(hub.state_dict())
    assert reloaded.free_bits == 0


def test_normalisation_statistics_come_from_datamodule_and_are_saved():
    hub = make_hub(2)
    datamodule = SimpleNamespace(data_mean=torch.tensor(1234.5), data_std=torch.tensor(67.8))
    hub._trainer = SimpleNamespace(datamodule=datamodule)
    hub.on_fit_start()
    assert hub.data_mean.item() == pytest.approx(1234.5)
    assert hub.data_std.item() == pytest.approx(67.8)

    reloaded = make_hub(2)
    reloaded.load_state_dict(hub.state_dict())
    assert reloaded.data_mean.item() == pytest.approx(1234.5)
    assert reloaded.data_std.item() == pytest.approx(67.8)


def test_old_checkpoint_without_statistics_loads_as_nan():
    state_dict = make_hub(2).state_dict()
    del state_dict["data_mean"], state_dict["data_std"]
    checkpoint_dict = {"state_dict": state_dict}
    hub = make_hub(2)
    hub.on_load_checkpoint(checkpoint_dict)
    hub.load_state_dict(checkpoint_dict["state_dict"])
    assert torch.isnan(hub.data_mean) and torch.isnan(hub.data_std)


def test_normalise_requires_statistics():
    hub = make_hub(2)
    batch, _, _ = raw_discrete_batch((1, 1, *CROPS[2]))
    with pytest.raises(AssertionError, match="no normalisation statistics"):
        hub.normalise(batch)
    with pytest.raises(AssertionError, match="no normalisation statistics"):
        hub.on_after_batch_transfer(batch["x"], 0)


def test_normalise_matches_conftest_batch():
    batch, mean, std = raw_discrete_batch((2, 1, *CROPS[2]))
    hub = make_hub(2)
    set_mean_std(hub, mean, std)
    normalised = hub.on_after_batch_transfer(batch, 0)
    for key, expected in discrete_batch((2, 1, *CROPS[2])).items():
        torch.testing.assert_close(normalised[key], expected, msg=key)


def test_normalise_discrete_dataset_batch(tseries_dirs):
    """The discretised noise model sees the same normalised data and bounds that the
    datasets made before normalisation moved into the model."""
    from cosdd.data import MovieDataset, global_mean_std

    ds = MovieDataset(tseries_dirs, n_frames=2, crop_size=(4, 8, 8))
    ds.set_discrete(True)
    mean, std = global_mean_std(ds.data_directories, ds.sources)
    hub = make_hub(4)
    set_mean_std(hub, mean, std)
    for movie_idx in range(ds.n_movies):
        raw = torch.utils.data.default_collate([ds.movie_item(movie_idx)])
        batch = hub.normalise(raw)
        torch.testing.assert_close(batch["x"], (raw["x"] - mean) / std)
        raw_min, raw_max = ds.raw_mins[movie_idx], ds.raw_maxes[movie_idx]
        assert batch["min"].shape == batch["max"].shape == batch["num_vals"].shape == (1, 1, 1, 1, 1, 1)
        torch.testing.assert_close(batch["min"].flatten(), ((raw_min - mean) / std).flatten())
        torch.testing.assert_close(batch["max"].flatten(), ((raw_max - mean) / std).flatten())
        assert batch["num_vals"].item() == raw_max - raw_min + 1
        assert (batch["x"] >= batch["min"] - 1e-5).all() and (batch["x"] <= batch["max"] + 1e-5).all()


def test_prediction_normalises_inputs_and_returns_raw_units():
    hub = make_hub(2)
    set_mean_std(hub, 1000.0, 20.0)
    hub.eval()
    hub.direct_pred = True
    x = 1000.0 + 20.0 * torch.randn(1, 1, *CROPS[2])
    normalised = hub.on_after_batch_transfer(x, 0)
    torch.testing.assert_close(normalised, (x - 1000.0) / 20.0)
    with torch.no_grad():
        out = hub.predict_step(normalised, 0)
        expected = hub.direct_denoiser(normalised) * 20.0 + 1000.0
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


# ---------------------------------------------------------------- BatchRenorm


def renorm_block():
    torch.manual_seed(0)
    # r and d are clamped to 1 and 0 during warmup, so skip past it to make
    # the running statistics matter
    norm = BatchRenorm(4, warmup_steps=0, r_max_steps=1, d_max_steps=1)
    with torch.no_grad():
        norm.num_batches_tracked.fill_(5)
        norm.running_mean.copy_(torch.tensor([0.5, -0.3, 0.1, 1.0]))
        norm.running_std.copy_(torch.tensor([2.0, 0.5, 1.0, 3.0]))
        norm.weight.normal_()
        norm.bias.normal_()
    return nn.Sequential(nn.Conv2d(4, 4, 3, padding=1), norm, nn.ReLU(), nn.Conv2d(4, 4, 3, padding=1)).double()


def test_batchrenorm_checkpointed_matches_plain():
    """Recomputation must neither update the running statistics a second time
    nor use the already-updated ones."""
    plain = renorm_block()
    checkpointed = copy.deepcopy(plain)
    x = torch.randn(1, 4, 8, 8, dtype=torch.float64)
    x_plain = x.clone().requires_grad_()
    x_ckpt = x.clone().requires_grad_()

    plain(x_plain).pow(2).sum().backward()
    checkpoint(checkpointed, x_ckpt).pow(2).sum().backward()

    norm_plain, norm_ckpt = plain[1], checkpointed[1]
    assert norm_ckpt.num_batches_tracked == norm_plain.num_batches_tracked == 6
    assert torch.equal(norm_ckpt.running_mean, norm_plain.running_mean)
    assert torch.equal(norm_ckpt.running_std, norm_plain.running_std)
    assert torch.allclose(x_ckpt.grad, x_plain.grad, rtol=1e-10, atol=1e-12)
    for p_ckpt, p_plain in zip(checkpointed.parameters(), plain.parameters()):
        assert torch.allclose(p_ckpt.grad, p_plain.grad, rtol=1e-10, atol=1e-12)


def test_batchrenorm_counts_once_per_step_in_checkpointed_model():
    hub = make_hub(2, checkpointed=True)
    batch = discrete_batch((1, 1, *CROPS[2]))
    _, _, vae_losses, sd_loss, _, dd_loss = losses(hub, batch)
    (vae_losses["elbo"] + sd_loss + dd_loss).backward()
    norms = [m for m in hub.modules() if isinstance(m, BatchRenorm)]
    assert norms
    assert all(m.num_batches_tracked == 1 for m in norms)


@pytest.mark.parametrize("x", [torch.randn(1, 4, 8, 8), torch.full((1, 4, 8, 8), 3.0)], ids=["random", "constant"])
def test_batchrenorm_batch_of_one(x):
    """Batch size 1, including spatially constant crops such as fully padded regions."""
    norm = BatchRenorm(4)
    for _ in range(3):
        out = norm(x)
        assert torch.isfinite(out).all()
    assert torch.isfinite(norm.running_std).all() and (norm.running_std > 0).all()
    norm.eval()
    assert torch.isfinite(norm(x)).all()


class _FakeExperiment:
    def __init__(self):
        self.scalars, self.histograms = {}, {}

    def add_scalar(self, tag, value, step):
        self.scalars[tag] = value

    def add_histogram(self, tag, values, step):
        self.histograms[tag] = values


def test_noise_params_logged_per_movie():
    hub = make_hub(2)  # 3 training and 2 validation movies, codes of length 4
    with torch.no_grad():
        hub.noise_params.weight.zero_()
        hub.noise_params.weight[:, 0] = torch.tensor([0.0, 1.0, 2.0])
        hub.val_noise_params.weight.zero_()
        hub.val_noise_params.weight[1, 1] = 3.0
    experiment = _FakeExperiment()
    datamodule = SimpleNamespace(
        train_set=SimpleNamespace(data_directories=[Path("a"), Path("b"), Path("c")]),
        val_set=SimpleNamespace(data_directories=[Path("d"), Path("e")]),
    )
    hub._trainer = SimpleNamespace(
        current_epoch=3, sanity_checking=False,
        logger=SimpleNamespace(experiment=experiment), datamodule=datamodule,
    )
    hub.on_validation_epoch_end()

    params = [f"ar_code_{k}" for k in range(4)] + ["ar_code_norm", "sd_log_slope", "sd_intercept"]
    for split, names in (("train", ["000_a", "001_b", "002_c"]), ("val", ["000_d", "001_e"])):
        for param in params + (["ar_code_distance_to_train"] if split == "val" else []):
            for name in names:
                assert f"noise_params/{split}/{param}/{name}" in experiment.scalars, (split, param, name)
    assert experiment.scalars["noise_params/train/ar_code_0/002_c"] == pytest.approx(2.0)
    assert experiment.scalars["noise_params/train/ar_code_norm/001_b"] == pytest.approx(1.0)
    assert experiment.scalars["noise_params_spread/ar_code_0"] == pytest.approx(1.0)
    # Held-out movie e's code (0, 3, 0, 0) is nearest movie a's (0, 0, 0, 0)
    assert experiment.scalars["noise_params/val/ar_code_distance_to_train/001_e"] == pytest.approx(3.0)


def test_early_stopping_waits_for_lr_warmup(monkeypatch):
    """Patience and the best score only start counting once the learning rate is at its full value."""
    from pytorch_lightning.callbacks import EarlyStopping
    from cosdd.train import WarmupAwareEarlyStopping

    checked_at = []
    monkeypatch.setattr(
        EarlyStopping, "_run_early_stopping_check",
        lambda self, trainer: checked_at.append(int(trainer.lightning_module.n_optimizer_steps)),
    )
    callback = WarmupAwareEarlyStopping(monitor="elbo/val", patience=1)
    hub = make_hub(2)
    hub.lr_warmup_steps = 100
    trainer = SimpleNamespace(lightning_module=hub)
    for steps in (0, 50, 99, 100, 150):
        hub.n_optimizer_steps.fill_(steps)
        callback._run_early_stopping_check(trainer)
    assert checked_at == [100, 150]

    # Without a warm-up, every epoch is checked
    hub.lr_warmup_steps = 0
    hub.n_optimizer_steps.fill_(0)
    callback._run_early_stopping_check(trainer)
    assert checked_at == [100, 150, 0]


class _FakeScheduler:
    def __init__(self):
        self.metrics = []

    def step(self, metric):
        self.metrics.append(metric)


def test_plateau_schedulers_wait_for_lr_warmup():
    hub = make_hub(2)  # with a direct denoiser, so three schedulers
    hub.lr_warmup_steps = 10
    schedulers = [_FakeScheduler() for _ in range(3)]
    hub.lr_schedulers = lambda: schedulers
    hub._trainer = SimpleNamespace(callback_metrics={"elbo/val": 1.0, "sd_loss/val": 2.0, "dd_loss/val": 3.0})

    hub.n_optimizer_steps.fill_(9)
    hub.on_train_epoch_end()
    assert all(s.metrics == [] for s in schedulers)

    hub.n_optimizer_steps.fill_(10)
    hub.on_train_epoch_end()
    assert [s.metrics for s in schedulers] == [[1.0], [2.0], [3.0]]


def test_optimizer_step_count_saved_with_checkpoint():
    hub = make_hub(2)
    hub.n_optimizer_steps.fill_(1234)
    reloaded = make_hub(2)
    reloaded.load_state_dict(hub.state_dict())
    assert int(reloaded.n_optimizer_steps) == 1234

    # Checkpoints from before the count was stored still load, starting from 0
    state_dict = hub.state_dict()
    del state_dict["n_optimizer_steps"]
    checkpoint_dict = {"state_dict": state_dict}
    old = make_hub(2)
    old.on_load_checkpoint(checkpoint_dict)
    old.load_state_dict(checkpoint_dict["state_dict"])
    assert int(old.n_optimizer_steps) == 0


@pytest.mark.parametrize(
    "ar_discretised, sd_option, expected",
    [(True, None, True), (False, None, False), (True, True, True), (True, False, False), (False, False, False)],
)
def test_signal_decoder_discretisation_option(ar_discretised, sd_option, expected):
    from cosdd.networks.get_models import signal_decoder_discretised

    cfg = tiny_config(CROPS[2], discretised=ar_discretised)
    cfg["hyper-parameters"]["signal-decoder-discretised"] = sd_option
    assert signal_decoder_discretised(cfg) == expected
    _, ar_decoder, s_decoder, _ = get_models(cfg, n_channels=1)
    assert ar_decoder.discretised == ar_discretised
    assert s_decoder.discretised == expected


def test_discretised_signal_decoder_needs_discretised_ar_decoder():
    from cosdd import utils

    cfg = tiny_config(CROPS[2], discretised=False)
    cfg["hyper-parameters"]["signal-decoder-discretised"] = True
    with pytest.raises(ValueError, match="needs a discretised AR decoder"):
        get_models(cfg, n_channels=1)
    # Also caught when the config is read, before any data are prepared
    with pytest.raises(ValueError, match="needs a discretised AR decoder"):
        utils.get_defaults(cfg)


def test_continuous_signal_decoder_with_discretised_ar_decoder():
    """The AR decoder models the clipped, discrete data; the signal decoder predicts
    the unclipped signal with MSE and uses no per-movie noise parameters."""
    torch.manual_seed(0)
    cfg = tiny_config(CROPS[2], discretised=True)
    cfg["hyper-parameters"]["signal-decoder-discretised"] = False
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=1)
    hub = Hub(
        vae=lvae, ar_decoder=ar_decoder, s_decoder=s_decoder, direct_denoiser=direct_denoiser,
        n_train_movies=3, n_val_movies=2,
    )
    set_mean_std(hub, _VAL_MEAN, _VAL_STD)
    batch = discrete_batch((1, 1, *CROPS[2]))
    _, s_hat, vae_losses, sd_loss, log_scale, _ = losses(hub, batch)
    assert log_scale is None
    torch.testing.assert_close(sd_loss, torch.nn.functional.mse_loss(s_hat, batch["x"]))
    assert torch.isfinite(vae_losses["elbo"])
    sd_loss.backward()
    assert not grads(hub.sd_noise_params)

    # The validation fit leaves the unused signal decoder table alone
    before = {k: v.clone() for k, v in hub.val_sd_noise_params.state_dict().items()}
    hub.fit_noise_params(
        hub.val_noise_params, hub.val_sd_noise_params, _Movies([_val_item(1.0, 0.0, 1)]), steps_per_movie=2
    )
    for k, v in hub.val_sd_noise_params.state_dict().items():
        assert torch.equal(v, before[k])


# ---------------------------------------------------------------- noise-model variants


@pytest.mark.parametrize(
    "discretised, option, expected",
    [(True, None, "logistic"), (False, None, "gaussian"), (True, "gaussian", "gaussian"), (False, "logistic", "logistic")],
)
def test_noise_distribution_option(discretised, option, expected):
    from cosdd.networks.get_models import noise_distribution

    cfg = tiny_config(CROPS[2], discretised=discretised)
    cfg["hyper-parameters"]["noise-distribution"] = option
    assert noise_distribution(cfg) == (expected, False)
    _, ar_decoder, _, _ = get_models(cfg, n_channels=1)
    assert ar_decoder.distribution == expected and not ar_decoder.dequantise


def test_noise_distribution_defaults_for_old_configs():
    """Configs saved before the options existed load as the original models."""
    from cosdd.networks.get_models import noise_distribution

    for discretised, expected in ((True, "logistic"), (False, "gaussian")):
        cfg = tiny_config(CROPS[2], discretised=discretised)
        del cfg["hyper-parameters"]["noise-distribution"], cfg["hyper-parameters"]["dequantise"]
        assert noise_distribution(cfg) == (expected, False)


@pytest.mark.parametrize(
    "discretised, option, dequantise, match",
    [(True, None, True, "dequantise"), (False, "laplace", False, "noise-distribution")],
)
def test_invalid_noise_model_options(discretised, option, dequantise, match):
    from cosdd import utils

    cfg = tiny_config(CROPS[2], discretised=discretised)
    cfg["hyper-parameters"]["noise-distribution"] = option
    cfg["hyper-parameters"]["dequantise"] = dequantise
    with pytest.raises(ValueError, match=match):
        get_models(cfg, n_channels=1)
    # Also caught when the config is read, before any data are prepared
    with pytest.raises(ValueError, match=match):
        utils.get_defaults(cfg)


def make_continuous_hub(distribution="gaussian", dequantise=False):
    torch.manual_seed(0)
    cfg = tiny_config(CROPS[2], discretised=False)
    cfg["hyper-parameters"]["noise-distribution"] = distribution
    cfg["hyper-parameters"]["dequantise"] = dequantise
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=1)
    return Hub(
        vae=lvae, ar_decoder=ar_decoder, s_decoder=s_decoder, direct_denoiser=direct_denoiser,
        n_train_movies=3, n_val_movies=2,
    )


def test_ar_data_dequantised_within_one_level():
    batch = discrete_batch((2, 1, *CROPS[2]))
    assert make_continuous_hub().ar_data(batch) is batch["x"]

    hub = make_continuous_hub(dequantise=True)
    set_mean_std(hub, *raw_discrete_batch((2, 1, *CROPS[2]))[1:])
    x_ar = hub.ar_data(batch)
    # Uniform noise one raw intensity level wide, in normalised units
    offset = (x_ar - batch["x"]) * hub.data_std
    assert offset.abs().max() <= 0.5 and offset.std() > 0.2
    assert not torch.equal(x_ar, hub.ar_data(batch))  # Fresh noise every call


def test_dequantised_noise_reaches_only_the_ar_decoder():
    hub = make_continuous_hub(distribution="logistic", dequantise=True)
    hub.eval()
    batch = discrete_batch((1, 1, *CROPS[2]))
    x, x_ar = batch["x"], hub.ar_data(batch)
    with torch.no_grad():
        torch.manual_seed(1)
        plain = hub.vae_forward(x)
        torch.manual_seed(1)
        dequantised = hub.vae_forward(x, x_ar=x_ar)
    # The encoder saw the same data, so the same latent sample
    torch.testing.assert_close(dequantised["s_code"], plain["s_code"])
    assert not torch.equal(dequantised["x_params"], plain["x_params"])


def test_nll_discrete_bound_logged_only_when_dequantising(monkeypatch):
    batch = discrete_batch((1, 1, *CROPS[2]))
    nll = torch.tensor(1.5)
    for dequantise in (False, True):
        hub = make_continuous_hub(dequantise=dequantise)
        set_mean_std(hub, 1000.0, 20.0)
        logged = {}
        monkeypatch.setattr(hub, "log", lambda name, value, **kwargs: logged.__setitem__(name, value))
        hub.log_nll_discrete_bound("train", nll, batch)
        if dequantise:
            torch.testing.assert_close(logged["nll_discrete_bound/train"], nll + torch.log(torch.tensor(20.0)))
        else:
            assert not logged


@pytest.mark.parametrize("distribution", ["gaussian", "logistic"])
def test_reconstruct_discretised_on_lattice(distribution):
    torch.manual_seed(0)
    cfg = tiny_config(CROPS[2], discretised=True)
    cfg["hyper-parameters"]["noise-distribution"] = distribution
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=1)
    hub = Hub(vae=lvae, ar_decoder=ar_decoder, s_decoder=s_decoder, direct_denoiser=direct_denoiser)
    batch = discrete_batch((2, 1, *CROPS[2]))
    x_hat = hub.reconstruct(batch["x"], **Hub.bounds(batch))["x_hat"]
    bin_width = (batch["max"] - batch["min"]) / (batch["num_vals"] - 1)
    steps = (x_hat - batch["min"]) / bin_width
    assert torch.allclose(steps, steps.round(), atol=1e-3)
    assert (steps.round() >= 0).all() and (steps.round() <= batch["num_vals"] - 1).all()
