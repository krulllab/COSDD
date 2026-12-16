"""The Hub: both noise models, free bits, learning-rate warm-up and checkpoint compatibility."""

from types import SimpleNamespace

import pytest
import torch

from cosdd.models.hub import Hub
from cosdd.models.get_models import get_models

from conftest import CROPS, DATA_MAX, DATA_MIN, make_hub, raw_batch, tiny_config


def grads(module):
    return [p.grad for p in module.parameters() if p.grad is not None and p.grad.abs().sum() > 0]


@pytest.mark.parametrize("n_dimensions", [1, 2, 3])
@pytest.mark.parametrize("discretised", [False, True])
def test_forward_backward(n_dimensions, discretised):
    hub = make_hub(n_dimensions, discretised=discretised)
    x = (raw_batch((2, 1, *CROPS[n_dimensions])) - hub.data_mean) / hub.data_std
    out = hub.vae_forward(x)
    losses = hub.vae_loss(x, out)
    assert torch.isfinite(losses["elbo"])
    losses["elbo"].backward()
    assert grads(hub.vae) and grads(hub.ar_decoder)


def test_bounds_normalised_with_data_statistics():
    hub = make_hub(2)
    bounds = hub.bounds()
    assert bounds["data_min"].item() == pytest.approx((DATA_MIN - 20.0) / 10.0)
    assert bounds["data_max"].item() == pytest.approx((DATA_MAX - 20.0) / 10.0)
    assert bounds["num_vals"].item() == DATA_MAX - DATA_MIN + 1
    assert make_hub(2, discretised=False).bounds() == {}


def test_discretised_hub_needs_bounds():
    cfg = tiny_config(CROPS[2], discretised=True)
    hub = Hub(*get_models(cfg, n_channels=1), data_mean=torch.tensor(20.0), data_std=torch.tensor(10.0))
    with pytest.raises(AssertionError, match="min and max"):
        hub.bounds()


def test_reconstruction_samples_integers_within_bounds():
    hub = make_hub(2).eval()
    out = hub.reconstruct(raw_batch((1, 1, *CROPS[2])))
    x_hat = out["x_hat"]
    assert torch.allclose(x_hat, x_hat.round(), atol=1e-3)
    assert x_hat.min() >= DATA_MIN - 1e-3 and x_hat.max() <= DATA_MAX + 1e-3


def test_checkpoint_state_dict_unchanged_by_bounds():
    """The bounds are saved as hyperparameters, not in the state dict, so the state dicts
    of models from before the discretised noise model load into the new Hub."""
    state_dict = make_hub(2, discretised=True).state_dict()
    assert "data_min" not in state_dict and "data_max" not in state_dict
    assert set(state_dict) == set(make_hub(2, discretised=False).state_dict())


def test_bounds_restored_from_checkpoint(tmp_path):
    import pytorch_lightning as pl

    hub = make_hub(2)
    trainer = pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.strategy.connect(hub)
    trainer.save_checkpoint(tmp_path / "model.ckpt", weights_only=True)
    cfg = tiny_config(CROPS[2])
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=1)
    loaded = Hub.load_from_checkpoint(
        tmp_path / "model.ckpt", vae=lvae, ar_decoder=ar_decoder, s_decoder=s_decoder, direct_denoiser=direct_denoiser
    )
    assert (loaded.data_min.item(), loaded.data_max.item()) == (DATA_MIN, DATA_MAX)


def test_free_bits_block_kl_gradient():
    x = (raw_batch((1, 1, *CROPS[2])) - 20.0) / 10.0
    hub = make_hub(2, free_bits=1e6)
    hub.vae_loss(x, hub.vae_forward(x))["kl_div"].backward()
    assert not grads(hub.vae)

    hub = make_hub(2, free_bits=0.0)
    hub.vae_loss(x, hub.vae_forward(x))["kl_div"].backward()
    assert grads(hub.vae)


def test_free_bits_only_for_first_steps():
    x = (raw_batch((1, 1, *CROPS[2])) - 20.0) / 10.0
    hub = make_hub(2, free_bits=1e6)
    hub.n_optimizer_steps.fill_(Hub.FREE_BITS_STEPS - 1)
    assert hub.vae_loss(x, hub.vae_forward(x))["kl_div"].item() == 1e6
    hub.n_optimizer_steps.fill_(Hub.FREE_BITS_STEPS)
    assert hub.vae_loss(x, hub.vae_forward(x))["kl_div"].item() < 1e6


def test_early_stopping_waits_for_lr_warmup(monkeypatch):
    """Patience and the best score only start counting once the learning rate is at its full value."""
    from pytorch_lightning.callbacks import EarlyStopping
    from cosdd.training import WarmupAwareEarlyStopping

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
    hub = make_hub(2)  # the direct denoiser has no scheduler, so two
    hub.lr_warmup_steps = 10
    schedulers = [_FakeScheduler() for _ in range(2)]
    hub.lr_schedulers = lambda: schedulers
    hub._trainer = SimpleNamespace(callback_metrics={"elbo/val": 1.0, "sd_loss/val": 2.0, "dd_loss/val": 3.0})

    hub.n_optimizer_steps.fill_(9)
    hub.on_train_epoch_end()
    assert all(s.metrics == [] for s in schedulers)

    hub.n_optimizer_steps.fill_(10)
    hub.on_train_epoch_end()
    assert [s.metrics for s in schedulers] == [[1.0], [2.0]]


def test_direct_denoiser_has_no_scheduler():
    optimizers, schedulers = make_hub(2, direct=True).configure_optimizers()
    assert len(optimizers) == 3 and len(schedulers) == 2
    assert all(o.param_groups[0]["lr"] == 0.002 for o in optimizers)
    optimizers, _ = make_hub(2, lr=1e-4).configure_optimizers()
    assert all(o.param_groups[0]["lr"] == 1e-4 for o in optimizers)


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
