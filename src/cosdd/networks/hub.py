import contextlib

import torch
import pytorch_lightning as pl
from torch import optim
import random
import numpy as np
import matplotlib.pyplot as plt

from .utils import plot_to_image
from .noise_params import MovieEmbeddings, SignalNoiseParams


class Hub(pl.LightningModule):
    """Hub to unify the training of the VAE, signal decoder and direct denoiser.


    Parameters
    ----------
    vae : torch.nn.Module
        A VAE that outputs a latent code.
    ar_decoder : torch.nn.Module
        A decoder that takes the latent code and outputs the parameters of a
        predictive distribution for the input.
    s_decoder : torch.nn.Module
        A decoder that takes the latent code and maps it into image space.
    n_grad_batches : int, optional
        The number of batches to accumulate gradients over before updating the
        weights.
    free_bits : float, optional
        Minimum KL divergence per pixel, to avoid posterior collapse early in training.
    checkpointed : bool, optional
        Whether to use activation checkpointing in the forward pass.
    n_train_movies, n_val_movies : int, optional
        Number of training and validation movies. Each gets its own noise
        parameters: a learned code conditioning the AR decoder, and a variance
        slope and intercept for the signal decoder. Batches carry each crop's
        movie index.
    fit_val_noise_params : bool, optional
        Whether validation movies are held out, with their own noise parameters
        fitted before each validation epoch. If False, validation data comes from
        the training movies, and is evaluated with their noise parameters.
    noise_fit_steps : int, optional
        Before each validation epoch, the validation movies' noise parameters
        are fitted with the rest of the model frozen, with this many steps per movie.
    noise_params_lr : float, optional
        Learning rate of the per-movie noise parameters.
        Adamax moves each parameter by at most about its learning rate per step,
        so the networks' default (0.002) would limit how far they can move in a
        realistic number of steps.
    embedding_l2 : float, optional
        Weight of the L2 penalty on the movies' AR decoder codes, added to the
        per-pixel negative log likelihood. A Gaussian prior that keeps the codes
        compact, so a held-out movie's code is fitted among the training ones.
    lr_warmup_steps : int, optional
        Optimiser steps over which every learning rate ramps linearly up to its
        full value. Adamax's first step moves every weight by the full learning
        rate in the direction of its gradient's sign, which in 4D convolutions
        (fan-in ~5000) can blow up the activations enough that a latent std
        underflows to 0 and the KL is NaN. 0 disables the warm-up. Not saved
        with checkpoints, so resuming warms up again.
    lr : float, optional
        Learning rate of the networks (VAE, AR decoder, signal decoder, direct
        denoiser). The default is Adamax's. Adamax moves every weight by up to
        about this much per step, which 4D convolutions are very sensitive to.
    freeze_vae : bool, optional
        Whether the VAE, AR decoder and AR decoder movie codes are fixed, e.g. at
        pretrained weights loaded with `load_fixed_vae`, so that only the signal
        decoder (and its noise parameters) and the direct denoiser train. The fixed
        networks stay in eval mode, so their BatchRenorm layers use their running
        statistics as at prediction; the VAE still samples its latents.
    """

    def __init__(
        self,
        vae,
        ar_decoder,
        s_decoder,
        direct_denoiser=None,
        n_grad_batches=1,
        free_bits=0,
        checkpointed=True,
        n_train_movies=1,
        n_val_movies=1,
        fit_val_noise_params=True,
        noise_fit_steps=10,
        noise_params_lr=0.02,
        embedding_l2=1e-3,
        lr_warmup_steps=0,
        lr=0.002,
        freeze_vae=False,
    ):
        self.save_hyperparameters(
            ignore=["vae", "ar_decoder", "s_decoder", "direct_denoiser"]
        )

        super().__init__()
        self.vae = vae
        self.ar_decoder = ar_decoder
        self.s_decoder = s_decoder
        self.direct_denoiser = direct_denoiser
        # Each movie's code conditioning the AR decoder, trained only by its loss
        self.noise_params = MovieEmbeddings(n_train_movies, ar_decoder.embedding_dim)
        self.val_noise_params = MovieEmbeddings(n_val_movies, ar_decoder.embedding_dim)
        # Whether the held-out codes have been started at the training codes' mean.
        # A buffer so that it survives resuming from a checkpoint.
        self.register_buffer("val_codes_started", torch.tensor(False))
        self.embedding_l2 = embedding_l2
        # Each movie's signal decoder variance slope and intercept, trained only by its loss.
        # The signal decoder can't model a movie's noise level from context the way the
        # AR decoder can, so it needs its own explicit per-movie noise parameters.
        self.sd_noise_params = SignalNoiseParams(n_train_movies)
        self.val_sd_noise_params = SignalNoiseParams(n_val_movies)
        self.fit_val_noise_params = fit_val_noise_params
        self.noise_fit_steps = noise_fit_steps
        self.noise_params_lr = noise_params_lr
        self._noise_fit_optimizer = None
        self.register_buffer("free_bits", torch.tensor(float(free_bits)))
        # Statistics every batch is normalised with (see `normalise`). Set from
        # the datamodule's training data when training starts and saved with the
        # checkpoint, so that held-out data are normalised the same way.
        self.register_buffer("data_mean", torch.tensor(float("nan")))
        self.register_buffer("data_std", torch.tensor(float("nan")))
        self.n_grad_batches = n_grad_batches
        self.lr_warmup_steps = lr_warmup_steps
        # A buffer so that resuming from a checkpoint continues the warm-up
        # (and the schedules that wait for it) instead of restarting it
        self.register_buffer("n_optimizer_steps", torch.tensor(0, dtype=torch.long))
        self.lr = lr
        self.freeze_vae = freeze_vae
        if freeze_vae:
            for module in self.fixed_modules():
                module.requires_grad_(False)
            # Set now, as well as in `train`: Lightning restores each submodule's mode
            # after validation to what it was before, without calling `train`
            self.train(self.training)

        if hasattr(vae, "checkpointed"):
            vae.checkpointed = checkpointed
        if hasattr(ar_decoder, "checkpointed"):
            ar_decoder.checkpointed = checkpointed
        if hasattr(s_decoder, "checkpointed"):
            s_decoder.checkpointed = checkpointed
        if direct_denoiser is not None:
            if hasattr(direct_denoiser, "checkpointed"):
                direct_denoiser.checkpointed = checkpointed

        self.automatic_optimization = False

        self.direct_pred = False  # Whether to use direct denoiser for prediction

    def fixed_modules(self):
        """The modules a fixed VAE keeps fixed."""
        return [self.vae, self.ar_decoder, self.noise_params, self.val_noise_params]

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_vae:
            for module in self.fixed_modules():
                module.eval()
        return self

    # Everything a fixed VAE takes from its checkpoint: the networks and codes it
    # was trained with, and the normalisation its inputs need.
    FIXED_VAE_PREFIXES = ("vae.", "ar_decoder.", "noise_params.", "val_noise_params.")
    FIXED_VAE_BUFFERS = ("data_mean", "data_std", "val_codes_started")

    def load_fixed_vae(self, checkpoint_file):
        """Loads the VAE, AR decoder, movie codes and normalisation statistics of a
        trained model's checkpoint. The signal decoder, its noise parameters and
        the direct denoiser keep their fresh weights."""
        state_dict = torch.load(checkpoint_file, map_location="cpu", weights_only=False)["state_dict"]
        wanted = lambda k: k.startswith(self.FIXED_VAE_PREFIXES) or k in self.FIXED_VAE_BUFFERS
        fixed = {k: v for k, v in state_dict.items() if wanted(k)}
        missing = [k for k in self.state_dict() if wanted(k) and k not in fixed]
        if missing:
            raise KeyError(f"{checkpoint_file} has no {', '.join(missing)}")
        # Not strict, as the other modules aren't loaded. Shape mismatches still raise.
        self.load_state_dict(fixed, strict=False)
        self.check_mean_std()

    def on_train_epoch_start(self):
        # Keep the fixed modules out of train mode however Lightning set the modes
        self.train(self.training)

    def on_fit_start(self):
        if self.freeze_vae:
            # Keep the normalisation the fixed VAE was trained with
            return
        datamodule = getattr(self.trainer, "datamodule", None)
        if getattr(datamodule, "data_mean", None) is not None:
            self.data_mean.fill_(float(datamodule.data_mean))
            self.data_std.fill_(float(datamodule.data_std))

    def check_mean_std(self):
        assert torch.isfinite(self.data_mean) and torch.isfinite(self.data_std), (
            "The model has no normalisation statistics. They are set from the datamodule when "
            "training starts; a checkpoint from before they were stored needs retraining."
        )

    def normalise(self, batch):
        """A batch of raw intensities from `cosdd.data`, normalised with the training data's statistics.

        Also adds the discretisation's `num_vals`, the number of intensity levels between
        the raw bounds, and normalises the bounds. These are NaN, and unused, without a
        discretised noise model.
        """
        self.check_mean_std()
        mean, std = self.data_mean, self.data_std
        return dict(
            batch,
            x=(batch["x"] - mean) / std,
            min=(batch["min"] - mean) / std,
            max=(batch["max"] - mean) / std,
            num_vals=batch["max"] - batch["min"] + 1,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        # On the device and outside autocast, so in float32
        if isinstance(batch, dict):
            return self.normalise(batch)
        # Prediction batches are just images
        self.check_mean_std()
        return (batch - self.data_mean) / self.data_std

    def on_load_checkpoint(self, checkpoint):
        # Checkpoints from before the normalisation statistics were stored.
        # Leave them as NaN so that prediction refuses to use them.
        state_dict = checkpoint["state_dict"]
        for name in ("data_mean", "data_std"):
            if name not in state_dict:
                print(f"Checkpoint has no `{name}`; it predates stored normalisation statistics.")
                state_dict[name] = torch.tensor(float("nan"))
        if "n_optimizer_steps" not in state_dict:
            # Checkpoints from before the step count was stored. Resuming from
            # one restarts the learning-rate warm-up.
            print("Checkpoint has no `n_optimizer_steps`; it predates the stored step count.")
            state_dict["n_optimizer_steps"] = torch.tensor(0, dtype=torch.long)

    def vae_forward(self, x, embedding=None, x_ar=None):
        """`x_ar` is the AR decoder's data, if not `x` (see `ar_data`)."""
        vae_out = self.vae(x)
        s_code = vae_out["s_code"]

        x_params = self.ar_decoder(x if x_ar is None else x_ar, s_code, embedding)
        out = {
            "s_code": s_code,
            "q_list": vae_out["q_list"],
            "p_list": vae_out["p_list"],
            "x_params": x_params,
        }
        return out

    def s_decoder_forward(self, s_code, return_log_scale=False):
        """The signal decoder's estimate from the detached `s_code`. With `return_log_scale`,
        also its predicted log scale (None unless it predicts one)."""
        return self.s_decoder(s_code.detach(), return_log_scale=return_log_scale)

    def direct_denoiser_forward(self, x):
        s_direct = self.direct_denoiser(x)
        return s_direct

    def get_optimizer_scheduler(self, params):
        optimizer = optim.Adamax(params, lr=self.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.1, patience=20
        )
        return optimizer, scheduler

    def optimizer_names(self):
        """Names of `configure_optimizers`' optimisers, in order. The first `len(scheduler_names())` have schedulers."""
        names = ["sd"] if self.freeze_vae else ["vae", "sd"]
        if self.direct_denoiser is not None:
            names.append("dd")
        return names

    def scheduler_names(self):
        return ["sd"] if self.freeze_vae else ["vae", "sd"]

    def get_optimizer(self, name):
        optimizers = self.optimizers()
        # Lightning returns a lone optimiser rather than a list of one
        optimizers = optimizers if isinstance(optimizers, list) else [optimizers]
        return optimizers[self.optimizer_names().index(name)]

    def get_scheduler(self, name):
        schedulers = self.lr_schedulers()
        schedulers = schedulers if isinstance(schedulers, list) else [schedulers]
        return schedulers[self.scheduler_names().index(name)]

    def configure_optimizers(self):
        optimizers = []
        schedulers = []

        if not self.freeze_vae:
            vae_params = [
                {"params": list(self.vae.parameters()) + list(self.ar_decoder.parameters())},
                {"params": list(self.noise_params.parameters()), "lr": self.noise_params_lr},
            ]
            vae_optimizer, vae_scheduler = self.get_optimizer_scheduler(vae_params)
            optimizers.append(vae_optimizer)
            schedulers.append(vae_scheduler)

        sd_params = [{"params": list(self.s_decoder.parameters())}]
        if self.s_decoder.uses_noise_table:
            sd_params.append({"params": list(self.sd_noise_params.parameters()), "lr": self.noise_params_lr})
        sd_optimizer, sd_scheduler = self.get_optimizer_scheduler(sd_params)
        optimizers.append(sd_optimizer)
        schedulers.append(sd_scheduler)

        if self.direct_denoiser is not None:
            dd_params = self.direct_denoiser.parameters()
            dd_optimizer, _ = self.get_optimizer_scheduler(dd_params)  # DirectDenoiser has a moving target so shouldn't use a scheduler
            optimizers.append(dd_optimizer)

        return optimizers, schedulers

    def embedding_penalty(self, embedding):
        """L2 penalty (Gaussian prior) on the batch's movie codes, per pixel like the NLL."""
        if embedding is None:
            return 0.0
        return self.embedding_l2 * embedding.float().pow(2).sum(-1).mean()

    def vae_loss(self, x, out, embedding=None, data_min=None, data_max=None, num_vals=None):
        """Losses of the VAE. `loss` is the objective: the ELBO plus the penalty on movie codes."""
        losses = {}
        kl_div = self.vae.kl_divergence(out["q_list"], out["p_list"])
        kl_div = kl_div / x.numel()
        kl_div = torch.maximum(kl_div, self.free_bits)
        nll = -self.ar_decoder.loglikelihood(
            x, out["x_params"], data_min=data_min, data_max=data_max, num_vals=num_vals
        ).mean()
        elbo = kl_div + nll
        losses["elbo"] = elbo
        losses["kl_div"] = kl_div
        losses["nll"] = nll
        losses["loss"] = elbo + self.embedding_penalty(embedding)
        return losses

    def ar_data(self, batch):
        """The AR decoder's input and target: the batch's data, dequantised if the AR decoder is.

        Dequantising adds uniform noise one intensity level wide, i.e. 1 / std in
        normalised units, so that a continuous density can't win likelihood by
        concentrating on the integers. The encoder and the signal decoder see the
        data as it is.
        """
        x = batch["x"]
        if not self.ar_decoder.dequantise:
            return x
        return x + (torch.rand_like(x) - 0.5) / self.data_std

    def log_nll_discrete_bound(self, split, nll, batch):
        """Logs, for a dequantised AR decoder, an upper bound on the NLL of the integer data.

        By Jensen's inequality, the dequantised density's NLL plus the log of the
        bin width, -log std in normalised units, bounds the NLL of the pmf found by
        integrating the density over each bin. This is comparable with discretised models' NLL.
        """
        if self.ar_decoder.dequantise:
            bound = nll + torch.log(self.data_std.float())
            self.log(f"nll_discrete_bound/{split}", bound, on_step=False, on_epoch=True)

    def s_decoder_loss(
        self, x, s_hat, log_slope=None, intercept=None, data_min=None, data_max=None, num_vals=None, log_scale=None
    ):
        """`log_scale` is the signal decoder's predicted log scale, if it predicts one."""
        sd_loss, log_scale = self.s_decoder.loss(
            x, s_hat, data_min=data_min, data_max=data_max, num_vals=num_vals, log_slope=log_slope,
            intercept=intercept, log_scale=log_scale,
        )
        if log_scale is not None:
            log_scale = torch.median(log_scale)
        return sd_loss.mean(), log_scale

    def direct_denoiser_loss(self, s_hat, s_direct):
        dd_loss = self.direct_denoiser.loss(s_hat.detach(), s_direct).mean()
        return dd_loss

    def in_lr_warmup(self):
        """Whether learning rates are still warming up. Schedules that monitor
        validation losses (plateau LR reduction, early stopping) wait until it ends."""
        return int(self.n_optimizer_steps) < self.lr_warmup_steps

    def optimizer_step_with_warmup(self, name):
        """Steps optimiser `name` (see `optimizer_names`), with its learning rates scaled during the warm-up."""
        optimizer = self.get_optimizer(name)
        n_steps = int(self.n_optimizer_steps)
        if n_steps <= self.lr_warmup_steps:
            factor = min(1.0, (n_steps + 1) / max(self.lr_warmup_steps, 1))
            for group in optimizer.optimizer.param_groups:
                group.setdefault("warmup_base_lr", group["lr"])
                group["lr"] = group["warmup_base_lr"] * factor
        optimizer.step()
        optimizer.zero_grad()

    @staticmethod
    def bounds(batch):
        return dict(data_min=batch["min"], data_max=batch["max"], num_vals=batch["num_vals"])

    def training_step(self, batch, batch_idx):
        x = batch["x"]
        step = (batch_idx + 1) % self.n_grad_batches == 0
        if self.freeze_vae:
            # The AR decoder isn't needed: only its loss trains the VAE
            with torch.no_grad():
                s_code = self.vae(x)["s_code"]
        else:
            x_ar = self.ar_data(batch)
            embedding = self.noise_params(batch["movie_idx"])
            vae_out = self.vae_forward(x, embedding, x_ar)
            vae_losses = self.vae_loss(x_ar, vae_out, embedding, **self.bounds(batch))
            self.manual_backward(vae_losses["loss"])
            self.log("elbo/train", vae_losses["elbo"], on_step=False, on_epoch=True)
            self.log("kl_div/train", vae_losses["kl_div"], on_step=False, on_epoch=True)
            self.log("nll/train", vae_losses["nll"], on_step=False, on_epoch=True)
            self.log_nll_discrete_bound("train", vae_losses["nll"], batch)
            if step:
                self.optimizer_step_with_warmup("vae")
            s_code = vae_out["s_code"]

        s_hat, pred_log_scale = self.s_decoder_forward(s_code, return_log_scale=True)
        log_slope, intercept = self.sd_noise_params(batch["movie_idx"])
        sd_loss, log_scale = self.s_decoder_loss(
            x, s_hat, log_slope, intercept, **self.bounds(batch), log_scale=pred_log_scale
        )
        self.manual_backward(sd_loss)
        self.log("sd_loss/train", sd_loss, on_step=False, on_epoch=True)
        if log_scale is not None:
            self.log("logscale/train", log_scale, on_step=False, on_epoch=True)
        if step:
            self.optimizer_step_with_warmup("sd")

        if self.direct_denoiser is not None:
            s_direct = self.direct_denoiser_forward(x)
            dd_loss = self.direct_denoiser_loss(s_hat, s_direct)
            self.manual_backward(dd_loss)
            self.log("dd_loss/train", dd_loss, on_step=False, on_epoch=True)
            if step:
                self.optimizer_step_with_warmup("dd")
        if step:
            self.n_optimizer_steps += 1

    def on_train_epoch_end(self):
        if self.in_lr_warmup():
            # Validation losses during the warm-up would set the plateau schedulers'
            # best values and patience counts before the learning rate is at its full value
            return
        if not self.freeze_vae:
            self.get_scheduler("vae").step(self.trainer.callback_metrics["elbo/val"])
        self.get_scheduler("sd").step(self.trainer.callback_metrics["sd_loss/val"])

    def log_image(self, img, img_name):
        normalised_img = (img - np.percentile(img, 1)) / (
            np.percentile(img, 99) - np.percentile(img, 1)
        )
        clamped_img = np.clip(normalised_img, 0, 1)
        self.trainer.logger.experiment.add_image(
            img_name, clamped_img, self.current_epoch
        )

    def log_val_images(self, x, samples, mmse, direct):
        n_channels = x.shape[1]
        d = x.ndim - 2
        if d == 1:
            # Make 1D plots
            for ch in range(n_channels):
                figure = plt.figure()
                plt.plot(x[0, ch].cpu().float(), label="Noisy", color="blue")
                for j in range(samples.size(0)):
                    plt.plot(samples[j][ch].cpu().float(), color="orange", alpha=0.5)
                plt.plot(mmse[0, ch].cpu().float(), label="Denoised", color="orange")
                if direct is not None:
                    plt.plot(direct[0, ch].cpu().float(), label="Direct", color="green")
                plt.legend()
                img = plot_to_image(figure)
                self.log_image(img, f"channel_{ch}")
                plt.close(figure)
        else:
            if d == 3:
                # Show the first slice of z-stack as image
                x = x[:, :, 0]
                samples = samples[:, :, 0]
                mmse = mmse[:, :, 0]
                if direct is not None:
                    direct = direct[:, :, 0]
            elif d == 4:
                # Show the first slice of first frame as image
                x = x[:, :, 0, 0]
                samples = samples[:, :, 0, 0]
                mmse = mmse[:, :, 0, 0]
                if direct is not None:
                    direct = direct[:, :, 0, 0]
            # Show 2D images. Only shows first 3 channels
            self.log_image(x[0, :3].cpu().float().numpy(), "inputs/noisy")
            self.log_image(samples[0, :3].cpu().float().numpy(), "outputs/sample 1")
            self.log_image(samples[1, :3].cpu().float().numpy(), "outputs/sample 2")
            self.log_image(
                mmse[0, :3].cpu().float().numpy(), "outputs/mmse (10 samples)"
            )
            if direct is not None:
                self.log_image(
                    direct[0, :3].cpu().float().numpy(), "outputs/direct estimate"
                )

    def val_tables(self):
        """Noise parameter tables indexed by validation batches' movie indices."""
        if self.fit_val_noise_params:
            return self.val_noise_params, self.val_sd_noise_params
        return self.noise_params, self.sd_noise_params

    def validation_step(self, batch, batch_idx):
        x = batch["x"]
        x_ar = self.ar_data(batch)
        table, sd_table = self.val_tables()
        embedding = table(batch["movie_idx"])
        vae_out = self.vae_forward(x, embedding, x_ar)
        vae_losses = self.vae_loss(x_ar, vae_out, embedding, **self.bounds(batch))
        self.log("elbo/val", vae_losses["elbo"], on_step=False, on_epoch=True)
        self.log("kl_div/val", vae_losses["kl_div"], on_step=False, on_epoch=True)
        self.log("nll/val", vae_losses["nll"], on_step=False, on_epoch=True)
        self.log_nll_discrete_bound("val", vae_losses["nll"], batch)

        s_hat, pred_log_scale = self.s_decoder_forward(vae_out["s_code"], return_log_scale=True)
        log_slope, intercept = sd_table(batch["movie_idx"])
        sd_loss, log_scale = self.s_decoder_loss(
            x, s_hat, log_slope, intercept, **self.bounds(batch), log_scale=pred_log_scale
        )
        self.log("sd_loss/val", sd_loss, on_step=False, on_epoch=True)
        if log_scale is not None:
            self.log("logscale/val", log_scale, on_step=False, on_epoch=True)

        if self.direct_denoiser is not None:
            s_direct = self.direct_denoiser_forward(x)
            dd_loss = self.direct_denoiser_loss(s_hat, s_direct)
            self.log("dd_loss/val", dd_loss, on_step=False, on_epoch=True)

        if batch_idx == 0:
            idx = random.randint(0, x.shape[0] - 1)
            s_code = self.vae(x[idx : idx + 1].repeat_interleave(10, 0))["s_code"]
            s_hat = self.s_decoder_forward(s_code)
            mmse = torch.mean(s_hat, 0, keepdim=True)
            if self.direct_denoiser is not None:
                s_direct = self.direct_denoiser_forward(x[idx : idx + 1])
            else:
                s_direct = None
            self.log_val_images(x[idx : idx + 1], s_hat, mmse, s_direct)
        
    def on_validation_epoch_start(self):
        if self.trainer.sanity_checking or self.noise_fit_steps == 0 or not self.fit_val_noise_params:
            return
        val_set = getattr(getattr(self.trainer, "datamodule", None), "val_set", None)
        if val_set is not None:
            if not self.val_codes_started:
                # Start where the network has seen codes, not at a random point.
                # After this, each fit warm-starts from the previous epoch's codes.
                self.val_noise_params.start_at_mean_of(self.noise_params)
                self.val_codes_started.fill_(True)
            self.fit_noise_params(
                self.val_noise_params, self.val_sd_noise_params, val_set, self.noise_fit_steps
            )

    def _autocast(self):
        """The autocast context the trainer uses for steps, which it doesn't apply to hooks."""
        precision = str(self._trainer.precision) if self._trainer is not None else "32"
        if "bf16" in precision:
            return torch.autocast(self.device.type, dtype=torch.bfloat16)
        if precision.startswith("16"):
            return torch.autocast(self.device.type, dtype=torch.float16)
        return contextlib.nullcontext()

    def fit_noise_params(self, table, sd_table, dataset, steps_per_movie):
        """Fits held-out movies' noise parameters with the rest of the model frozen.

        Each table is fitted with the loss that trains its training-movie
        counterpart: the AR decoder's movie codes (`table`) with its negative
        log likelihood plus the codes' penalty, and the signal decoder's slopes and intercepts
        (`sd_table`) with its loss. Uses fresh random crops from `dataset`,
        whose items' movie indices index both tables, and warm-starts from the
        tables' current values. Each step uses one random crop from each movie.
        A fixed VAE keeps its codes, so only `sd_table` is fitted.
        """
        fit_ar = not self.freeze_vae
        # Only a discretised signal decoder without a predicted scale uses its table
        fit_sd = self.s_decoder.uses_noise_table
        if not (fit_ar or fit_sd):
            return
        params = (list(table.parameters()) if fit_ar else []) + (list(sd_table.parameters()) if fit_sd else [])
        if self._noise_fit_optimizer is None:
            self._noise_fit_optimizer = optim.Adam(params, lr=self.noise_params_lr)
        was_training = self.training
        self.eval()  # Keep held-out data out of BatchRenorm's running statistics
        # Validation runs under inference mode, where gradients can't be recorded
        with torch.inference_mode(False), torch.enable_grad(), self._autocast():
            for _ in range(steps_per_movie):
                for movie_idx in range(dataset.n_movies):
                    batch = torch.utils.data.default_collate([dataset.movie_item(movie_idx)])
                    batch = self.normalise({k: v.to(self.device) for k, v in batch.items()})
                    x = batch["x"]
                    with torch.no_grad():
                        s_code = self.vae(x)["s_code"]
                        s_hat = self.s_decoder(s_code)
                    loss = 0.0
                    if fit_ar:
                        embedding = table(batch["movie_idx"])
                        x_ar = self.ar_data(batch)
                        x_params = self.ar_decoder(x_ar, s_code, embedding)
                        nll = -self.ar_decoder.loglikelihood(x_ar, x_params, **self.bounds(batch)).mean()
                        loss = nll + self.embedding_penalty(embedding)
                    if fit_sd:
                        log_slope, intercept = sd_table(batch["movie_idx"])
                        sd_loss, _ = self.s_decoder_loss(x, s_hat, log_slope, intercept, **self.bounds(batch))
                        # The two losses depend on separate tables, so their sum fits
                        # each table to its own loss
                        loss = loss + sd_loss
                    self._noise_fit_optimizer.zero_grad()
                    # Only into the tables, so the model's accumulated gradients are untouched
                    loss.backward(inputs=params)
                    self._noise_fit_optimizer.step()
        self.train(was_training)

    @staticmethod
    def _movie_names(dataset, n_movies):
        """Names for each movie index: `<index>_<directory name>`, or just the index."""
        directories = getattr(dataset, "data_directories", None)
        if directories is None or len(directories) != n_movies:
            return [f"{i:03d}" for i in range(n_movies)]
        # The index keeps names unique if a directory is listed twice
        return [f"{i:03d}_{getattr(d, 'name', d)}" for i, d in enumerate(directories)]

    def log_noise_params(self):
        """Logs every movie's noise parameters to TensorBoard.

        Per movie, as scalars under `noise_params/<split>/<parameter>/<movie>`:
        each component of the AR decoder's code and its norm, and the signal
        decoder's log variance slope and intercept. For held-out movies, also
        the distance from the code to the nearest training movie's code, which
        shows whether the fit lands among the training codes. Also logs the
        parameters' spread across training movies, and histograms.
        """
        logger = getattr(self.trainer, "logger", None)
        experiment = getattr(logger, "experiment", None)
        if experiment is None or not hasattr(experiment, "add_scalar"):
            return
        datamodule = getattr(self.trainer, "datamodule", None)
        splits = {
            "train": (self.noise_params, self.sd_noise_params, getattr(datamodule, "train_set", None)),
        }
        if self.fit_val_noise_params:
            splits["val"] = (self.val_noise_params, self.val_sd_noise_params, getattr(datamodule, "val_set", None))
        step = self.current_epoch
        with torch.no_grad():
            for split, (table, sd_table, dataset) in splits.items():
                codes = table.weight
                n_movies = codes.shape[0]
                idx = torch.arange(n_movies, device=codes.device)
                params = {f"ar_code_{k}": codes[:, k] for k in range(codes.shape[1])}
                params["ar_code_norm"] = codes.norm(dim=1)
                if split == "val":
                    distances = torch.cdist(codes.float(), self.noise_params.weight.float())
                    params["ar_code_distance_to_train"] = distances.min(dim=1).values
                if self.s_decoder.uses_noise_table:
                    log_slope, intercept = sd_table(idx)
                    params.update(sd_log_slope=log_slope, sd_intercept=intercept)
                names = self._movie_names(dataset, n_movies)
                for param, values in params.items():
                    values = values.float().cpu()
                    for name, value in zip(names, values):
                        experiment.add_scalar(f"noise_params/{split}/{param}/{name}", value.item(), step)
                    if n_movies > 1:
                        experiment.add_histogram(f"noise_params_hist/{split}/{param}", values, step)
                        if split == "train":
                            # How far apart the movies are, e.g. exp(std of log slopes)
                            experiment.add_scalar(f"noise_params_spread/{param}", values.std().item(), step)

    def on_validation_epoch_end(self):
        if not getattr(self.trainer, "sanity_checking", False):
            self.log_noise_params()
        if self.current_epoch == 0:
            print("To monitor losses, enter into your terminal: tensorboard --logdir checkpoints")
        if self.current_epoch == 20:
            # Empirically, 5 epochs with free bits is enough to avoid posterior collapse.
            self.register_buffer("free_bits", torch.zeros_like(self.free_bits))

    def predict_step(self, batch, _):
        if self.direct_pred == True:
            if self.direct_denoiser is not None:
                s_hat = self.direct_denoiser(batch)
            else:
                print(
                    "Direct denoiser not trained. Set use_direct_denoiser in training script to True."
                )
                return
        else:
            vae_out = self.vae(batch)
            s_code = vae_out["s_code"]
            s_hat = self.s_decoder(s_code)
        # Back to the input's intensity units. In float32: raw intensities are in the
        # thousands, where bfloat16 is only accurate to tens of counts.
        return s_hat.float() * self.data_std + self.data_mean

    @torch.no_grad()
    def sample_prior(self, n_imgs, movie_idx=None, data_min=None, data_max=None, num_vals=None):
        """`movie_idx` [n_imgs] picks training movies whose noise the samples have; defaults to a zero code.

        A discretised AR decoder needs the data's bounds, e.g. `**Hub.bounds(batch)`.
        """
        self.eval()
        self.vae.mode_pred = True
        s_code = self.vae.sample_from_prior(n_imgs)
        s = self.s_decoder(s_code)
        embedding = None if movie_idx is None else self.noise_params(movie_idx)
        x = self.ar_decoder.sample(s_code, embedding, data_min=data_min, data_max=data_max, num_vals=num_vals)
        return {"x": x, "s": s}

    @torch.no_grad()
    def reconstruct(self, x, movie_idx=None, data_min=None, data_max=None, num_vals=None):
        """`movie_idx` [B] picks training movies whose noise the reconstructions have; defaults to a zero code.

        A discretised AR decoder needs the data's bounds, e.g. `**Hub.bounds(batch)`.
        """
        self.eval()
        s_code = self.vae(x)["s_code"]
        s_hat = self.s_decoder(s_code)
        embedding = None if movie_idx is None else self.noise_params(movie_idx)
        x_hat = self.ar_decoder.sample(s_code, embedding, data_min=data_min, data_max=data_max, num_vals=num_vals)
        return {"x_hat": x_hat, "s_hat": s_hat}
