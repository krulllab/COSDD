import torch
import pytorch_lightning as pl
from torch import optim
import random
import numpy as np
import matplotlib.pyplot as plt

from .utils import plot_to_image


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
    data_mean : torch.tensor, optional
        The mean of the training data. Used to normalise the data.
    data_std : torch.tensor, optional
        The standard deviation of the training data. Used to normalise the data.
    data_min, data_max : torch.tensor, optional
        The minimum and maximum raw intensity of the training data. Needed only
        by a discretised AR decoder, whose support is the integers between them.
    n_grad_batches : int, optional
        The number of batches to accumulate gradients over before updating the
        weights.
    checkpointed : bool, optional
        Whether to use activation checkpointing in the forward pass.
    free_bits : float, optional
        Minimum KL divergence per pixel for the first `FREE_BITS_STEPS`
        optimiser steps, to avoid posterior collapse early in training. 0
        disables it.
    lr_warmup_steps : int, optional
        Optimiser steps over which every learning rate ramps linearly up to its
        full value. Plateau schedulers and early stopping wait until it ends.
        0 disables the warm-up.
    lr : float, optional
        Learning rate of every optimiser (Adamax).
    """

    # Optimiser steps that free bits are applied for. Empirically enough to avoid posterior collapse.
    FREE_BITS_STEPS = 1000

    def __init__(
        self,
        vae,
        ar_decoder,
        s_decoder,
        direct_denoiser=None,
        data_mean=torch.tensor(0),
        data_std=torch.tensor(1),
        data_min=None,
        data_max=None,
        n_grad_batches=1,
        checkpointed=True,
        free_bits=0.0,
        lr_warmup_steps=0,
        lr=0.002,
    ):
        self.save_hyperparameters(
            ignore=["vae", "ar_decoder", "s_decoder", "direct_denoiser"]
        )

        super().__init__()
        self.vae = vae
        self.ar_decoder = ar_decoder
        self.s_decoder = s_decoder
        self.direct_denoiser = direct_denoiser
        self.register_buffer("data_mean", data_mean)
        self.register_buffer("data_std", data_std)
        # Restored from the hyperparameters rather than the state dict, so that
        # checkpoints from before these existed still load. NaN when not given.
        as_bound = lambda v: torch.as_tensor(float("nan") if v is None else v, dtype=torch.float32)
        self.register_buffer("data_min", as_bound(data_min), persistent=False)
        self.register_buffer("data_max", as_bound(data_max), persistent=False)
        self.n_grad_batches = n_grad_batches
        self.free_bits = float(free_bits)
        self.lr_warmup_steps = lr_warmup_steps
        self.lr = lr
        # Saved, so that a resumed training run continues its warm-up where it stopped
        self.register_buffer("n_optimizer_steps", torch.tensor(0, dtype=torch.long))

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

    def on_load_checkpoint(self, checkpoint):
        # Checkpoints from before the step count was stored. Resuming
        # training from one starts the learning-rate warm-up again.
        checkpoint["state_dict"].setdefault("n_optimizer_steps", torch.tensor(0, dtype=torch.long))

    def bounds(self):
        """The data's bounds, as a discretised AR decoder needs them: min and max in
        normalised units, and the number of integer intensity levels from min to max.
        Empty for a continuous AR decoder."""
        if not getattr(self.ar_decoder, "discretised", False):
            return {}
        assert torch.isfinite(self.data_min) and torch.isfinite(self.data_max), (
            "A discretised noise model needs the data's min and max (Hub `data_min` and `data_max`)."
        )
        return dict(
            data_min=(self.data_min - self.data_mean) / self.data_std,
            data_max=(self.data_max - self.data_mean) / self.data_std,
            num_vals=self.data_max - self.data_min + 1,
        )

    def vae_forward(self, x):
        vae_out = self.vae(x)
        s_code = vae_out["s_code"]

        x_params = self.ar_decoder(x, s_code)
        out = {
            "s_code": s_code,
            "q_list": vae_out["q_list"],
            "p_list": vae_out["p_list"],
            "x_params": x_params,
        }
        return out

    def s_decoder_forward(self, s_code):
        s_hat = self.s_decoder(s_code.detach())
        return s_hat

    def direct_denoiser_forward(self, x):
        s_direct = self.direct_denoiser(x)
        return s_direct

    def get_optimizer_scheduler(self, params):
        optimizer = optim.Adamax(params, lr=self.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.1, patience=25
        )
        return optimizer, scheduler

    def configure_optimizers(self):
        optimizers = []
        schedulers = []

        vae_params = list(self.vae.parameters()) + list(self.ar_decoder.parameters())
        vae_optimizer, vae_scheduler = self.get_optimizer_scheduler(vae_params)
        optimizers.append(vae_optimizer)
        schedulers.append(vae_scheduler)

        sd_params = self.s_decoder.parameters()
        sd_optimizer, sd_scheduler = self.get_optimizer_scheduler(sd_params)
        optimizers.append(sd_optimizer)
        schedulers.append(sd_scheduler)

        if self.direct_denoiser is not None:
            dd_params = self.direct_denoiser.parameters()
            # The direct denoiser's target, the signal decoder's output, keeps
            # moving, so its loss plateauing doesn't mean it should slow down
            dd_optimizer, _ = self.get_optimizer_scheduler(dd_params)
            optimizers.append(dd_optimizer)

        return optimizers, schedulers

    def vae_loss(self, x, out):
        losses = {}
        kl_div = self.vae.kl_divergence(out["q_list"], out["p_list"])
        kl_div = kl_div / x.numel()
        if self.free_bits > 0 and int(self.n_optimizer_steps) < self.FREE_BITS_STEPS:
            kl_div = torch.clamp(kl_div, min=self.free_bits)
        nll =-self.ar_decoder.loglikelihood(x, out["x_params"], **self.bounds()).mean()
        elbo = kl_div + nll
        losses["elbo"] = elbo
        losses["kl_div"] = kl_div
        losses["nll"] = nll
        return losses

    def s_decoder_loss(self, x, s_hat):
        sd_loss = self.s_decoder.loss(x, s_hat).mean()
        return sd_loss

    def direct_denoiser_loss(self, s_hat, s_direct):
        dd_loss = self.direct_denoiser.loss(s_hat.detach(), s_direct).mean()
        return dd_loss

    def in_lr_warmup(self):
        """Whether learning rates are still warming up. Schedules that monitor
        validation losses (plateau LR reduction, early stopping) wait until it ends."""
        return int(self.n_optimizer_steps) < self.lr_warmup_steps

    def optimizer_step_with_warmup(self, optimizer):
        """Steps `optimizer`, with its learning rates scaled during the warm-up."""
        n_steps = int(self.n_optimizer_steps)
        if n_steps <= self.lr_warmup_steps:
            factor = min(1.0, (n_steps + 1) / max(self.lr_warmup_steps, 1))
            for group in optimizer.optimizer.param_groups:
                group.setdefault("warmup_base_lr", group["lr"])
                group["lr"] = group["warmup_base_lr"] * factor
        optimizer.step()
        optimizer.zero_grad()

    def training_step(self, batch, batch_idx):
        step = (batch_idx + 1) % self.n_grad_batches == 0
        optimizers = self.optimizers()
        x = (batch - self.data_mean) / self.data_std
        vae_out = self.vae_forward(x)
        vae_losses = self.vae_loss(x, vae_out)
        self.manual_backward(vae_losses["elbo"])
        self.log("elbo/train", vae_losses["elbo"], on_step=False, on_epoch=True)
        self.log("kl_div/train", vae_losses["kl_div"], on_step=False, on_epoch=True)
        self.log("nll/train", vae_losses["nll"], on_step=False, on_epoch=True)
        if step:
            self.optimizer_step_with_warmup(optimizers[0])

        s_hat = self.s_decoder_forward(vae_out["s_code"])
        sd_loss = self.s_decoder_loss(x, s_hat)
        self.manual_backward(sd_loss)
        self.log("sd_loss/train", sd_loss, on_step=False, on_epoch=True)
        if step:
            self.optimizer_step_with_warmup(optimizers[1])

        if self.direct_denoiser is not None:
            s_direct = self.direct_denoiser_forward(x)
            dd_loss = self.direct_denoiser_loss(s_hat, s_direct)
            self.manual_backward(dd_loss)
            self.log("dd_loss/train", dd_loss, on_step=False, on_epoch=True)
            if step:
                self.optimizer_step_with_warmup(optimizers[2])
        if step:
            self.n_optimizer_steps += 1

    def on_train_epoch_end(self):
        if self.in_lr_warmup():
            # Validation losses during the warm-up would set the plateau schedulers'
            # best values and patience counts before the learning rate is at its full value
            return
        schedulers = self.lr_schedulers()
        vae_scheduler = schedulers[0]
        vae_scheduler.step(self.trainer.callback_metrics["elbo/val"])

        sd_scheduler = schedulers[1]
        sd_scheduler.step(self.trainer.callback_metrics["sd_loss/val"])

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

    def validation_step(self, batch, batch_idx):
        x = (batch - self.data_mean) / self.data_std
        vae_out = self.vae_forward(x)
        vae_losses = self.vae_loss(x, vae_out)
        self.log("elbo/val", vae_losses["elbo"], on_step=False, on_epoch=True)
        self.log("kl_div/val", vae_losses["kl_div"], on_step=False, on_epoch=True)
        self.log("nll/val", vae_losses["nll"], on_step=False, on_epoch=True)

        s_hat = self.s_decoder_forward(vae_out["s_code"])
        sd_loss = self.s_decoder_loss(x, s_hat)
        self.log("sd_loss/val", sd_loss, on_step=False, on_epoch=True)

        if self.direct_denoiser is not None:
            s_direct = self.direct_denoiser_forward(x)
            dd_loss = self.direct_denoiser_loss(s_hat, s_direct)
            self.log("dd_loss/val", dd_loss, on_step=False, on_epoch=True)

        if batch_idx == 0:
            idx = random.randint(0, x.shape[0] - 1)
            # Only the latent code is needed, not the AR decoder's output
            s_code = self.vae(x[idx : idx + 1].repeat_interleave(10, 0))["s_code"]
            s_hat = self.s_decoder_forward(s_code)
            mmse = torch.mean(s_hat, 0, keepdim=True)
            if self.direct_denoiser is not None:
                s_direct = self.direct_denoiser_forward(x[idx : idx + 1])
            else:
                s_direct = None
            self.log_val_images(x[idx : idx + 1], s_hat, mmse, s_direct)
        
    def on_validation_epoch_end(self):
        if self.current_epoch == 0:
            print("To monitor losses, enter into your terminal: tensorboard --logdir checkpoints")

    def predict_step(self, batch, _):
        x = (batch - self.data_mean) / self.data_std
        if self.direct_pred == True:
            if self.direct_denoiser is not None:
                s_hat = self.direct_denoiser(x)
            else:
                print(
                    "Direct denoiser not trained. Set use_direct_denoiser in training script to True."
                )
                return
        else:
            vae_out = self.vae(x)
            s_code = vae_out["s_code"]
            s_hat = self.s_decoder(s_code)

        return s_hat * self.data_std + self.data_mean

    @torch.no_grad()
    def sample_prior(self, n_imgs):
        self.eval()
        self.vae.mode_pred = True
        s_code = self.vae.sample_from_prior(n_imgs)
        s = self.s_decoder(s_code)
        s = s * self.data_std + self.data_mean
        x = self.ar_decoder.sample(s_code, **self.bounds())
        x = x * self.data_std + self.data_mean

        return {"x": x, "s": s}

    @torch.no_grad()
    def reconstruct(self, x):
        self.eval()
        x = (x - self.data_mean) / self.data_std
        s_code = self.vae(x)["s_code"]
        s_hat = self.s_decoder(s_code)
        x_hat = self.ar_decoder.sample(s_code, **self.bounds())
        s_hat = s_hat * self.data_std + self.data_mean
        x_hat = x_hat * self.data_std + self.data_mean

        return {"x_hat": x_hat, "s_hat": s_hat}
