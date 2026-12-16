import random

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
from torch import optim

from .utils import plot_to_image


class SupervisedDenoiser(pl.LightningModule):
    """Supervised baseline: the direct denoiser's UNet trained with MSE against ground truth.

    Batches carry raw noisy images `x` and ground truth `y`. The model normalises `x` with the
    noisy training data's statistics and `y` with the ground truth's own, so the UNet predicts
    normalised ground truth, which `predict_step` returns in ground truth units.

    Parameters
    ----------
    denoiser : torch.nn.Module
        The UNet, whose `loss` is MSE.
    checkpointed : bool, optional
        Whether to use activation checkpointing in the forward pass.
    lr_warmup_steps : int, optional
        Optimiser steps over which the learning rate ramps linearly up to its full value,
        as in `Hub`. 0 disables the warm-up.
    lr : float, optional
        Learning rate of the Adamax optimiser, as for `Hub`'s networks.
    """

    def __init__(self, denoiser, checkpointed=True, lr_warmup_steps=0, lr=0.002):
        super().__init__()
        self.save_hyperparameters(ignore=["denoiser"])
        self.denoiser = denoiser
        if hasattr(denoiser, "checkpointed"):
            denoiser.checkpointed = checkpointed
        self.lr_warmup_steps = lr_warmup_steps
        self.lr = lr
        # Statistics the noisy inputs and ground truth are normalised with. Set from the
        # datamodule when training starts and saved with the checkpoint, so that held-out
        # data are normalised the same way and predictions are in ground truth units.
        for name in ("data_mean", "data_std", "gt_mean", "gt_std"):
            self.register_buffer(name, torch.tensor(float("nan")))

    def on_fit_start(self):
        datamodule = getattr(self.trainer, "datamodule", None)
        if getattr(datamodule, "data_mean", None) is not None:
            self.data_mean.fill_(float(datamodule.data_mean))
            self.data_std.fill_(float(datamodule.data_std))
            self.gt_mean.fill_(float(datamodule.gt_mean))
            self.gt_std.fill_(float(datamodule.gt_std))

    def on_after_batch_transfer(self, batch, dataloader_idx):
        # On the device and outside autocast, so in float32
        assert all(torch.isfinite(s) for s in (self.data_mean, self.data_std, self.gt_mean, self.gt_std)), (
            "The model has no normalisation statistics. They are set from the datamodule when "
            "training starts; a checkpoint from before they were stored needs retraining."
        )
        if isinstance(batch, dict):
            return dict(
                batch,
                x=(batch["x"] - self.data_mean) / self.data_std,
                y=(batch["y"] - self.gt_mean) / self.gt_std,
            )
        # Prediction batches are just noisy images
        return (batch - self.data_mean) / self.data_std

    def forward(self, x):
        return self.denoiser(x)

    def configure_optimizers(self):
        optimizer = optim.Adamax(self.denoiser.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=20)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "mse/val"}}

    def in_lr_warmup(self):
        """Whether the learning rate is still warming up. Early stopping waits until it ends."""
        return self.trainer.global_step < self.lr_warmup_steps

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        n_steps = self.trainer.global_step
        if n_steps <= self.lr_warmup_steps:
            factor = min(1.0, (n_steps + 1) / max(self.lr_warmup_steps, 1))
            for group in optimizer.param_groups:
                group["lr"] = self.lr * factor
        optimizer.step(closure=optimizer_closure)

    def lr_scheduler_step(self, scheduler, metric):
        if self.in_lr_warmup():
            # Validation losses during the warm-up would set the plateau scheduler's
            # best value and patience count before the learning rate is at its full value
            return
        scheduler.step(metric)

    def loss(self, batch):
        pred = self.denoiser(batch["x"])
        return self.denoiser.loss(pred, batch["y"]).mean(), pred

    def training_step(self, batch, batch_idx):
        loss, _ = self.loss(batch)
        self.log("mse/train", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, pred = self.loss(batch)
        self.log("mse/val", loss, on_step=False, on_epoch=True)
        if batch_idx == 0 and not self.trainer.sanity_checking:
            idx = random.randint(0, pred.shape[0] - 1)
            self.log_val_images(batch["x"][idx], pred[idx], batch["y"][idx])

    def predict_step(self, batch, _):
        # Into the ground truth's intensity units, in float32 as for `Hub.predict_step`
        return self.denoiser(batch).float() * self.gt_std + self.gt_mean

    def log_image(self, img, img_name):
        normalised_img = (img - np.percentile(img, 1)) / (np.percentile(img, 99) - np.percentile(img, 1))
        self.trainer.logger.experiment.add_image(img_name, np.clip(normalised_img, 0, 1), self.current_epoch)

    def log_val_images(self, x, pred, y):
        """Logs one validation crop's noisy input, prediction and ground truth, each [C, *spatial]."""
        experiment = getattr(self.trainer.logger, "experiment", None)
        if experiment is None or not hasattr(experiment, "add_image"):
            return
        images = {"inputs/noisy": x, "outputs/prediction": pred, "inputs/ground truth": y}
        images = {name: image.detach().cpu().float() for name, image in images.items()}
        if x.ndim == 2:
            # 1D: plot each channel
            for ch in range(x.shape[0]):
                figure = plt.figure()
                for (name, image), color in zip(images.items(), ("blue", "orange", "green")):
                    plt.plot(image[ch], label=name.split("/")[-1], color=color)
                plt.legend()
                self.log_image(plot_to_image(figure), f"channel_{ch}")
                plt.close(figure)
            return
        for name, image in images.items():
            if image.ndim == 4:
                image = image[:, 0]  # first slice of a z-stack
            self.log_image(image[:3].numpy(), name)  # first 3 channels
