"""Train a COSDD model from a YAML config file."""

import yaml
import os
import argparse
import warnings

warnings.filterwarnings("ignore", ".*does not have many workers.*")

import torch
import pytorch_lightning as pl
from pytorch_lightning.plugins.environments import LightningEnvironment
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from cosdd import utils
from cosdd.data import DataModule, resolve_data_directories
from cosdd.models.get_models import get_models
from cosdd.models.hub import Hub


class WarmupAwareEarlyStopping(EarlyStopping):
    """Early stopping that ignores epochs before the learning-rate warm-up finishes.

    While the model's `in_lr_warmup()` is true, no checks are run, so neither
    the patience count nor the best score starts until the learning rate is at
    its full value.
    """

    def _run_early_stopping_check(self, trainer):
        if trainer.lightning_module.in_lr_warmup():
            return
        super()._run_early_stopping_check(trainer)


def main():
    # Load configuration options
    parser = argparse.ArgumentParser(description="Train a COSDD model from a YAML config file.")
    parser.add_argument("config_file")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("COSDD requires a CUDA-capable GPU, but none was found.")

    with open(args.config_file) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    # Sets configuration options not given to defaults and checks given arguments
    cfg = utils.get_defaults(cfg)

    if cfg["data"]["train-dir"] is None:
        parser.error('Set `data: train-dir` to the training data directories, e.g. "data/train/*"')
    train_data_directories = resolve_data_directories(cfg["data"]["train-dir"])
    if cfg["data"]["val-dir"] is not None:
        val_data_directories = resolve_data_directories(cfg["data"]["val-dir"])
    else:
        val_data_directories = None

    print("Preparing data...")
    datamodule = DataModule(
        train_data_directories=train_data_directories,
        val_data_directories=val_data_directories,
        n_dimensions=cfg["data"]["number-dimensions"],
        axes=cfg["data"]["axes"],
        crop_size=cfg["train-parameters"]["crop-size"],
        train_split=cfg["train-parameters"]["training-split"],
        batch_size=cfg["train-parameters"]["batch-size"],
        discrete=cfg["hyper-parameters"]["discretised"],
        clip=cfg["data"]["clip-outliers"],
        num_workers=cfg["memory"]["num-workers"],
        rounds_per_epoch=cfg["train-parameters"]["rounds-per-epoch"],
        in_memory=cfg["memory"]["in-memory"],
    )
    # Set up now to find the number of channels and the data's statistics
    datamodule.setup("fit")

    # Load models
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, datamodule.n_channels)

    hub = Hub(
        vae=lvae,
        ar_decoder=ar_decoder,
        s_decoder=s_decoder,
        direct_denoiser=direct_denoiser,
        data_mean=datamodule.data_mean,
        data_std=datamodule.data_std,
        data_min=datamodule.data_min,
        data_max=datamodule.data_max,
        n_grad_batches=cfg["train-parameters"]["number-grad-batches"],
        checkpointed=cfg["memory"]["checkpointed"],
        free_bits=cfg["train-parameters"]["free-bits"],
        lr_warmup_steps=cfg["train-parameters"]["lr-warmup-steps"],
        lr=cfg["train-parameters"]["learning-rate"],
    )

    checkpoint_path = os.path.join("checkpoints", cfg["model-name"])
    logger = TensorBoardLogger(checkpoint_path)

    if isinstance(cfg["memory"]["gpu"], int):
        cfg["memory"]["gpu"] = [cfg["memory"]["gpu"]]
    if cfg["train-parameters"]["patience"] is not None:
        callbacks = [
            WarmupAwareEarlyStopping(patience=cfg["train-parameters"]["patience"], monitor="elbo/val")
        ]
    else:
        callbacks = []
    trainer = pl.Trainer(
        logger=logger,
        accelerator="gpu",
        devices=cfg["memory"]["gpu"],
        max_epochs=cfg["train-parameters"]["max-epochs"],
        max_time=cfg["train-parameters"]["max-time"],
        callbacks=callbacks,
        plugins=[LightningEnvironment()],
        precision=cfg["memory"]["precision"],
    )
    # Train model
    try:
        trainer.fit(hub, datamodule=datamodule, ckpt_path=cfg["continue-checkpoint"])
    except KeyboardInterrupt:
        print("KeyboardInterupt")
    finally:
        # Save trained model
        trainer.save_checkpoint(os.path.join(checkpoint_path, f"final_model.ckpt"), weights_only=True)
        with open(os.path.join(checkpoint_path, "training-config.yaml"), "w") as f:
        # Save hyperparameters to load models again later
            yaml.dump(cfg, f, default_flow_style=False)


if __name__ == "__main__":
    main()
