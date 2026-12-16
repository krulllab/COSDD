import yaml
import os
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", ".*does not have many workers.*")
# The model normalises batches in its `on_after_batch_transfer`, which Lightning warns it uses
warnings.filterwarnings("ignore", ".*overridden `on_after_batch_transfer` in `LightningModule`.*")

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from cosdd import utils
from cosdd.data import DataModule, resolve_data_directories
from cosdd.networks.get_models import get_models, noise_distribution
from cosdd.networks.hub import Hub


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


# Options the VAE and AR decoder are built from, which a fixed VAE's config must share
FIXED_VAE_OPTIONS = [
    ("data", "number-dimensions"),
    # Sets where the VAE downsamples
    ("train-parameters", "crop-size"),
    ("hyper-parameters", "s-code-channels"),
    ("hyper-parameters", "number-layers"),
    ("hyper-parameters", "scale-initialisation"),
    ("hyper-parameters", "number-components"),
    ("hyper-parameters", "discretised"),
    ("hyper-parameters", "noise-direction"),
    ("hyper-parameters", "movie-embedding-dim"),
]


def fixed_vae_checkpoint(cfg):
    """The checkpoint of `fixed-vae-model`, after checking that its training config builds
    the same VAE and AR decoder as `cfg`."""
    checkpoint_dir = Path("checkpoints") / cfg["fixed-vae-model"]
    checkpoint_file = checkpoint_dir / "final_model.ckpt"
    with open(checkpoint_dir / "training-config.yaml") as f:
        fixed_cfg = yaml.safe_load(f)
    get = lambda c, section, option: c.get(section, {}).get(option)
    mismatched = [
        f"`{section}: {option}` is {get(cfg, section, option)!r} but {get(fixed_cfg, section, option)!r} in {checkpoint_dir}"
        for section, option in FIXED_VAE_OPTIONS
        if get(cfg, section, option) != get(fixed_cfg, section, option)
    ]
    if noise_distribution(cfg) != noise_distribution(fixed_cfg):
        mismatched.append(f"`noise-distribution` and `dequantise` differ from {checkpoint_dir}")
    if mismatched:
        raise ValueError("The fixed VAE was trained with different options:\n" + "\n".join(mismatched))
    return checkpoint_file


def main():
    # Load configuration options
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file")
    args = parser.parse_args()

    with open(args.config_file) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    # Sets configuration options not given to defaults and checks given arguments
    cfg = utils.get_defaults(cfg)

    assert cfg["data"]["train-dir"] is not None, "Set `data: train-dir` to data directories, e.g. parent/*"
    train_data_directories = resolve_data_directories(cfg["data"]["train-dir"])
    val_data_directories = resolve_data_directories(cfg["data"]["val-dir"]) if cfg["data"]["val-dir"] is not None else None
    train(cfg, train_data_directories, val_data_directories)


def train(cfg, train_data_directories: list[Path], val_data_directories: list[Path] | None, extra_callbacks=()):
    """Trains on the data directories given and saves the model under checkpoints/<model-name>.

    Without validation directories, images in each training directory are split into
    training and validation images (1-3D only).
    `extra_callbacks` are Lightning callbacks added to the trainer, e.g. for debugging."""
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
        # Dequantisation adds noise one intensity level wide, so needs integer data
        integer=noise_distribution(cfg)[1],
        num_workers=cfg["memory"]["num-workers"],
        in_memory=cfg["memory"]["in-memory"],
        rounds_per_epoch=cfg["train-parameters"]["rounds-per-epoch"],
        n_grad_batches=cfg["train-parameters"]["number-grad-batches"],
    )
    # Set up now to find the number of channels the models need
    datamodule.setup("fit")
    print("Prepared data.")
    print("Building models...")
    fixed_vae = cfg["fixed-vae-model"] is not None
    if fixed_vae:
        # Checked before building, to fail before anything slow
        fixed_checkpoint = fixed_vae_checkpoint(cfg)
    lvae, ar_decoder, s_decoder, direct_denoiser = get_models(cfg, n_channels=datamodule.n_channels)

    hub = Hub(
        vae=lvae,
        ar_decoder=ar_decoder,
        s_decoder=s_decoder,
        direct_denoiser=direct_denoiser,
        n_grad_batches=cfg["train-parameters"]["number-grad-batches"],
        free_bits=cfg["train-parameters"]["free-bits"],
        checkpointed=cfg["memory"]["checkpointed"],
        n_train_movies=datamodule.train_set.n_movies,
        n_val_movies=datamodule.val_set.n_movies,
        fit_val_noise_params=not datamodule.val_shares_train_noise_params,
        noise_fit_steps=cfg["train-parameters"]["noise-fit-steps"],
        noise_params_lr=cfg["train-parameters"]["noise-params-lr"],
        embedding_l2=cfg["train-parameters"]["movie-embedding-l2"],
        lr_warmup_steps=cfg["train-parameters"]["lr-warmup-steps"],
        lr=cfg["train-parameters"]["learning-rate"],
        freeze_vae=fixed_vae,
    )
    if fixed_vae:
        print(f"Loading the fixed VAE from {fixed_checkpoint}")
        hub.load_fixed_vae(fixed_checkpoint)
    print("Models built.")

    checkpoint_path = os.path.join("checkpoints", cfg["model-name"])
    logger = TensorBoardLogger(checkpoint_path)

    if isinstance(cfg["memory"]["gpu"], int):
        cfg["memory"]["gpu"] = [cfg["memory"]["gpu"]]
    if cfg["train-parameters"]["patience"] is not None:
        callbacks = [
            # A fixed VAE's ELBO doesn't change
            WarmupAwareEarlyStopping(
                patience=cfg["train-parameters"]["patience"], monitor="sd_loss/val" if fixed_vae else "elbo/val"
            )
        ]
    else:
        callbacks = []
    trainer = pl.Trainer(
        logger=logger,
        # accelerator="gpu",
        # devices=cfg["memory"]["gpu"],
        max_epochs=cfg["train-parameters"]["max-epochs"],
        max_time=cfg["train-parameters"]["max-time"],
        callbacks=callbacks + list(extra_callbacks),
        precision=cfg["memory"]["precision"],
    )
    # Train model
    try:
        print(f"Training. To monitor losses, run: tensorboard --logdir {checkpoint_path}")
        trainer.fit(hub, datamodule=datamodule, ckpt_path=cfg["continue-checkpoint"])
    except KeyboardInterrupt:
        print("KeyboardInterupt")
    finally:
        # Save trained model
        print(f"Saving model to {checkpoint_path}")
        trainer.save_checkpoint(os.path.join(checkpoint_path, f"final_model.ckpt"), weights_only=True)
        with open(os.path.join(checkpoint_path, "training-config.yaml"), "w") as f:
        # Save hyperparameters to load models again later
            yaml.dump(cfg, f, default_flow_style=False)


if __name__ == "__main__":
    # Required: DataLoader workers start with forkserver on Python 3.14 and re-import this file
    main()
