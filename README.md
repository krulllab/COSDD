# COSDD: COrrelated and Signal-Dependent Denoising

Unsupervised deep learning for removing imaging noise that is correlated along rows or columns of images, as is common in scanning-based microscopy and in some sensors such as EMCCD and sCMOS.
The denoiser is trained using only noisy images, i.e. the data that is to be denoised.

<img src="./resources/matrix.png" alt="The same image with four kinds of noise: additive white Gaussian, Poisson, row-correlated, and signal-dependent row-correlated (common microscopy noise, the focus of this work), next to the clean signal.">

<!-- > [!IMPORTANT]
> **New: the discretised noise model, for dark images.**
> COSDD's default Gaussian noise model treats intensities as continuous, and gives distorted, blurred output on dark images, which have only a few distinct integer values and many pixels at zero.
> The discretised noise model gives every integer intensity its own probability instead, and makes a big difference for dark data.
> It is one line in your training config:
>
> ```yaml
> hyper-parameters:
>   discretised: true
> ```
>
> [When and how to use it](#the-discretised-noise-model-for-dark-images) · [Paper](#papers-and-citation) -->

## Quickstart

You need an NVIDIA GPU with CUDA and Python 3.12 or newer.

### Install

```bash
git clone https://github.com/krulllab/COSDD.git
cd COSDD
conda create --name cosdd python=3.12
conda activate cosdd
pip install .
```

For a specific CUDA build of PyTorch, install PyTorch and torchvision first ([instructions](https://pytorch.org/get-started/locally/)).

### Denoise your data

**1. Organise your tifs**, one directory per acquisition session (only `.tif` and `.tiff` files are loaded; images can be different sizes):

```
data/train/
├── session_a/
│   ├── image_01.tif
│   └── image_02.tif
└── session_b/
    └── image_01.tif
```

**2. Create configuration files, `train.yaml` and `predict.yaml`.** Below are minimal configs, or you can copy `examples/example-train-config.yaml` and `examples/example-predict-config.yaml`, which have every common option commented.

`train.yaml`:

```yaml
model-name: "my_denoiser"
data:
  train-dir: "data/train/*"   # one directory of tifs per acquisition session
  axes: "SYX"                 # axes of each file as stored: S(ample), C(hannel), T(ime), Z, Y, X
train-parameters:
  max-time: "00:24:00:00"     # DD:HH:MM:SS. The default stops after 6 hours, which can be too short
hyper-parameters:
  discretised: true           # for integer data, and essential for dark images. false for floating-point data
  noise-direction: "x"        # axis the noise is correlated along: "x" (rows), "y" (columns), "z", or "none"
```

`predict.yaml`:

```yaml
model-name: "my_denoiser"     # must match train.yaml
data:
  predict-dir: "data/test/*"  # directories of tifs to denoise
  axes: "SYX"                 # same as train.yaml
  save-path: "results"        # where the denoised images are saved
```

To find your `axes`, print `tifffile.imread("my_image.tif").shape`: each letter names one dimension, so a (100, 1024, 1024) stack of images is `"SYX"`.
To find your data's `noise-direction` or whether it requires `discretised: true`, see [the noise direction](#which-noise-direction) and [the discretised model](#the-discretised-noise-model-for-dark-images).

**3. Train and denoise.** From the directory containing `train.yaml` and `predict.yaml`, run:

```bash
cosdd-train train.yaml
cosdd-predict predict.yaml
```

Watch training progress with `tensorboard --logdir checkpoints` (see [Output files and monitoring](#output-files-and-monitoring)).
Training ends at `max-epochs`, at `max-time`, or when the validation loss has not improved for `patience` epochs, and a Ctrl-C still saves the model trained so far.
Denoised images are saved as `results/denoised-<YY-MM-DD_HH-MM-SS>/`, one 32-bit float tif per input file under the same name.

### Try it on example data first

The example is the Actin-Confocal dataset from [Hagen et al. 2021](https://doi.org/10.1093/gigascience/giab032) (about 165 MB, 16-bit integer images).
From the root of the repository:

```bash
curl -L --create-dirs -o data/actin/actin-confocal-lowsnr.tif \
  https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100888/03-actin-confocal/actin-confocal-lowsnr.tif
cd examples
cosdd-train example-train-config.yaml
cosdd-predict example-predict-config.yaml
```

The example configs use paths relative to `examples`, so run the commands from there.

## The discretised noise model for dark images

COSDD learns a model of the noise alongside the denoiser.
By default this is a mixture of Gaussians, which treats pixel intensities as continuous and unbounded, and gives distorted, blurred output on dark data.
With `discretised: true` it is a mixture of discretised logistic distributions: each integer between the data's minimum and maximum gets its own probability, and those two end values also take the probability beyond them, which models clipped pixels.
This is the contribution of [Unsupervised Denoising for Low-Intensity Microscopy](#papers-and-citation), and it makes a big difference for dark data.

| Your data | `discretised` |
|---|---|
| Dark, low-light integer images: few distinct pixel values, many pixels at or near the minimum (e.g. in-vivo microscopy) | **`true`**. This is what it is for. |
| Integer images clipped at a floor or ceiling, e.g. at zero by the detector | **`true`** |
| Other raw integer images, e.g. the tutorial dataset | Either model can be used. The tutorial dataset is trained both ways: the notebooks use the Gaussian default and the example config uses `true`. |
| Floating-point images, e.g. after normalisation, flat-field correction or frame averaging | `false` (the default). Training stops with an error if the files are not integers. |

<details>
<summary><b>Not sure whether your data are dark?</b></summary>

Look at their values:

```python
import numpy as np, tifffile

x = tifffile.imread("my_image.tif")
print(x.dtype, x.min(), x.max(), "distinct values:", np.unique(x).size)
print(f"{(x == x.min()).mean():.1%} of pixels are at the minimum")
```

An integer dtype, with few distinct values or a sizeable share of pixels at the minimum, means the discretised model is the right one.

</details>

## Which noise direction?

Look at the autocorrelation of a patch of your image that contains no signal (a dark background region):

```python
import tifffile, torch
import matplotlib.pyplot as plt
from cosdd import utils

image = torch.from_numpy(tifffile.imread("my_image.tif")[0].astype("float32"))  # first image of an "SYX" file
patch = image[300:500, 0:200]                      # a signal-free region: rows 300-500, columns 0-200
autocorrelation = utils.autocorrelation(patch, max_lag=25)
plt.imshow(autocorrelation, cmap="seismic", vmin=-1, vmax=1)
plt.xlabel("Horizontal lag"); plt.ylabel("Vertical lag"); plt.colorbar(); plt.show()
```

If only the top row is coloured, the noise is correlated along x (`"x"`). If only the left column is, it is correlated along y (`"y"`). If only the top-left pixel is, the noise is uncorrelated (`"none"`).
A wrong choice leaves structured noise in the output.
Section 1.2 of `examples/1-training.ipynb` walks through this in more detail.

## Troubleshooting

| Problem | Try |
|---|---|
| Output is distorted and blurred, especially on dark or clipped data | If the files are integers, set `discretised: true` (see [above](#the-discretised-noise-model-for-dark-images)). |
| Noise is still visible in the output | Check `noise-direction`, then increase `number-components` (e.g. 8). |
| Training fails with NaNs | Set `lr-warmup-steps` (e.g. 100), reduce `number-components`, set `precision: "32"`, or set `scale-initialisation: true`. If there are hot or dead pixels, set `clip-outliers: true`. |
| Output is blank and the KL divergence is near zero | Set `free-bits` (e.g. 0.01). |
| Out of GPU memory during training | Keep `checkpointed: true`, then reduce `batch-size` or `crop-size`. |
| Out of GPU memory during prediction | Set `data: patch-size` in the prediction config, e.g. `[256, 256]`, to denoise in tiles. |
| Training is slow | If you have memory to spare, `checkpointed: false` trains faster, as does `in-memory: true` if the data fit in RAM. Older GPUs are slow with the default `precision: "bf16-mixed"`: use `"32"`. |
| Prediction is slow | Use the [direct denoiser](#the-direct-denoiser), which is on by default. |

<details>
<summary><b>Error messages</b></summary>

| Message | Cause and fix |
|---|---|
| `COSDD requires a CUDA-capable GPU, but none was found.` | Training and prediction need an NVIDIA GPU with a working CUDA driver. |
| `Data must have an integer dtype for a discretised noise model, not float32` | `discretised: true` needs integer files. If your data are floating-point, set it to `false`. |
| `No directories match ...` or `... is not a directory` | A path in `train-dir`, `val-dir` or `predict-dir` is wrong. Paths are relative to the directory you run the command from. |
| `No tif files found in ...` | Only `.tif` and `.tiff` files are loaded. |
| `` `...` is not a valid configuration option `` | A misspelt option name. The message says which one. |
| `Axes SYX do not match shape (...)` | `axes` needs one letter for each dimension of the file, as stored. |
| `FileNotFoundError` for `checkpoints/<name>/training-config.yaml`, when predicting | Run `cosdd-predict` from the directory you trained in, and check that `model-name` is the same as in training. |
| `Direct denoiser not trained. Set use-direct-denoiser: False.` | The model was trained without the direct denoiser. Set `use-direct-denoiser: false` in the prediction config. |

</details>

## The direct denoiser

COSDD denoises by sampling: each pass through the network gives a different plausible clean image, and averaging many of them (`n-samples`, default 100) gives the final estimate.
The direct denoiser is an extra network, trained alongside the main model, that predicts that average in a single pass.
This reduces inference time over 100x but less than doubles training time. It is on by default.
To turn it off, set `use-direct-denoiser: false` in the training config's `train-parameters`, and in the prediction config.

## Output files and monitoring

<details>
<summary><b>Files and folders</b></summary>

```
checkpoints/
└── my_denoiser/                   # <model-name>
    ├── final_model.ckpt           # the trained model, loaded by cosdd-predict
    ├── training-config.yaml       # every option as it was run, defaults included
    └── lightning_logs/            # TensorBoard logs and periodic checkpoints
results/
└── denoised-26-12-16_14-05-33/    # <save-path>/denoised-<YY-MM-DD_HH-MM-SS>, one per cosdd-predict run
    └── image_01.tif
```

- Re-using a `model-name` overwrites that model's `final_model.ckpt`.
- Each denoised image is saved under its input's file name, in its directory's path relative to the common parent of the `predict-dir` directories. For example, `data/test/session_a/image_01.tif` and `data/test/session_b/image_01.tif` are saved in `session_a` and `session_b` inside the results directory. Files are denoised one at a time.
- Outputs are 32-bit floats, not rounded back to integers.
- To resume training, set `continue-checkpoint` to a checkpoint in `lightning_logs/version_N/checkpoints/`.

</details>

<details>
<summary><b>Monitoring training with TensorBoard</b></summary>

Run `tensorboard --logdir checkpoints` and open http://localhost:6006.
The Scalars tab shows these metrics, each for training (`/train`) and validation (`/val`) data:

- `elbo`: the loss of the main model, the sum of `kl_div` and `nll`. It should decrease, then plateau. Early stopping watches `elbo/val`.
- `kl_div`: how much information about the image goes into the VAE's latent code. It can rise or fall before plateauing, but should not fall to zero. If it does and the output is blank, set `free-bits`.
- `nll`: the negative log-likelihood of the noisy image under the noise model. It should decrease, then plateau. (With the Gaussian model it can go below zero.)
- `sd_loss`, and `dd_loss` with the direct denoiser: mean squared errors of the signal decoder's and direct denoiser's outputs. They decrease towards zero without reaching it, and may be flat or unstable at the start.

The Images tab shows noisy validation images with two random denoised samples, their average, and the direct denoiser's output.
Row- or column-shaped streaks left in the outputs mean the noise has not been fully removed: see [Troubleshooting](#troubleshooting).

</details>

## Configuration reference

Every option, with its default. Options you leave out take the defaults, and the full set used by a run is saved in `checkpoints/<model-name>/training-config.yaml`.
Unknown option names are rejected with an error before anything runs.
"Required" means that there is no default.

<details>
<summary><b>Training config options</b></summary>

**Top level**

| Option | Type | Default | Description |
|---|---|---|---|
| `model-name` | str | required | Name the trained model is saved as, in `checkpoints/<model-name>/`. |
| `continue-checkpoint` | str or null | `null` | A `.ckpt` file to resume training from, e.g. a periodic checkpoint in `checkpoints/<model-name>/lightning_logs/version_N/checkpoints/`. |

**`hyper-parameters`**

| Option | Type | Default | Description |
|---|---|---|---|
| `discretised` | bool | `false` | **Use a mixture of discretised logistic distributions as the noise model, instead of a mixture of Gaussians.** For integer data, and essential for dark or clipped images. See [The discretised noise model](#the-discretised-noise-model-for-dark-images). |
| `noise-direction` | str | `"x"` | Axis along which noise is correlated: `"x"`, `"y"`, `"z"` or `"none"`. |
| `number-components` | int | `3` | Number of components in the mixture model of the noise. If noise is reproduced in the output, increase this. If training fails, reduce it. |
| `s-code-channels` | int | `64` | Number of feature channels in the latent code describing the clean signal. Half of these are used as feature channels in the VAE. |
| `number-layers` | int | `8` | Number of levels in the Ladder VAE. |
| `scale-initialisation` | bool | `false` | Divide initial conv weights by depth**0.5. Can stabilise training of a larger network. See VDVAE (Child 2020). |

**`data`**

| Option | Type | Default | Description |
|---|---|---|---|
| `train-dir` | str or list | required | Training data directories, one per acquisition session. Only tif files are loaded. See the notes below. |
| `val-dir` | str, list or null | `null` | Held-out validation directories, given as for `train-dir`. If null, the images in each training directory are split by `training-split`, so each directory needs at least two images. |
| `axes` | str | required | Axes of each file as stored: S(ample), C(hannel), T(ime), Z, Y, X. I.e. when we call `tifffile.imread("your-data.tiff")`, what is the shape of the returned numpy array? The sample axis can be repeated, e.g. `SCSZYX`, if there are extra axes that should be treated as separate images. |
| `number-dimensions` | int | `2` | Number of spatial dimensions of your images (1 to 3). If your data has shape [T, Y, X], set 3 to include the time dimension in convolutions. If your data has shape [Z, Y, X], set 2 to treat Z as a sample dimension and exclude it from convolutions. `crop-size` needs this many values. |
| `clip-outliers` | bool | `false` | Hot or dead outlier pixels can disrupt training. Set to true to clip extreme pixel values between the 1st and 99th percentiles, estimated from a random sample of each file's pixels and rounded out to integers. With a discretised noise model, the clip values become the data's min and max. |

`train-dir` is a path or a list of paths. Each entry is either a directory of tifs, or a glob pattern expanded to the directories it matches, e.g. `"data/train/*"` for every subdirectory of `data/train`. `~` and environment variables are expanded.
E.g. `train-dir: ["data/session_a", "data/session_b", "more_data/*"]`.
Each directory holds tifs acquired in the same session, each file being one image (or several, along its S axis). Images can be different sizes.
Each directory's mean and std (and min and max, for a discretised noise model) are cached in it, in `mean_std.pt` and `raw_min_max.pt`. Delete these if the directory's images change.

**`train-parameters`**

| Option | Type | Default | Description |
|---|---|---|---|
| `max-epochs` | int | `1000` | Maximum number of epochs to train. |
| `max-time` | str or null | `"00:06:00:00"` | Maximum time to train for, as `"DD:HH:MM:SS"`, or `null` for no limit. COSDD can take a long time to converge, so use this to stop training in a reasonable time. |
| `patience` | int or null | `50` | Stop training when the validation loss plateaus for this number of epochs. `null` turns early stopping off. |
| `batch-size` | int | `4` | Number of images passed through the network at a time. |
| `number-grad-batches` | int | `4` | Gradient accumulation: number of batches to pass through the network before updating the model's parameters. The effective batch size is `batch-size` × `number-grad-batches`. |
| `crop-size` | list(int) | `[256, 256]` | [(Depth), Height, Width]. As a form of data augmentation, at each training step a patch is randomly cropped from each training image. Set the size of that patch here. Images smaller than the crop are padded. Needs `number-dimensions` values. |
| `training-split` | float | `0.9` | Fraction of each training directory's images used as the training set, if `val-dir` is not set. The rest are the validation set. The split is the same every run. |
| `rounds-per-epoch` | int or null | `null` | Number of random crops taken from each image per epoch. If null, the average number of pixels in an image divided by the number in a crop. |
| `use-direct-denoiser` | bool | `true` | Train the [direct denoiser](#the-direct-denoiser) to predict the average of samples. Increases training time but reduces inference time. Worthwhile if inference is on a large dataset (GBs). |
| `direct-denoiser-loss` | str | `"MSE"` | `"L1"` or `"MSE"`. Trains the direct denoiser to calculate the coordinate-median or the mean, respectively. |
| `free-bits` | float | `0.0` (off) | Minimum KL divergence per pixel for the first 1000 optimiser steps. If the KL divergence falls to zero early in training (posterior collapse) and the denoised images are blank, try a small value, e.g. `0.01`. |
| `lr-warmup-steps` | int | `0` (off) | Number of optimiser steps over which learning rates ramp linearly up to their full value. Can stabilise the start of training if it fails with NaNs. Early stopping and learning rate reduction wait until the warm-up has finished. |
| `learning-rate` | float | `0.002` | Learning rate of the Adamax optimisers. The learning rates of the VAE and signal decoder are reduced by a factor of 10 when their validation losses plateau. |

**`memory`**

| Option | Type | Default | Description |
|---|---|---|---|
| `precision` | str | `"bf16-mixed"` | Floating point precision for training: `"32-true"`, `"32"`, `"16-mixed"`, `"bf16-mixed"`, `"16-true"`, `"bf16-true"` or `"64-true"`. See the [Lightning docs](https://lightning.ai/docs/pytorch/stable/common/precision.html). Older GPUs are slow when using bf16 so should use `"32"` instead. |
| `checkpointed` | bool | `true` | Use activation checkpointing. `true` saves GPU memory, `false` increases training speed. |
| `gpu` | list(int) | `[0]` | Index of which available GPU to use. |
| `in-memory` | bool | `false` | Load all training data into memory at the start of training. If false, each random crop is read from disk when needed, so the data needn't fit in memory. If the data fit in memory, setting this to true makes loading faster. |
| `num-workers` | int or null | `null` | Number of processes loading data. Null means one fewer than the available CPUs, up to 8. |

</details>

<details>
<summary><b>Prediction config options</b></summary>

**Top level**

| Option | Type | Default | Description |
|---|---|---|---|
| `model-name` | str | required | Name of the trained model, as in training. |
| `use-direct-denoiser` | bool | `true` | Denoise with the [direct denoiser](#the-direct-denoiser), instead of averaging random samples. Must be `false` if the model was trained without it. |
| `n-samples` | int | `100` | When randomly sampling denoised images (i.e. not using the direct denoiser), the number of images to sample for averaging. |

**`data`**

| Option | Type | Default | Description |
|---|---|---|---|
| `predict-dir` | str or list | required | Directory of tif files to denoise, or a glob pattern of directories, e.g. `"data/test/*"`, or a list of either. As for `train-dir`, `~` and environment variables are expanded. |
| `save-path` | str | required | Directory in which the `denoised-<YY-MM-DD_HH-MM-SS>` results directory is created. |
| `axes` | str | required | Axes of the data as stored, as for training. The sample axis can be repeated, e.g. `SCSZYX`, if there are extra axes that should be concatenated as samples. |
| `number-dimensions` | int | `2` | Number of spatial dimensions of your images. Use the same value as in training. |
| `patch-size` | list(int) or null | `null` | [(Depth), Height, Width]. Set to denoise images in overlapping tiles of this size, to save GPU memory on large images. Must be even in every dimension. Tiles overlap by half a tile and are blended together with weights that fall towards their edges, so there are no seams. Tiles never extend past an image's edge, so an image no larger than the tile is denoised in a single pass. Runs on a single GPU. |
| `clip-outliers` | bool | `false` | Hot or dead outlier pixels can disrupt prediction. Set to true to clip extreme pixel values between each file's 1st and 99th percentiles, rounded out to integers. Use the same value as in training. |

**`predict-parameters`**

| Option | Type | Default | Description |
|---|---|---|---|
| `batch-size` | int | `1` | Number of images (or tiles) passed through the network at a time. |

**`memory`**

| Option | Type | Default | Description |
|---|---|---|---|
| `precision` | str | `"bf16-mixed"` | Floating point precision for prediction: `"16-true"`, `"16-mixed"`, `"bf16-true"`, `"bf16-mixed"`, `"32-true"` or `"64-true"`. With `data: patch-size` set, only `"32"`, `"32-true"`, `"16-mixed"` and `"bf16-mixed"` are supported. |
| `gpu` | list(int) | `[0]` | Index of which available GPU to use. With `data: patch-size` set, exactly one. |

</details>

## Tutorial notebooks

`examples/` has three notebooks that walk through the method on the example dataset: `1-training.ipynb` (examine the noise, train a model, monitor it), `2-prediction.ipynb` (denoise with random samples, their average and the direct denoiser) and `3-generation.ipynb` (generate new images from the trained model).
Notebook 1 downloads the example dataset and saves its model as `actin-confocal`, which notebooks 2 and 3 load.

## Papers and citation

This repo merges code from three papers:

| Paper | Adds | Config |
|---|---|---|
| [**Unsupervised Denoising for Signal-Dependent and Row-Correlated Imaging Noise**, 2025](https://arxiv.org/abs/2310.07887) | COSDD: training a denoiser for row-correlated noise with only noisy images. | `hyper-parameters: noise-direction` |
| [**Direct Unsupervised Denoising**, 2023](https://arxiv.org/abs/2310.18116) | The direct denoiser, which predicts MMSE estimates of the signal in one pass with a deterministic UNet. | `train-parameters: use-direct-denoiser` |
| **Unsupervised Denoising for Low-Intensity Microscopy**, 2026, arXiv TBA | The discretised noise model for dark, bounded, coarsely-quantised data. | `hyper-parameters: discretised` |

If you use COSDD, please cite the WACV paper. If you also use the direct denoiser or the discretised noise model, please cite the paper that introduced it.

<details>
<summary><b>Authors, reproducing results, and BibTeX</b></summary>

**Unsupervised Denoising for Signal-Dependent and Row-Correlated Imaging Noise**, 2025<br>
Benjamin Salmon<sup>1</sup> and Alexander Krull<sup>2</sup><br>
<sup>1, 2</sup>University of Birmingham<br>
<sup>1</sup>benjamin.salmon@fht.org, <sup>2</sup>a.f.f.krull@bham.ac.uk<br>
To reproduce results from this paper, check out the WACV_reproducibility branch.

**Direct Unsupervised Denoising**, 2023<br>
Benjamin Salmon<sup>1</sup> and Alexander Krull<sup>2</sup><br>
<sup>1, 2</sup>University of Birmingham<br>
<sup>1</sup>benjamin.salmon@fht.org, <sup>2</sup>a.f.f.krull@bham.ac.uk<br>
To reproduce results from this paper, check out https://github.com/krulllab/DirectDenoiser.

**Unsupervised Denoising for Low-Intensity Microscopy**, 2026, arXiv TBA<br>
Benjamin Salmon<sup>1,2,†</sup> Claire Gizowski<sup>3</sup>, Oliver Hahn<sup>3</sup> and Jan Funke<sup>1,‡</sup><br>
<sup>1</sup>Fondazione Human Technopole, <sup>2</sup>The University of Manchester, <sup>3</sup>Calico Life Sciences<br>
<sup>†</sup>benjamin.salmon@fht.org, <sup>‡</sup>jan.funke@fht.org<br>
To reproduce results from this paper, check out the LowCOSDD_reproducibility branch.


```bibtex
@InProceedings{Salmon_2025_WACV,
    author    = {Salmon, Benjamin and Krull, Alexander},
    title     = {Unsupervised Denoising for Signal-Dependent and Row-Correlated Imaging Noise},
    booktitle = {Proceedings of the Winter Conference on Applications of Computer Vision (WACV)},
    month     = {February},
    year      = {2025},
    pages     = {2379-2389}
}

@misc{Salmon_2023_Direct,
    author        = {Salmon, Benjamin and Krull, Alexander},
    title         = {Direct Unsupervised Denoising},
    year          = {2023},
    eprint        = {2310.18116},
    archivePrefix = {arXiv}
}
```

The BibTeX entry for the low-intensity microscopy paper will be added once it is on arXiv.

</details>

## License

COSDD is released under the [MIT License](LICENSE).
