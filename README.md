## LOW-COSDD: Unsuperivsed Denosing For Low-Intensity Microscopy - reproducibility

Code for the experiments in (full citation).
To apply Low-COSDD to new datasets, use the implementation at (commit or url).

### Running experiments
#### 1. Prepare environment
Install [uv](https://docs.astral.sh/uv/). Run\
`uv sync`

#### 2. Download data
Run \
`bash experiments/download_deepcad_data.sh` \
`bash experiments/download_mouse_nuclei.sh`

#### 3. Prepare data
Run \
`uv run experiments/prepare_deepcad_data.py`\
`uv run experiments/prepare_mouse_nuclei.py`

#### 4. Train
For `dendrite` or `soma`, run \
`bash experiments/<dataset>/train.sh <mode>`\
e.g., `bash experiments/dendrite/train.sh dl`

Modes are:
| |Continuous | Dequantised | Discretised |
|-|:-----------:|:-------------:|:-------------:|
|**Gaussian**| `cg` | `dqg` | `dg` |
|**Logistic**| `cl` | `dql` | `dl` |

For `mouse_nuclei`, the bash script assumes a slurm array will be used.
To train all modes, run \
`bash experiments/mouse_nuclei/train.sh` 

#### 5. Predict
For `dendrite` and `soma`, run \
`bash experiments/<dataset>/predict.sh <mode>` \
e.g., `bash experiments/dendrite/predict.sh dl`

For `mouse_nuclei`, run a slurm array with all modes with \
`bash experiments/mouse_nuclei/predict.sh`

#### 6. Evaluate
To calculate PSNR of denoised `dendrite` and `soma`, run \
`uv run cosdd-evaluate ./data/<dataset>/<strategy>/<family>/denoised-<date-time> ./data/<dataset>/highSNR/` \
e.g., `uv run cosdd-evaluate ./data/dendrite/discretised/logistic/denoised-01-01-26_01-01-01`

Scale-invariant Peak Signal-to-Noise ratios (SI-PSNR) are saved as `si-psnr.csv` in the directory of the denoised images.

For `mouse_nuclei`, evaluate all modes with \
`bash experiments/mouse_nuclei/evaluate.sh`

### Citation
...
