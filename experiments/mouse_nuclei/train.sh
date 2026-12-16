# One array task per config; submit all with: sbatch experiments/mouse_nuclei/train.sh
# Run a subset with e.g.: sbatch --array=0,3 experiments/mouse_nuclei/train.sh
CONFIGS=(
    train-f1-cg.yaml
    train-f1-dl.yaml
    train-f200-cg.yaml
    train-f200-dl.yaml
    train-f400-cg.yaml
    train-f400-dl.yaml
    train-f600-cg.yaml
    train-f600-dl.yaml
    train-f800-cg.yaml
    train-f800-dl.yaml
    train-f1000-cg.yaml
    train-f1000-dl.yaml
    train-f1200-cg.yaml
    train-f1200-dl.yaml
    train-f1400-cg.yaml
    train-f1400-dl.yaml
    train-f1600-cg.yaml
    train-f1600-dl.yaml
    train-f1800-cg.yaml
    train-f1800-dl.yaml
    train-f2000-cg.yaml
    train-f2000-dl.yaml
)

CONFIG=experiments/mouse_nuclei/${CONFIGS[$SLURM_ARRAY_TASK_ID]}
echo "Task $SLURM_ARRAY_TASK_ID: $CONFIG"
uv run cosdd-train "$CONFIG"
