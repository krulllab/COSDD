# One array task per config; submit all with: sbatch experiments/mouse_nuclei/predict.sh
# Run a subset with e.g.: sbatch --array=0,3 experiments/mouse_nuclei/predict.sh
CONFIGS=(
    predict-f1-cg.yaml
    predict-f1-dl.yaml
    predict-f200-cg.yaml
    predict-f200-dl.yaml
    predict-f400-cg.yaml
    predict-f400-dl.yaml
    predict-f600-cg.yaml
    predict-f600-dl.yaml
    predict-f800-cg.yaml
    predict-f800-dl.yaml
    predict-f1000-cg.yaml
    predict-f1000-dl.yaml
    predict-f1200-cg.yaml
    predict-f1200-dl.yaml
    predict-f1400-cg.yaml
    predict-f1400-dl.yaml
    predict-f1600-cg.yaml
    predict-f1600-dl.yaml
    predict-f1800-cg.yaml
    predict-f1800-dl.yaml
    predict-f2000-cg.yaml
    predict-f2000-dl.yaml
)

CONFIG=experiments/mouse_nuclei/${CONFIGS[$SLURM_ARRAY_TASK_ID]}
echo "Task $SLURM_ARRAY_TASK_ID: $CONFIG"
uv run cosdd-predict "$CONFIG"
