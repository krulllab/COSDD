# Usage: sbatch experiments/soma/predict.sh <mode>   e.g. cg, cl, dg, dl, dqg, dql
mode=${1:?usage: sbatch experiments/soma/predict.sh <mode> (e.g. cg, cl, dg, dl, dqg, dql)}
config=experiments/dendrite/predict-${mode}.yaml
if [[ ! -f $config ]]; then
    echo "No config found at $config" >&2
    exit 1
fi

uv run cosdd-predict "$config"
