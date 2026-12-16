# For each model, denoises lowSNR with the direct denoiser (predict-<model>.yaml) and measures
# SI-PSNR against highSNR. The denoised images are kept in the config's save-path, with the
# results in <save-path>/si-psnr.csv. Models with results already are skipped.
#
# Submit from the repo root, naming the models to run (default: the pretrained VAE's model and
# the three fixed-VAE signal decoders):
#   sbatch experiments/dendrite/predict-evaluate.sh
#   sbatch experiments/dendrite/predict-evaluate.sh fixed-mse fixed-predicted
set -euo pipefail

data=./data/dendrite_11
models=("$@")
[[ ${#models[@]} -eq 0 ]] && models=(dl fixed-mse fixed-table fixed-predicted)

for model in "${models[@]}"; do
    config=experiments/dendrite/predict-$model.yaml
    checkpoint=checkpoints/$(sed -n 's/^model-name: *"\(.*\)"/\1/p' "$config")
    save=$(sed -n 's/^  save-path: *"\(.*\)"/\1/p' "$config")
    if [[ ! -f $checkpoint/final_model.ckpt || ! -f $checkpoint/training-config.yaml ]]; then
        echo "Skipping $model: no final_model.ckpt and training-config.yaml in $checkpoint"
        continue
    fi
    if [[ -n $(find "$save" -name si-psnr.csv 2>/dev/null) ]]; then
        echo "Skipping $model: results in $save already"
        continue
    fi
    echo "=== $model"
    uv run --no-sync cosdd-predict "$config"
    denoised=$(ls -td "$save"/denoised-* | head -n 1)
    uv run --no-sync --with careamics cosdd-evaluate "$denoised" "$data/highSNR" \
        --axes SYX --number-dimensions 2 --output "$save/si-psnr.csv"
done

echo "model,n_images,si_psnr"
for model in "${models[@]}"; do
    save=$(sed -n 's/^  save-path: *"\(.*\)"/\1/p' "experiments/dendrite/predict-$model.yaml")
    result=$(find "$save" -name si-psnr.csv 2>/dev/null | head -n 1)
    [[ -n $result ]] && tail -n 1 "$result" | sed "s/^mean,/$model,/"
done
