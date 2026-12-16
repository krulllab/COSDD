#!/bin/bash --login

# Measures the PSNR (--scale-variant) of the latest denoised-* directory of every model against
# the high_snr of its flux level, f*/high_snr.
#   - Results of each run: <denoised dir>/psnr.csv
#   - Mean of every run:   quantised_images/psnr-summary.csv
# Models without a denoised-* directory are skipped.
#
# Run from the repo root:
#   bash experiments/mouse_nuclei/evaluate.sh
set -euo pipefail

data=./data/mouse_nuclei/quantised_images
models=(continuous/gaussian discrete/logistic)

# denoised-DD-MM-YY_HH-MM-SS, as named by cosdd-predict. Sorted on YYMMDDHHMMSS, since its name sorts by day first.
latest() {
    for d in "$1"/denoised-*/; do
        [[ -d $d ]] || continue
        stamp=$(basename "$d" | sed -n 's/^denoised-\(..\)-\(..\)-\(..\)_\(..\)-\(..\)-\(..\)$/\3\2\1\4\5\6/p')
        if [[ -n $stamp ]]; then echo "$stamp ${d%/}"; fi
    done | sort | tail -n 1 | cut -d' ' -f2-
}

summary=$data/psnr-summary.csv
echo "flux,model,denoised,n_images,psnr" > "$summary.$$"
trap 'rm -f "$summary.$$"' EXIT

for flux in $(cd "$data" && ls -d f*/ | tr -d / | sort -V); do
    for model in "${models[@]}"; do
        denoised=$(latest "$data/$flux/$model")
        if [[ -z $denoised ]]; then
            echo "Skipping $flux $model: no denoised-* directory in $data/$flux/$model"
            continue
        fi
        echo "=== $flux $model: $(basename "$denoised")"
        uv run --with careamics cosdd-evaluate "$denoised" "$data/$flux/high_snr" \
            --axes SYX --scale-variant
        tail -n 1 "$denoised/psnr.csv" | sed "s|^mean,|$flux,$model,$(basename "$denoised"),|" >> "$summary.$$"
    done
done

mv "$summary.$$" "$summary"
column -s, -t "$summary"
