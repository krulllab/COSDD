#!/usr/bin/env bash
# Download the mouse skull nuclei recording from Zenodo into
#   data/mouse_nuclei/example2_digital_offset300.tif
# then run experiments/prepare_mouse_nuclei.py.
#
# Set KEEP_ZIPS=1 to keep the zip (~340 MB) after extraction.
set -euo pipefail

cd "$(dirname "$0")/.."

url="https://zenodo.org/record/5156960/files/Mouse%20skull%20nuclei.zip"
dir=data/mouse_nuclei
zip="$dir/mouse_skull_nuclei.zip"
file=example2_digital_offset300.tif

if [[ -f "$dir/$file" ]]; then
    echo "mouse_nuclei: already present, skipping"
    exit 0
fi

mkdir -p "$dir"

echo "mouse_nuclei: downloading"
curl -fL --retry 5 -C - -o "$zip" "$url"

echo "mouse_nuclei: extracting"
unzip -o -j "$zip" "Mouse skull nuclei/$file" -d "$dir"

if [[ "${KEEP_ZIPS:-0}" != 1 ]]; then
    rm "$zip"
fi
