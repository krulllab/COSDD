#!/usr/bin/env bash
# Download DeepCAD-RT soma 9 and dendrite 11 recordings from Zenodo into
#   data/soma/{lowSNR,highSNR}/550Vx575H_FOV_30Hz_0.2power_00001_MC.tif
#   data/dendrite/{lowSNR,highSNR}/550Vx575H_FOV_30Hz_0.2power_00004_MC.tif
# then run experiments/prepare_deepcad_data.py.
#
# Each zip is ~4.5 GB and expands to two ~3.1 GB tifs.
# Set KEEP_ZIPS=1 to keep the zips after extraction.
set -euo pipefail

cd "$(dirname "$0")/.."

download() {
    local name=$1 url=$2 stem=$3
    local dir="data/$name"
    local zip="$dir/$name.zip"

    if [[ -f "$dir/lowSNR/${stem}_MC.tif" && -f "$dir/highSNR/${stem}_MC.tif" ]]; then
        echo "$name: already present, skipping"
        return
    fi

    mkdir -p "$dir/lowSNR" "$dir/highSNR"

    echo "$name: downloading"
    curl -fL --retry 5 -C - -o "$zip" "$url"

    for snr in lowSNR highSNR; do
        echo "$name: extracting $snr"
        unzip -o -j "$zip" "${stem}_${snr}_MC.tif" -d "$dir/$snr"
        mv "$dir/$snr/${stem}_${snr}_MC.tif" "$dir/$snr/${stem}_MC.tif"
    done

    if [[ "${KEEP_ZIPS:-0}" != 1 ]]; then
        rm "$zip"
    fi
}

download soma \
    "https://zenodo.org/record/8080615/files/9_ZOOM1.3_550Vx575H_FOV_30Hz_150umdepth_0.2power_10AMP.zip" \
    550Vx575H_FOV_30Hz_0.2power_00001

download dendrite \
    "https://zenodo.org/record/8079117/files/11_ZOOM1.3_550Vx575H_FOV_30Hz_80umdepth_dendrite_0.2power_10AMP.zip" \
    550Vx575H_FOV_30Hz_0.2power_00004
