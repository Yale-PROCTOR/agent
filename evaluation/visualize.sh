#!/bin/bash

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
pyfile="${SCRIPT_DIR}/visualize.py"

types=("unsafety" "idiomaticity")
bundles=("B01_organic" "B01_synthetic" "P00_perlin_noise" "P01_sphincs_plus")
confs=("c2rust" "c2rust_cfix" "c2rust_crat" "c2rust_crat_cfix")

for type in "${types[@]}"; do
    json_dir="${type}_results"

    if [[ ! -d "${json_dir}" ]]; then
        echo "No directory found: ${json_dir}"
        continue
    fi

    out_dir="${json_dir}/tables"
    out_file="${out_dir}/${type}.txt"
    mkdir "${out_dir}" >/dev/null 2>&1

    python3 "${pyfile}" \
        --json_type "${type}" \
        --json_dir "${json_dir}" \
        --bundles "${bundles[@]}" \
        --confs "${confs[@]}" \
        --out_file "${out_file}"
done
