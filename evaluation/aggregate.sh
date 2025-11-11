#!/bin/bash

usage() {
    >&2 cat <<EOF
Usage: $0 <bundles dir>
EOF
    exit 1
}
bundles_dir="${1}"

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
pyfile="${SCRIPT_DIR}/aggregate.py"

types=("unsafety" "idiomaticity")
bundles=("B01_organic" "B01_synthetic" "P00_perlin_noise" "P01_sphincs_plus")
confs=("c2rust" "c2rust_cfix" "c2rust_crat" "c2rust_crat_cfix")

for type in "${types[@]}"; do
    out_dir="${type}_results"
    mkdir "${out_dir}" >/dev/null 2>&1

    for bundle_dir in "${bundles[@]}"; do
        bundle_path="${bundles_dir}/${bundle_dir}"

        for conf in "${confs[@]}"; do
            file_pattern="**/translated_${conf}/results/${type}.json"
            out_prefix="${out_dir}/${bundle_dir}_${conf}"

            python3 "${pyfile}" \
                --json_type "${type}" \
                --bundle_path "${bundle_path}" \
                --file_pattern "${file_pattern}" \
                --out_prefix "${out_prefix}"
        done
    done
done
