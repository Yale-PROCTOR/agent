#!/bin/bash

#SBATCH --output=logs/%x-%j_%A_%a.out
#SBATCH --error=logs/%x-%j_%A_%a.err
#SBATCH --mail-type=ALL

#SBATCH --job-name=evaluation_in_apptainer
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --mem=100G
#SBATCH --cpus-per-task=2

run_in_apptainer() {
    source_dir="$(realpath "${1}")"
    source_dir_dir="$(dirname "${source_dir}")"

    root_dir="${source_dir_dir%Public-Tests*}"
    if [[ "${root_dir}" == "${source_dir_dir}" ]]; then
        echo "source dir is not subset of Public-Tests: ${source_dir}"
        exit 0
    fi

    code_dir="$(dirname "$(pwd -P)")"

    HOME_CACHE="${HOME}/.cache"
    HF_HOME="$(realpath "${HF_HOME}")"

    apptainer_venv="${code_dir}/apptainer/venv"
    apptainer_sif="${code_dir}/apptainer/apptainer.sif"
    apptainer_overlay="${code_dir}/apptainer/apptainer_ext3.img"

    script="
        export HF_HOME=${HF_HOME}
        source ${apptainer_venv}/bin/activate
        ${*:2}
    "

    apptainer exec \
        --nv \
        --overlay "${apptainer_overlay}" \
        --containall \
        --bind "${HOME_CACHE}" \
        --bind "${HF_HOME}" \
        --bind "${code_dir}" \
        --bind "${root_dir}" \
        --bind "${source_dir_dir}" \
        --pwd "$(pwd -P)" \
        "${apptainer_sif}" \
        bash -c "${script}"
}

run_translation() {
    project_dir="${2}"
    run_in_apptainer "${project_dir}" ./evaluation.slurm translation "${@}"
}

run_idiomaticity() {
    project_dir="${2}"
    run_in_apptainer "${project_dir}" ./evaluation.slurm idiomaticity "${@}"
}

run_unsafety() {
    project_dir="${2}"
    run_in_apptainer "${project_dir}" ./evaluation.slurm unsafety "${@}"
}

run_tests() {
    project_dir="${2}"
    run_in_apptainer "${project_dir}" ./evaluation.slurm tests "${@}"
}

run_clippy_fix() {
    project_dir="${2}"
    run_in_apptainer "${project_dir}" ./evaluation.slurm clippy_fix "${@}"
}

# project_dir is the directory of the originating project
# the real project directory is computed dynamically

# run_translation "-" project_dir local_openai model tool_call_parser
# run_translation "-" project_dir remote_openai model base_url
# run_idiomaticity "-" project_dir model
# run_unsafety "-" project_dir model
# run_tests "-" project_dir model
# run_clippy_fix "-" project_dir
