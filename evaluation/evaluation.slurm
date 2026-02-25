#!/bin/bash

#SBATCH --output=logs/%x-%j_%A_%a.out
#SBATCH --error=logs/%x-%j_%A_%a.err
#SBATCH --mail-type=ALL

#SBATCH --job-name=evaluation
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=4

run_in_apptainer() {
    common_root_dir="$(realpath "${1}")"
    code_dir="$(dirname "$(pwd -P)")"

    TMP_DIR="/tmp"
    VAR_TMP_DIR="/var/tmp"
    HF_HOME="$(realpath "${HF_HOME}")"
    VLLM_CACHE_ROOT="$(realpath "${VLLM_CACHE_ROOT}")"
    VLLM_CONFIG_ROOT="$(realpath "${VLLM_CONFIG_ROOT}")"

    apptainer_sif="${code_dir}/apptainer/apptainer.sif"
    apptainer_overlay="${code_dir}/apptainer/apptainer_ext3.img"

    apptainer exec \
        --nv \
        --overlay "${apptainer_overlay}" \
        --containall \
        --bind "${TMP_DIR}" \
        --bind "${VAR_TMP_DIR}" \
        --bind "${HF_HOME}" \
        --env HF_HOME="${HF_HOME}" \
        --bind "${VLLM_CACHE_ROOT}" \
        --env VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT}" \
        --bind "${VLLM_CONFIG_ROOT}" \
        --env VLLM_CONFIG_ROOT="${VLLM_CONFIG_ROOT}" \
        --bind "${code_dir}" \
        --bind "${common_root_dir}" \
        --pwd "$(pwd -P)" \
        "${apptainer_sif}" \
        "${@:2}"
}

# common root dir should be a common parent dir among the project dirs
# use the following to run in apptainer if needed:
# common_root_dir="common/dir"
# run_in_apptainer "${common_root_dir}" \
# <command to run>

# uv run main translation --postfix postfix --agent_host local_openai --model_id model_id --tool_call_parser tool_call_parser project_dirs
# uv run main translation --postfix postfix --agent_host remote_openai --model_id model_id --base_url base_url project_dirs

# uv run main idiomaticity project_dirs
# uv run main unsafety project_dirs
# uv run main tests project_dirs
# uv run main clippy_fix project_dirs

bench_dir="$(realpath Test-Corpus/Public-Tests)"
common_root_dir="${bench_dir}"
translation_dir="translated_c2rust_crat_cfix"

mapfile -d '' project_dirs < <(find "${bench_dir}" -mindepth 3 -maxdepth 3 -type d -name "${translation_dir}" -print0)

postfix=""
agent_host="local_openai"
model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct"
tool_call_parser="qwen3_coder"
max_model_len="262144"
gpu_mem_util="0.9"

run_in_apptainer "${common_root_dir}" \
    uv run main translation \
    "${project_dirs[@]}" \
    --postfix "${postfix}" \
    --agent_host "${agent_host}" \
    --model_id "${model_id}" \
    --vllm_args \
    --tool-call-parser "${tool_call_parser}" \
    --max-model-len "${max_model_len}" \
    --gpu-memory-utilization "${gpu_mem_util}"
