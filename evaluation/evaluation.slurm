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

bench_dir="$(realpath Test-Corpus/Public-Tests)"
common_dir="${bench_dir}"
translation_dir="translated_c2rust_crat_cfix"

mapfile -d '' project_dirs < <(find "${bench_dir}" -mindepth 3 -maxdepth 3 -type d -name "${translation_dir}" -print0)

postfix=""
agent_host="local_openai"
model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct"
tool_call_parser="qwen3_coder"
max_model_len="262144"
gpu_mem_util="0.9"

uv run main translation \
    "${project_dirs[@]}" \
    --postfix "${postfix}" \
    --in_apptainer \
    --apptainer_common_dir "${common_dir}" \
    --agent_host "${agent_host}" \
    --model_id "${model_id}" \
    --engine vllm \
    --engine_args \
    --tool-call-parser "${tool_call_parser}" \
    --max-model-len "${max_model_len}" \
    --gpu-memory-utilization "${gpu_mem_util}"
