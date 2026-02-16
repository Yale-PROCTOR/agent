#!/bin/bash

#SBATCH --output=logs/%x-%j_%A_%a.out
#SBATCH --error=logs/%x-%j_%A_%a.err
#SBATCH --mail-type=ALL

#SBATCH --job-name=evaluation
#SBATCH --time=5:00:00
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --mem=100G
#SBATCH --cpus-per-task=2

# uv run main translation --postfix postfix --agent_host local_openai --model_id model_id --tool_call_parser tool_call_parser project_dirs
# uv run main translation --postfix postfix --agent_host remote_openai --model_id model_id --base_url base_url project_dirs

# uv run main idiomaticity project_dirs
# uv run main unsafety project_dirs
# uv run main tests project_dirs
# uv run main clippy_fix project_dirs
