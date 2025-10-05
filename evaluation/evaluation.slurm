#!/bin/bash

#SBATCH --output=logs/%x-%j_%A_%a.out
#SBATCH --error=logs/%x-%j_%A_%a.err
#SBATCH --mail-type=ALL

#SBATCH --job-name=evaluation
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --mem=100G
#SBATCH --cpus-per-task=4

source ~/.bashrc

module purge
module load miniconda
conda activate proctor

export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

available_port() {
    first_port=8000
    last_port=8100

    for port in $(seq "${first_port}" "${last_port}"); do
        if ! $( (echo >"/dev/tcp/localhost/${port}") > /dev/null 2>&1 ); then
            echo "${port}"
            return 0
        fi
    done

    echo "No available port found"
    exit 1
}

start_vllm() {
    res_dir="${1}"
    port="${2}"
    model_id="${3}"

    vllm_log="${res_dir}/vllm_server.log"
    host="localhost"
    gpu_mem_util="0.9"
    max_model_len="30000"
    tool_call_parser="hermes"

    echo "starting vllm"
    conda activate vllm

    # --enable-reasoning --reasoning-parser deepseek_r1 \

    # start vllm server in the background
    vllm serve --host "${host}" --port "${port}" \
        --gpu_memory_utilization "${gpu_mem_util}" \
        --max_model_len "${max_model_len}" \
        --enable-auto-tool-choice --tool-call-parser "${tool_call_parser}" \
        "${model_id}" > "${vllm_log}" 2>&1 &

    VLLM_PID=$!

    # wait for the vllm server to connect
    until $(nc -z "${host}" "${port}" 2> /dev/null)
    do
        if ! $(kill -0 "${VLLM_PID}" 2> /dev/null); then
            echo "vllm terminated abruptly"
            exit 1
        else
            echo "waiting for vllm to connect to ${host}:${port}"
            sleep 10
        fi
    done

    echo "vllm is connected"
    conda deactivate

    # return the process id of vllm as exit status
    return "${VLLM_PID}"
}

stop_vllm() {
    VLLM_PID="${1}"

    echo "shutting down vllm"

    kill -SIGTERM "${VLLM_PID}"
    wait "${VLLM_PID}"

    echo "vllm has shut down"
}

run_in_apptainer() {
    source_dir="$(realpath ${1})"
    code_dir="$(dirname $(pwd -P))"

    apptainer_venv="${code_dir}/apptainer/venv"
    apptainer_sif="${code_dir}/apptainer/apptainer.sif"
    apptainer_overlay="${code_dir}/apptainer/apptainer_ext3.img"

    script="
        source ${apptainer_venv}/bin/activate
        ${@:2}
    "

    apptainer exec \
        --overlay "${apptainer_overlay}" \
        --containall \
        --mount type=bind,src="${code_dir}",dst="${code_dir}" \
        --mount type=bind,src="${source_dir}",dst="${source_dir}" \
        --pwd "$(pwd -P)" \
        "${apptainer_sif}" \
        bash -c "${script}"
}

copy_rust_project() {
    source_dir="${1}"
    dest_dir="${2}"
    mkdir -p "${dest_dir}"

    for item in $(ls -A -I "target" "${source_dir}"); do
        cp -r "${source_dir}/${item}" "${dest_dir}"
    done
}

run_on() {
    postfix="${1}"
    original_project_dir="${2}"
    agent_host="${3}"
    model_id="${4}"

    model_norm="${model_id//\//--}"
    model_norm="${model_norm//:/.}"

    project_dir="${original_project_dir}_${model_norm}"
    copy_rust_project "${original_project_dir}" "${project_dir}"

    project_name=$(basename "${original_project_dir%/translation}")
    res_dir="results/${agent_host}/${model_norm}/${project_name}${postfix}"
    mkdir -p "${res_dir}"

    out_log="${res_dir}/log.out"
    err_log="${res_dir}/log.err"

    pyfile="../src/translate.py"

    case "${agent_host}" in
        local_openai)
            port=$(available_port)
            start_vllm "${res_dir}" "${port}" "${model_id}"
            VLLM_PID=$!

            agent_type="openai"
            base_url="http://localhost:${port}/v1"
            api_key="None"
            rest_args="${@:5}"

            run_in_apptainer "${project_dir}" \
                python3 "${pyfile}" \
                    --agent_type "${agent_type}" \
                    --model_id "${model_id}" \
                    --base_url "${base_url}" \
                    --api_key "${api_key}" \
                    --project_dir "${project_dir}" \
                    --res_dir "${res_dir}" \
                    ${rest_args} \
                > "${out_log}" 2> "${err_log}"

            stop_vllm "${VLLM_PID}"
        ;;

        remote_openai)
            agent_type="openai"
            base_url="${5}"
            api_key="${OPENAI_API_KEY}"
            rest_args="${@:6}"

            run_in_apptainer "${project_dir}" \
                python3 "${pyfile}" \
                    --agent_type "${agent_type}" \
                    --model_id "${model_id}" \
                    --base_url "${base_url}" \
                    --api_key "${api_key}" \
                    --project_dir "${project_dir}" \
                    --res_dir "${res_dir}" \
                    ${rest_args} \
                > "${out_log}" 2> "${err_log}"
        ;;

        *)
            echo "Unsupported agent host: ${agent_host}"
        ;;
    esac
}

# run_on "" project_dir local_openai model
# run_on "" project_dir remote_openai model base_url
