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

export TOKENIZERS_PARALLELISM=true
export PYTORCH_ALLOC_CONF=expandable_segments:True

available_port() {
    first_port=8000
    last_port=8100

    for port in $(seq "${first_port}" "${last_port}"); do
        if ! (echo >"/dev/tcp/localhost/${port}") >/dev/null 2>&1; then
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
    tool_call_parser="${4}"

    vllm_log="${res_dir}/vllm_server.log"
    host="localhost"
    gpu_mem_util="0.9"
    max_model_len="262144"

    echo "starting vllm"

    # --enable-reasoning --reasoning-parser deepseek_r1 \

    # start vllm server in the background
    vllm serve --host "${host}" --port "${port}" \
        --gpu_memory_utilization "${gpu_mem_util}" \
        --max_model_len "${max_model_len}" \
        --enable-auto-tool-choice --tool-call-parser "${tool_call_parser}" \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        "${model_id}" \
        &>"${vllm_log}" &

    VLLM_PID=$!

    # wait for the vllm server to connect
    until nc -z "${host}" "${port}" &>/dev/null; do
        if ! kill -0 "${VLLM_PID}" &>/dev/null; then
            echo "vllm terminated abruptly"
            exit 1
        else
            echo "waiting for vllm to connect to ${host}:${port}"
            sleep 10
        fi
    done

    echo "vllm is connected"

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

copy_rust_project() {
    source_dir="${1}"
    dest_dir="${2}"

    [[ -d "${dest_dir}" ]] && rm -rf "${dest_dir}"
    mkdir -p "${dest_dir}"

    find "${source_dir}" -mindepth 1 -maxdepth 1 -name "target" -prune -o -print0 |
        while IFS= read -r -d $'\0' item; do
            cp -r "${item}" "${dest_dir}"
        done
}

run_translation() {
    postfix="${1//-/}"
    original_project_dir="${2}"
    agent_host="${3}"
    model_id="${4}"

    model_norm="${model_id//\//--}"
    model_norm="${model_norm//:/.}"

    project_dir="${original_project_dir}_${model_norm}${postfix}"
    copy_rust_project "${original_project_dir}" "${project_dir}"

    res_dir="${project_dir}/llm"
    mkdir -p "${res_dir}"

    out_log="${res_dir}/log.out"
    err_log="${res_dir}/log.err"

    case "${agent_host}" in
    local_openai)
        tool_call_parser="${5}"
        port=$(available_port)
        start_vllm "${res_dir}" "${port}" "${model_id}" "${tool_call_parser}"
        VLLM_PID=$!

        agent_type="openai"
        base_url="http://localhost:${port}/v1"
        api_key="None"
        rest_args=("${@:6}")

        python3 ../src/translate.py \
            --agent_type "${agent_type}" \
            --model_id "${model_id}" \
            --base_url "${base_url}" \
            --api_key "${api_key}" \
            --project_dir "${project_dir}" \
            --res_dir "${res_dir}" \
            "${rest_args[@]}" \
            >"${out_log}" 2>"${err_log}"

        stop_vllm "${VLLM_PID}"
        ;;

    remote_openai)
        agent_type="openai"
        base_url="${5}"
        api_key="${OPENAI_API_KEY}"
        rest_args=("${@:6}")

        python3 ../src/translate.py \
            --agent_type "${agent_type}" \
            --model_id "${model_id}" \
            --base_url "${base_url}" \
            --api_key "${api_key}" \
            --project_dir "${project_dir}" \
            --res_dir "${res_dir}" \
            "${rest_args[@]}" \
            >"${out_log}" 2>"${err_log}"
        ;;

    *)
        echo "Unsupported agent host: ${agent_host}"
        ;;
    esac

    new_original_project_dir="${original_project_dir}_before_${model_norm}${postfix}"
    status_json="${res_dir}/status.json"

    if grep -q '"success": true' "${status_json}"; then
        echo mv "${original_project_dir}" "${new_original_project_dir}"
        echo mv "${project_dir}" "${original_project_dir}"
    fi
}

run_idiomaticity() {
    postfix="${1//-/}"
    original_project_dir="${2}"
    model_id="${3}"

    model_norm="${model_id//\//--}"
    model_norm="${model_norm//:/.}"

    model_part="_${model_norm}"
    [[ -z "${model_norm}" ]] && model_part=""

    project_dir="${original_project_dir}${model_part}${postfix}"
    out_file="${project_dir}/results/idiomaticity.json"

    measure_idiomaticity \
        --manifest "${project_dir}/Cargo.toml" \
        --output "${out_file}" \
        --debug \
        --uid "$(id -u)" \
        --gid "$(id -g)"
}

run_unsafety() {
    postfix="${1//-/}"
    original_project_dir="${2}"
    model_id="${3}"

    model_norm="${model_id//\//--}"
    model_norm="${model_norm//:/.}"

    model_part="_${model_norm}"
    [[ -z "${model_norm}" ]] && model_part=""

    project_dir="${original_project_dir}${model_part}${postfix}"
    out_file="${project_dir}/results/unsafety.json"

    measure_unsafety \
        "${project_dir}" \
        2>&1 | tee "${out_file}"
}

run_tests_f() {
    postfix="${1//-/}"
    original_project_dir="${2}"
    model_id="${3}"

    model_norm="${model_id//\//--}"
    model_norm="${model_norm//:/.}"

    model_part="_${model_norm}"
    [[ -z "${model_norm}" ]] && model_part=""

    project_dir="${original_project_dir}${model_part}${postfix}"
    tests_xml="${project_dir}/results/tests.xml"

    run_tests "${project_dir}" "${tests_xml}" --verbose
}

run_clippy_fix() {
    postfix="${1//-/}"
    original_project_dir="${2}"
    tag="_clippy_fix"

    project_dir="${original_project_dir}${tag}${postfix}"
    copy_rust_project "${original_project_dir}" "${project_dir}"

    echo "Running clippy --fix in ${project_dir}"
    while cargo clippy \
        --fix \
        --allow-no-vcs \
        --allow-dirty \
        --manifest-path "${project_dir}/Cargo.toml" 2>&1 |
        tee /dev/tty |
        grep -q "run \`cargo clippy --fix"; do
        echo "Running nested clippy --fix"
    done
}

mode="${1}"
case "${mode}" in
translation)
    run_translation "${@:2}"
    exit 0
    ;;

idiomaticity)
    run_idiomaticity "${@:2}"
    exit 0
    ;;

unsafety)
    run_unsafety "${@:2}"
    exit 0
    ;;

tests)
    run_tests_f "${@:2}"
    exit 0
    ;;

clippy_fix)
    run_clippy_fix "${@:2}"
    exit 0
    ;;

*)
    echo "Running as main"
    ;;
esac

# main content here
# run_translation "-" project_dir local_openai model tool_call_parser
# run_translation "-" project_dir remote_openai model base_url
# run_idiomaticity "-" project_dir model
# run_unsafety "-" project_dir model
# run_tests "-" project_dir model
# run_clippy_fix "-" project_dir
