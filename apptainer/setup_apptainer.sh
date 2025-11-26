#!/bin/bash

set -e

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
TEST_CORPUS_LINK="${SCRIPT_DIR}/Test-Corpus"
TEST_CORPUS_CUSTOM_LINK="${SCRIPT_DIR}/Test-Corpus-Custom"
APPTAINER_SIF_LINK="${SCRIPT_DIR}/apptainer.sif"
APPTAINER_OVERLAY_LINK="${SCRIPT_DIR}/apptainer_ext3.img"
APPTAINER_VENV_LINK="${SCRIPT_DIR}/venv"
RUN_APPTAINER_SH_LINK="${SCRIPT_DIR}/run_apptainer.sh"

CONTAINER_REPO="git@github.com:actyp/tractor-crat-dockerfile.git"
CONTAINER_REPO_DIR="$(pwd -P)/tractor-crat-dockerfile"

TEST_CORPUS="${CONTAINER_REPO_DIR}/Test-Corpus"
TEST_CORPUS_CUSTOM="${CONTAINER_REPO_DIR}/Test-Corpus-Custom"

APPTAINER_DIR="${CONTAINER_REPO_DIR}/automation/apptainer"
APPTAINER_DEF="${APPTAINER_DIR}/apptainer.def"
APPTAINER_SIF="${APPTAINER_DIR}/apptainer.sif"
APPTAINER_OVERLAY="${APPTAINER_DIR}/apptainer_ext3.img"
APPTAINER_VENV="${APPTAINER_DIR}/venv"
RUN_APPTAINER_SH="${APPTAINER_DIR}/run_apptainer.sh"

if [[ ! -d "${CONTAINER_REPO_DIR}" ]]; then
    git clone "${CONTAINER_REPO}"
    cd "${CONTAINER_REPO_DIR}"
    git checkout automation
    cd automation
    ./download.sh

    ln -sf "${TEST_CORPUS}" "${TEST_CORPUS_LINK}"
    ln -sf "${TEST_CORPUS_CUSTOM}" "${TEST_CORPUS_CUSTOM_LINK}"
    ln -sf "${RUN_APPTAINER_SH}" "${RUN_APPTAINER_SH_LINK}"
else
    echo "Found ${CONTAINER_REPO_DIR}"
    cd "${CONTAINER_REPO_DIR}"
    if ! git pull | grep 'Already up to date.'; then
        echo "Updated ${CONTAINER_REPO_DIR}"
    fi
fi

if [[ ! -f "${APPTAINER_SIF}" ]]; then
    cd "${APPTAINER_DIR}"
    apptainer build "${APPTAINER_SIF}" "${APPTAINER_DEF}"
    ln -sf "${APPTAINER_SIF}" "${APPTAINER_SIF_LINK}"
    echo "${APPTAINER_SIF}" built successfully
else
    echo "Found ${APPTAINER_SIF}"
fi

if [[ ! -f "${APPTAINER_OVERLAY}" ]]; then
    apptainer overlay create --sparse --size 20480 "${APPTAINER_OVERLAY}"
    ln -sf "${APPTAINER_OVERLAY}" "${APPTAINER_OVERLAY_LINK}"
    echo "Created ${APPTAINER_OVERLAY}"
else
    echo "Found ${APPTAINER_OVERLAY}"
fi

if [[ ! -d "${APPTAINER_VENV}" ]]; then
    script="
        python3 -m venv ${APPTAINER_VENV}
        source ${APPTAINER_VENV}/bin/activate
        pip install -r ${SCRIPT_DIR}/../requirements.txt
        pip install vllm
    "
    apptainer exec --nv "${APPTAINER_SIF}" bash -c "${script}"
    ln -sf "${APPTAINER_VENV}" "${APPTAINER_VENV_LINK}"
    echo "Created ${APPTAINER_VENV}"
else
    echo "Found ${APPTAINER_VENV}"
fi

STRANDS_DIR=$(find "${APPTAINER_VENV}/lib" -type d -name strands)
STRANDS_PATCH="strands.patch"

if [[ ! -f "${STRANDS_DIR}/${STRANDS_PATCH}" ]]; then
    cp "${SCRIPT_DIR}/${STRANDS_PATCH}" "${STRANDS_DIR}"
    cd "${STRANDS_DIR}"
    patch --strip 1 --forward --input "${STRANDS_PATCH}"
    echo "Applied ${STRANDS_PATCH} in ${STRANDS_DIR}"
else
    echo "Found ${STRANDS_PATCH} in ${STRANDS_DIR}"
fi

echo "Setup successful"

set +e
