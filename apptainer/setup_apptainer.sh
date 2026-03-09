#!/bin/bash

set -e

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
TEST_CORPUS_LINK="${SCRIPT_DIR}/Test-Corpus"
TEST_CORPUS_CUSTOM_LINK="${SCRIPT_DIR}/Test-Corpus-Custom"
APPTAINER_SIF_LINK="${SCRIPT_DIR}/apptainer.sif"
APPTAINER_OVERLAY_LINK="${SCRIPT_DIR}/apptainer_ext3.img"
RUN_APPTAINER_SH_LINK="${SCRIPT_DIR}/run_apptainer.sh"

CONTAINER_REPO="git@github.com:Yale-PROCTOR/tractor-crat-dockerfile.git"
CONTAINER_REPO_DIR="$(pwd -P)/tractor-crat-dockerfile"

TEST_CORPUS="${CONTAINER_REPO_DIR}/Test-Corpus"
TEST_CORPUS_CUSTOM="${CONTAINER_REPO_DIR}/Test-Corpus-Custom"

APPTAINER_DIR="${CONTAINER_REPO_DIR}/automation/apptainer"
APPTAINER_DEF="${APPTAINER_DIR}/apptainer.def"
APPTAINER_SIF="${APPTAINER_DIR}/apptainer.sif"
APPTAINER_OVERLAY="${APPTAINER_DIR}/apptainer_ext3.img"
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
    # resize overlay with: e2fsck -f <overlay.img> && resize2fs <overlay.img> <size>G
fi

# the following will run in the apptainer with access to the host
# the apptainer has the VENVS_DIR environment variable already set
# uv is redirected to use the project environment using the UV_PROJECT_ENVIRONMENT
script="
    PROJ_VARS_APPTAINER=/.singularity.d/env/99-proj-vars.sh
    truncate -s 0 \${PROJ_VARS_APPTAINER}
    chmod +x \${PROJ_VARS_APPTAINER}

    PROJ_VENV=\${VENVS_DIR}/proj_venv

    cd ..
    export UV_PROJECT_ENVIRONMENT=\${PROJ_VENV}
    uv sync

    echo export PROJ_VENV=\${PROJ_VENV}
    echo export UV_PROJECT_ENVIRONMENT=\${PROJ_VENV} >> \${PROJ_VARS_APPTAINER}
    echo Installed project venv in \${PROJ_VENV}
"
apptainer exec --nv --overlay "${APPTAINER_OVERLAY}" "${APPTAINER_SIF}" bash -c "${script}"

echo "Setup successful"

set +e
