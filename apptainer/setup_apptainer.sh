REPO_DIR="pipeline-automation"
REPO_PATCH="pipeline-automation.patch"

APPTAINER_DEF="apptainer.def"
APPTAINER_SIF="apptainer.sif"
APPTAINER_VENV="venv"
APPTAINER_OVERLAY="apptainer_ext3.img"

STRANDS_DIR=$(find "${APPTAINER_VENV}/lib" -type d -name strands)
STRANDS_PATCH="strands.patch"

set -e

if [[ ! -d "${REPO_DIR}" ]]; then
    git clone "git@github.com:DARPA-TRACTOR-Program/${REPO_DIR}.git"
    cd "${REPO_DIR}"
    git apply -vvv "../${REPO_PATCH}"
    cd ..
else
    echo "Found ${REPO_DIR}"
fi

cd "${REPO_DIR}"
if ! git diff | diff -q "../${REPO_PATCH}" -; then
    echo "${REPO_DIR} was not patched correctly"
    exit 1
fi
cd ..

if [[ ! -f "${APPTAINER_SIF}" ]]; then
    apptainer build "${APPTAINER_SIF}" "${APPTAINER_DEF}"
    echo "${APPTAINER_SIF}" built successfully
else
    echo "Found ${APPTAINER_SIF}"
fi

if [[ ! -f "${APPTAINER_OVERLAY}" ]]; then
    apptainer overlay create --sparse --size 5120 "${APPTAINER_OVERLAY}"
    echo "Created ${APPTAINER_OVERLAY}"
else
    echo "Found ${APPTAINER_OVERLAY}"
fi

if [[ ! -d "${APPTAINER_VENV}" ]]; then
    script="
        python3 -m venv ${APPTAINER_VENV}
        source ${APPTAINER_VENV}/bin/activate
        pip install -r ../requirements.txt
        pip install vllm
    "
    apptainer exec --nv "${APPTAINER_SIF}" bash -c "${script}"
    echo "Created ${APPTAINER_VENV}"
else
    echo "Found ${APPTAINER_VENV}"
fi

if [[ ! -f "${STRANDS_DIR}/${STRANDS_PATCH}" ]]; then
    cp "${STRANDS_PATCH}" "${STRANDS_DIR}"
    cd "${STRANDS_DIR}"
    patch --strip 1 --forward --input "${STRANDS_PATCH}"
    echo "Applied ${STRANDS_PATCH} in ${STRANDS_DIR}"
else
    echo "Found ${STRANDS_PATCH} in ${STRANDS_DIR}"
fi

echo "Setup successful"

set +e
