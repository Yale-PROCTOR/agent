REPO_DIR="pipeline-automation"
REPO_PATCH="pipeline-automation.patch"
APPTAINER_DEF="apptainer.def"
APPTAINER_SIF="apptainer.sif"

set -e

if [[ ! -d "${REPO_DIR}" ]]; then
    git clone "git@github.com:DARPA-TRACTOR-Program/${REPO_DIR}.git"
    cd "${REPO_DIR}"
    git apply -vvv "../${REPO_PATCH}"
    cd ..
fi

cd "${REPO_DIR}"
if ! git diff | diff -q "../${REPO_PATCH}" -; then
    echo "The repo was not patched correctly"
    exit 1
fi
cd ..

apptainer build "${APPTAINER_SIF}" "${APPTAINER_DEF}"

echo "${APPTAINER_SIF}" built successfully

set +e
