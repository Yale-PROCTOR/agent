#!/bin/bash

MNT_SOURCE_DIR=/tmp/src
MNT_HARNESS_SOURCE_DIR=/tmp/harness_src

MNT_BUILD_DIR=/usr/execute_code
MNT_HARNESS_BUILD_DIR=/usr/execute_code/build

MNT_OUT_DIR=/tmp/out



APPTAINER_SIF="${1}"
APPTAINER_OVERLAY="${2}"
MODE="${3}"


case "${MODE}" in
    unsafety)
        SOURCE_DIR="${4}"
        OUT_FILE="${5}"

        apptainer run \
            --overlay "${APPTAINER_OVERLAY}" \
            --no-mount bind-paths \
            --mount type=bind,source="${SOURCE_DIR}",dst="${MNT_SOURCE_DIR}" \
            "${APPTAINER_SIF}" \
                "${MODE}" \
                "${MNT_SOURCE_DIR}" \
                ${@:6} \
                > "${OUT_FILE}" 2> "${OUT_FILE}"
    ;;

    idiomaticity)
        SOURCE_DIR="${4}"
        OUT_FILE="${5}"

        OUT_DIR=$(dirname "${OUT_FILE}")
        OUT_BASE=$(basename "${OUT_FILE}")

        apptainer run \
            --overlay "${APPTAINER_OVERLAY}" \
            --no-mount bind-paths \
            --mount type=bind,source="${SOURCE_DIR}",dst="${MNT_SOURCE_DIR}" \
            --mount type=bind,source="${OUT_DIR}",dst="${MNT_OUT_DIR}" \
            "${APPTAINER_SIF}" \
                "${MODE}" \
                --manifest "${MNT_SOURCE_DIR}/Cargo.toml" \
                --output "${MNT_OUT_DIR}/${OUT_BASE}" \
                --uid $(id -u) \
                --gid $(id -g) \
                ${@:6}
    ;;

    compilation)
        TARGET="${4}"
        SOURCE_DIR="${5}"
        BUILD_DIR="${6}"

        case "${TARGET}" in
            executable)
                apptainer run \
                    --overlay "${APPTAINER_OVERLAY}" \
                    --no-mount bind-paths \
                    --mount type=bind,source="${SOURCE_DIR}",dst="${MNT_SOURCE_DIR}" \
                    --mount type=bind,source="${BUILD_DIR}",dst="${MNT_BUILD_DIR}" \
                    "${APPTAINER_SIF}" \
                        "${MODE}" \
                        "${TARGET}" \
                        ${@:7}
            ;;

            library)
                HARNESS_SOURCE_DIR="${7}"
                HARNESS_BUILD_DIR="${8}"

                apptainer run \
                    --overlay "${APPTAINER_OVERLAY}" \
                    --no-mount bind-paths \
                    --mount type=bind,source="${SOURCE_DIR}",dst="${MNT_SOURCE_DIR}" \
                    --mount type=bind,source="${BUILD_DIR}",dst="${MNT_BUILD_DIR}" \
                    --mount type=bind,source="${HARNESS_SOURCE_DIR}",dst="${MNT_HARNESS_SOURCE_DIR}" \
                    --mount type=bind,source="${HARNESS_BUILD_DIR}",dst="${MNT_HARNESS_BUILD_DIR}" \
                    "${APPTAINER_SIF}" \
                        "${MODE}" \
                        "${TARGET}" \
                        ${@:9}
            ;;

            *)
                echo "Unknown target '${TARGET}'"
                exit 1
            ;;
        esac
    ;;

    testing)
        TARGET="${4}"
        OUT_DIR="${5}"

        case "${TARGET}" in
            executable)
                BUILD_DIR="${6}"

                apptainer run \
                    --overlay "${APPTAINER_OVERLAY}" \
                    --no-mount bind-paths \
                    --mount type=bind,source="${BUILD_DIR}",dst="${MNT_BUILD_DIR}" \
                    --mount type=bind,source="${OUT_DIR}",dst="${MNT_OUT_DIR}" \
                    "${APPTAINER_SIF}" \
                        "${MODE}" \
                        "${TARGET}" \
                        ${@:7}
            ;;

            library)
                HARNESS_BUILD_DIR="${6}"

                apptainer run \
                    --overlay "${APPTAINER_OVERLAY}" \
                    --no-mount bind-paths \
                    --mount type=bind,source="${HARNESS_BUILD_DIR}",dst="${MNT_HARNESS_BUILD_DIR}" \
                    --mount type=bind,source="${OUT_DIR}",dst="${MNT_OUT_DIR}" \
                    "${APPTAINER_SIF}" \
                    "${MODE}" \
                    "${TARGET}" \
                    ${@:7}
            ;;

            *)
                echo "Unknown target '${TARGET}'"
                exit 1
            ;;
        esac
    ;;

    *)
        echo "Unknown mode: '${MODE}'"
        exit 1
    ;;
esac
