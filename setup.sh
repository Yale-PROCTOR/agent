#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
DRY_RUN=0
HOOKS=0

usage() {
    cat <<EOT
Usage: $(basename "$0") [OPTIONS]

Prepare the idiomaticity agent: sync its Python environment and fetch the Rust
components it needs. Safe to run repeatedly, from any directory, and as the
warmup of the proctor stage (it only needs a Rust toolchain, not a git checkout).

Options:
  --hooks      also install the git hooks (development checkouts only)
  --dry-run    print the steps instead of running them
  -h, --help   show this help message
EOT
}

while [ $# -gt 0 ]; do
    case "$1" in
    --hooks) HOOKS=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo "Unknown option: $1" >&2
        usage >&2
        exit 1
        ;;
    esac
    shift
done

run() {
    echo "+ $*"
    if [ "$DRY_RUN" -eq 0 ]; then
        "$@"
    fi
}

run uv sync --project "$SCRIPT_DIR"

# The agent runs clippy; fetch it now so that a run does not need the network.
if [ "$DRY_RUN" -eq 1 ] || command -v rustup >/dev/null 2>&1; then
    run rustup component add clippy
else
    echo "rustup not found, skipping the clippy component"
fi

# Fetch clippy lint maps now so runs in ephemeral containers do not need network.
run uv run --project "$SCRIPT_DIR" python -m idm_agent.clippy_lint_map

if [ "$HOOKS" -eq 1 ]; then
    if [ "$DRY_RUN" -eq 0 ] && [ ! -e "$SCRIPT_DIR/.git" ]; then
        echo "--hooks needs a git checkout, but there is no .git in $SCRIPT_DIR" >&2
        exit 1
    fi
    run uv run --project "$SCRIPT_DIR" pre-commit install \
        --hook-type pre-commit --hook-type pre-push
fi
