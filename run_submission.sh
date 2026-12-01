#!/usr/bin/env bash
set -euo pipefail
umask 007
: "${IFAB_AFS_HOME:=${HOME:?Personal AFS home is unavailable}}"
export IFAB_AFS_HOME
export BUILD_JOBS="${BUILD_JOBS:-120}"
export H3_BASE_PYTHON="${H3_BASE_PYTHON:-/usr/local/bin/python3}"
export H3_DELIVERY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export H3_AFS_OUTPUT_DIR="${H3_AFS_OUTPUT_DIR:-$H3_DELIVERY_DIR/result/run-$(date -u +%Y%m%dT%H%M%SZ)-$$}"

# Keep progress on stderr so callers can capture the command's stdout.
h3_with_progress() (
    message=$1
    shift
    started=$SECONDS
    printf '%s。\n' "$message" >&2
    report_progress() {
        tick=
        trap 'if [ -n "$tick" ]; then kill "$tick" 2>/dev/null || true; fi; exit 0' TERM INT
        while :; do
            sleep 10 & tick=$!
            wait "$tick" || exit 0
            tick=
            printf '%s（本阶段已用 %d 秒）。\n' "$message" "$((SECONDS - started))"
        done
    }
    report_progress >&2 & reporter=$!
    trap 'kill "$reporter" 2>/dev/null || true; wait "$reporter" 2>/dev/null || true' EXIT
    "$@"
)

# Read NUL-delimited fields so paths and prompts survive verbatim.
exec {arguments_fd}< <(env -u PYTHONPATH -u PYTHONHOME "$H3_BASE_PYTHON" -Bu \
    "$H3_DELIVERY_DIR/scripts/h3_submission_record.py" resolve "$@")
arguments_pid=$!
mapfile -d '' -t resolved <&"$arguments_fd"
exec {arguments_fd}<&-
wait "$arguments_pid"
mode="${resolved[0]}"
if [ "$mode" = help ]; then
    printf '%s' "${resolved[1]}"
    exit 0
fi
export FIRST_FRAME="${resolved[1]}" MODEL_PATH="${resolved[2]}"
export H3_SUBMISSION_CONFIG="${resolved[3]}"
export H3_RUN_GPUS="${resolved[4]}"
generation_args=("${resolved[@]:5}")
export H3_WHEELHOUSE="${H3_WHEELHOUSE:-$H3_DELIVERY_DIR/third_party/offline-wheels}"
stage_args=(--source "$H3_DELIVERY_DIR" --wheelhouse "$H3_WHEELHOUSE")
if [ -n "${H3_NODE_ROOT:-}" ]; then stage_args+=(--node "$H3_NODE_ROOT"); fi
H3_NODE_ROOT="$(h3_with_progress '输入校验已通过，正在把源码和离线依赖从 AFS 暂存到计算节点' \
    env -u PYTHONPATH -u PYTHONHOME "$H3_BASE_PYTHON" -Bu \
    "$H3_DELIVERY_DIR/scripts/h3_source_stage.py" "${stage_args[@]}")"
export H3_NODE_ROOT
# Bundled wheel files are copied once to node storage.
export H3_WHEELHOUSE="$H3_NODE_ROOT/work/downloads"
printf 'H3_SOURCE_DIR=%s\nH3_NODE_ROOT=%s\nH3_AFS_OUTPUT_DIR=%s\n' \
    "$H3_DELIVERY_DIR" "$H3_NODE_ROOT" "$H3_AFS_OUTPUT_DIR"
source "$H3_NODE_ROOT/source/scripts/h3_submission_common.sh" "$mode"
