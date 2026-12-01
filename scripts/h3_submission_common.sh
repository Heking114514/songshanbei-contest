#!/usr/bin/env bash
# Internal worker for run_submission.sh.
set -euo pipefail
umask 007
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf 'Use the README launch command\n' >&2
    exit 64
fi
mode="${1:?native or check}"
case "$mode" in native|check) ;; *) exit 64;; esac
TOOLS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export H3_SOURCE_ROOT="$(cd "$TOOLS/.." && pwd)"
export H3_REPRO_WORK="$H3_NODE_ROOT/work"
export BUILD_JOBS="${BUILD_JOBS:-120}"
IFS=, read -r -a gpu_ordinals <<< "$H3_RUN_GPUS"
export H3_EXPECTED_GPUS="${#gpu_ordinals[@]}" H3_FORBID_JIT_COMPILATION=0 H3_GPU_CHECK_MODE=inventory
# Initialize Hygon BLAS during weight loading and DNN on first use.
export H3_STARTUP_DEFER_BLAS=1 H3_STARTUP_DEFER_DNN=1
export H3_LOG_ATTENTION_DISPATCH=1
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0
if [ -n "${H3_SHORT_SMOKE:-}" ] && [ "$H3_SHORT_SMOKE" != 0 ]; then
    printf 'Formal submission refuses H3_SHORT_SMOKE\n' >&2; exit 64
fi
if [ -n "${H3_INFINILM_VIDEO:-}" ] || [ -n "${H3_REFERENCE_VIDEO:-}" ]; then
    printf 'Unset provided video variables. The submission generates its own result and selects the matching bundled reference.\n' >&2; exit 64
fi
unset H3_SHORT_SMOKE H3_REFERENCE_MAX_HEADS H3_COMPARE_BF16_MATH OUTPUT_DIR
run_id="$(date -u +%Y%m%dT%H%M%SZ)-$$"
export H3_RUN_DIR="$H3_NODE_ROOT/runs/$mode-$run_id"
mkdir -p "$H3_RUN_DIR"
export H3_SUBMISSION_MODE="$mode"
export H3_SUBMISSION_INVOCATION="$H3_RUN_DIR/invocation.json"
export OUTPUT_DIR="$H3_RUN_DIR/compare"
export H3_NATIVE_VIDEO="$H3_RUN_DIR/result.mp4"
if [ "$mode" = check ]; then
    export H3_REFERENCE_VIDEO="$H3_DELIVERY_DIR/reference/reference_fl2va.mp4"
fi
h3_with_progress '正在检查 AFS 结果路径并预留输出空间' \
    env -u PYTHONPATH -u PYTHONHOME "$H3_BASE_PYTHON" -u "$TOOLS/h3_delivery.py" reserve --run "$H3_RUN_DIR"
worker() (
    set -euo pipefail
    heartbeat() {
        tick=""
        trap 'if [ -n "$tick" ]; then kill "$tick" 2>/dev/null || true; fi; exit 0' TERM INT
        while :; do
            sleep 30 & tick=$!
            wait "$tick" || exit 0
            tick=""
            printf '[%s] H3_FORMAL_HEARTBEAT mode=%s run=%s\n' "$(date -u +%FT%TZ)" "$mode" "$H3_RUN_DIR"
        done
    }
    heartbeat & heart=$!
    trap 'kill "$heart" 2>/dev/null || true; wait "$heart" 2>/dev/null || true' EXIT
    printf '[%s] H3_FORMAL_BEGIN mode=%s jobs=%s\n' "$(date -u +%FT%TZ)" "$mode" "$BUILD_JOBS"
    unset PYTHONPATH PYTHONHOME VIRTUAL_ENV XMAKE_PROGRAM_DIR
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export XMAKE_GLOBALDIR="$H3_REPRO_WORK/xmake-global"
    printf '[%s] H3_PHASE_BEGIN prepare jobs=%s\n' "$(date -u +%FT%TZ)" "$BUILD_JOBS"
    "$H3_BASE_PYTHON" -u "$TOOLS/h3_bootstrap.py" prepare --work "$H3_REPRO_WORK"
    source "$TOOLS/h3_repro_env.sh"
    printf '[%s] H3_PHASE_BEGIN build jobs=%s\n' "$(date -u +%FT%TZ)" "$BUILD_JOBS"
    export BUILD_SKIP_CONFIGURE=0 BUILD_VERBOSE=1 BUILD_IMPORT_CHECK=0
    bash --noprofile --norc "$TOOLS/build_hygon.sh"
    python -u "$TOOLS/h3_bootstrap.py" audit --work "$H3_REPRO_WORK" --output "$H3_RUN_DIR/origins.json"
    export CC="$H3_JIT_CC"
    while IFS= read -r variable; do unset "$variable"; done < <(env | sed -n 's/^\(H3_EXPERIMENT_[A-Za-z0-9_]*\)=.*/\1/p')
    unset H3_FLASH_LIBRARY H3_ATTENTION_BUNDLE_DIR
    # Formal model compute is selected by compiled NineToothed capability and
    # explicit shape checks, not by mutable environment switches.
    python -u "$TOOLS/h3_submission_record.py" begin
    export H3_COMPARE_BF16_MATH=0
    # Full native generation exactly once. First-use JIT is part of inference.
    H3_PREFLIGHT_OUTPUT="$H3_RUN_DIR/preflight.json" \
    python -u "$H3_SOURCE_ROOT/InfiniLM/examples/minimax_h3.py" fl2va \
        --model-path "$MODEL_PATH" --first-frame "$FIRST_FRAME" \
        --gpus "$H3_RUN_GPUS" "${generation_args[@]}" \
        --output "$H3_NATIVE_VIDEO" 2>&1 | tee "$H3_RUN_DIR/generation.log"
    python -u "$TOOLS/h3_submission_record.py" native-check
    if [ "$mode" = check ]; then
        printf '[%s] H3_PHASE_BEGIN compare\n' "$(date -u +%FT%TZ)"
        mkdir "$OUTPUT_DIR"
        python -u "$TOOLS/h3_preflight.py" --source-root "$H3_SOURCE_ROOT" \
            --model-path "$MODEL_PATH" --first-frame "$FIRST_FRAME" \
            --output "$OUTPUT_DIR/preflight.json" 2>&1 | tee "$OUTPUT_DIR/preflight.log"
        # Pass both videos so the official comparator only scores this result.
        python -u "$H3_SOURCE_ROOT/InfiniLM/examples/minimax_h3_compare.py" \
            --tasks fl2va --model-path "$MODEL_PATH" --first-frame "$FIRST_FRAME" \
            --infinilm-fl2va-video "$H3_NATIVE_VIDEO" \
            --reference-fl2va-video "$H3_REFERENCE_VIDEO" \
            --output-dir "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/compare.log"
        python -u "$TOOLS/h3_submission_record.py" check
    fi
)
set +e
worker 2>&1 | tee "$H3_RUN_DIR/workflow.log"
codes=("${PIPESTATUS[@]}")
set -e
rc="${codes[0]}"
if [ "$rc" -eq 0 ] && [ "${codes[1]}" -ne 0 ]; then rc="${codes[1]}"; fi
# Stdlib receipt also covers prepare/build failures. Save bounded failure evidence.
set +e
env -u PYTHONPATH -u PYTHONHOME "$H3_BASE_PYTHON" -u "$TOOLS/h3_submission_record.py" status --rc "$rc"
status_rc=$?
if [ "$rc" -eq 0 ] && [ "$status_rc" -ne 0 ]; then rc="$status_rc"; fi
h3_with_progress '正在把本次运行产物保存到 AFS' \
    env -u PYTHONPATH -u PYTHONHOME "$H3_BASE_PYTHON" -u "$TOOLS/h3_delivery.py" persist --run "$H3_RUN_DIR" --rc "$rc"
save_rc=$?
set -e
printf '[%s] H3_FORMAL_END mode=%s pipeline_rc=%s save_rc=%s node=%s afs=%s\n' \
    "$(date -u +%FT%TZ)" "$mode" "$rc" "$save_rc" "$H3_RUN_DIR" "$H3_AFS_OUTPUT_DIR"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$save_rc"
