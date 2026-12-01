#!/usr/bin/env bash
# Run inside the selected Python environment. Platform Torch must already work.
set -euo pipefail
umask 007
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHON="${H3_PYTHON:-$(command -v python3)}"
export DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
# The DTK nvcc wrapper resolves its device compiler from ROCM_PATH.
export ROCM_PATH="${ROCM_PATH:-$DTK_ROOT}"
export HIP_PATH="${HIP_PATH:-$DTK_ROOT/hip}"
export HYGON_CUDA_HOME="${HYGON_CUDA_HOME:-$DTK_ROOT/cuda/cuda}"
export HYGON_ARCH="${HYGON_ARCH:-gfx936}"
export INFINI_ROOT="${INFINI_ROOT:-$REPO_ROOT/.h3-install}"
export PATH="$HYGON_CUDA_HOME/bin:$DTK_ROOT/bin:$PATH"
export OMP_NUM_THREADS="${BUILD_PYTHON_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${BUILD_PYTHON_THREADS:-1}"
export MKL_NUM_THREADS="${BUILD_PYTHON_THREADS:-1}"
printf '[environment] Reading Python and platform Torch build settings\n'
if [ -n "${BUILD_SETTINGS_FILE:-}" ]; then
    PYTHON_BUILD_SETTINGS="$(cat -- "$BUILD_SETTINGS_FILE")"
else
    settings_receipt="${H3_CONFIG_CACHE:-$REPO_ROOT/.h3-build-config}/python-build-settings.json"
    PYTHON_BUILD_SETTINGS="$("${BUILD_SETTINGS_PYTHON:-$PYTHON}" "$REPO_ROOT/scripts/h3_build_settings.py" --receipt "$settings_receipt")"
fi
mapfile -t PYTHON_BUILD_VALUES <<< "$PYTHON_BUILD_SETTINGS"
test "${#PYTHON_BUILD_VALUES[@]}" -eq 6
export PYTHON_INCLUDE
PYTHON_INCLUDE="${H3_PYTHON_SDK_INCLUDE:-}"
if [[ -z "$PYTHON_INCLUDE" ]]; then
    PYTHON_INCLUDE="$("$PYTHON" "$REPO_ROOT/scripts/h3_python_sdk.py" \
        "${H3_CONFIG_CACHE:-$REPO_ROOT/.h3-build-config}/python-sdk-cp311")"
fi
test -r "$PYTHON_INCLUDE/Python.h"
test -r "$PYTHON_INCLUDE/pyconfig.h"
printf 'CPython headers %s\n' "$PYTHON_INCLUDE"
export PYBIND11_INCLUDE="${PYTHON_BUILD_VALUES[1]}"
export INFINILM_PYTHON_INCLUDE="$PYTHON_INCLUDE"
export INFINILM_PYBIND11_INCLUDE="$PYBIND11_INCLUDE"
export INFINILM_CXX11_ABI="${PYTHON_BUILD_VALUES[2]}"
# Use the public headers of the Core checkout we just built. Reinstalling
# unchanged libraries must not make installed header copies compiler inputs.
export INFINILM_INFINICORE_INCLUDE="$REPO_ROOT/InfiniCore/include"
# Keep the complete H3 DiT and Qwen3-VL encoder; omit unrelated registrars.
export INFINILM_H3_ONLY="${INFINILM_H3_ONLY:-1}"
test -s "$INFINILM_INFINICORE_INCLUDE/infinicore.hpp"
test -s "$INFINILM_INFINICORE_INCLUDE/infiniop.h"
TORCH_LIB="${PYTHON_BUILD_VALUES[3]}"
export INFINICORE_TORCH_DIR="$(dirname -- "$TORCH_LIB")"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$TORCH_LIB:$DTK_ROOT/lib:$DTK_ROOT/lib64:$HYGON_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
requested_jobs="${BUILD_JOBS:-120}"
if [[ ! "$requested_jobs" =~ ^[1-9][0-9]*$ ]]; then
    printf 'BUILD_JOBS must be a positive integer\n' >&2
    exit 64
fi
JOBS="$requested_jobs"
CORE_JOBS="$requested_jobs"
process_limit="$(ulimit -u)"
if [[ "$process_limit" =~ ^[0-9]+$ ]]; then
    # Host jobs can spawn a worker and assembler. DTK device jobs also
    # create driver threads for the host and device stages.
    host_jobs=$(( (process_limit - 24) / 3 ))
    device_jobs=$(( (process_limit - 24) / 7 ))
    (( host_jobs > 0 )) || host_jobs=1
    (( device_jobs > 0 )) || device_jobs=1
    (( JOBS <= host_jobs )) || JOBS="$host_jobs"
    (( CORE_JOBS <= device_jobs )) || CORE_JOBS="$device_jobs"
fi
printf 'H3_BUILD_PARALLELISM requested=%s core=%s lm=%s process_limit=%s\n' \
    "$requested_jobs" "$CORE_JOBS" "$JOBS" "$process_limit"
XMAKE_DIAGNOSTICS=()
if [ "${BUILD_VERBOSE:-0}" = 1 ]; then
    XMAKE_DIAGNOSTICS=(-vD)
fi
# Both DTK clang++ and the nvcc driver build against the platform libstdc++.
if [[ -r /usr/include/c++/11/cstddef &&
      -r /usr/include/x86_64-linux-gnu/c++/11/bits/c++config.h ]]; then
    export CPLUS_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
export H3_DTK_NVCC="$HYGON_CUDA_HOME/bin/nvcc"
export H3_DTK_NVCC_WRAPPER="$REPO_ROOT/scripts/h3_dtk_nvcc.sh"
test -x "$H3_DTK_NVCC"
test -x "$H3_DTK_NVCC_WRAPPER"
affinity="$(LC_ALL=C taskset -pc "$$")"
export H3_DTK_CPUSET="${affinity##*: }"
command -v xmake
printf 'Torch %s HIP %s ABI %s\n' "${PYTHON_BUILD_VALUES[4]}" "${PYTHON_BUILD_VALUES[5]}" "$INFINILM_CXX11_ABI"
configure_component() {
    component="$1"
    shift
    if [ "${BUILD_SKIP_CONFIGURE:-0}" = 1 ]; then
        printf '[configure] explicit skip %s\n' "$component"
        return
    fi
    key=""
    marker=""
    if [ -n "${H3_CONFIG_CACHE:-}" ]; then
        mkdir -p "$H3_CONFIG_CACHE"
        key="$("$PYTHON" "$REPO_ROOT/scripts/h3_bootstrap.py" config-key "$component")"
        marker="$H3_CONFIG_CACHE/$component.json"
        if [ -f "$marker" ] && [ "$(cat "$marker")" = "$key" ] \
            && [ -s .xmake/linux/x86_64/xmake.conf ]; then
            printf '[configure] unchanged %s; reuse existing xmake configuration\n' "$component"
            return
        fi
    fi
    xmake f "$@"
    if [ -n "$marker" ]; then
        printf '%s\n' "$key" > "$marker.partial"
        mv -f "$marker.partial" "$marker"
    fi
}
install_component() {
    component="$1"
    shift
    receipt="${H3_CONFIG_CACHE:-$REPO_ROOT/.h3-build-config}/install-$component.json"
    cache_args=(--source "$REPO_ROOT" --install "$INFINI_ROOT" --component "$component" --receipt "$receipt")
    if "$PYTHON" "$REPO_ROOT/scripts/h3_install_cache.py" check "${cache_args[@]}"; then
        return
    fi
    xmake install -y "$@"
    "$PYTHON" "$REPO_ROOT/scripts/h3_install_cache.py" record "${cache_args[@]}"
}
printf '[1/5] Generate and build InfiniCore (ATen on, CCL on, NineToothed AOT)\n'
cd "$REPO_ROOT/InfiniCore"
export PYTHONPATH="$REPO_ROOT/InfiniCore/src:$REPO_ROOT/InfiniCore/python:$REPO_ROOT/ninetoothed/src:${PYTHONPATH:-}"
# Generated C/C++ is part of the submission artifact and must exist before the
# xmake configure cache is evaluated. A failed generator stops the build.
"$PYTHON" -u "$REPO_ROOT/scripts/build_h3_ninetoothed.py"
"$PYTHON" -u "$REPO_ROOT/scripts/build_h3_ninetoothed.py" --verify-complete
configure_component InfiniCore "${XMAKE_DIAGNOSTICS[@]}" -y -m release --ccache=n --hygon-dcu=y --hygon-arch="$HYGON_ARCH" --cuda="$HYGON_CUDA_HOME" --aten=y --ccl=y --ninetoothed=n --h3-ninetoothed=y --omp=n --cxxflags="-D_GLIBCXX_USE_CXX11_ABI=$INFINILM_CXX11_ABI"
printf '[2/5] Build and install InfiniCore\n'
# Group selection evaluates the dependency graph once per action, rather
# than restarting xmake separately for each of these five public targets.
xmake build "${XMAKE_DIAGNOSTICS[@]}" -y -j "$CORE_JOBS" --group=h3-submission
install_component InfiniCore --group=h3-submission
test -s "$INFINI_ROOT/include/infiniop.h"
printf '[3/5] Build and install InfiniLM\n'
cd "$REPO_ROOT/InfiniLM"
configure_component InfiniLM "${XMAKE_DIAGNOSTICS[@]}" -y -m release --ccache=n --cxx11-abi="$INFINILM_CXX11_ABI"
xmake build "${XMAKE_DIAGNOSTICS[@]}" -y -j "$JOBS" _infinilm
install_component InfiniLM _infinilm
printf '[4/5] Register source packages\n'
export PYTHONPATH="$REPO_ROOT/InfiniCore/python:$REPO_ROOT/InfiniLM/python:$REPO_ROOT/ninetoothed/src:${PYTHONPATH:-}"
if [ "${BUILD_IMPORT_CHECK:-1}" = 1 ]; then
"$PYTHON" - <<'PY'
import infinicore, infinilm
from infinicore.nn.functional import snake_beta_ninetoothed
print("INFINICORE",infinicore.__file__)
print("INFINILM",infinilm.__file__)
print("SNAKE_BETA",snake_beta_ninetoothed)
PY
else
    printf '[imports] validated by the following build origin audit\n'
fi
printf '[5/5] BUILD_COMPLETE\n'
