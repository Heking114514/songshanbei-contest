#!/usr/bin/env bash
set -euo pipefail

# DTK can start its own compiler/linker workers under xmake -j120.
# Choose from the inherited affinity, including noncontiguous cpusets.
allowed="${H3_DTK_CPUSET:-}"
if [[ -z "$allowed" ]]; then
    affinity="$(LC_ALL=C taskset -pc "$$")"
    allowed="${affinity##*: }"
fi
: "${allowed:?Cannot read the compiler CPU affinity}"
IFS=, read -r -a ranges <<< "$allowed"
cpus=()
for range in "${ranges[@]}"; do
    first="${range%-*}"
    last="${range##*-}"
    for ((cpu = first; cpu <= last; cpu++)); do
        cpus+=("$cpu")
    done
done
cpu="${cpus[BASHPID % ${#cpus[@]}]}"
exec taskset -c "$cpu" "${H3_DTK_NVCC:?Set the DTK nvcc path}" -flto-jobs=1 "$@"
