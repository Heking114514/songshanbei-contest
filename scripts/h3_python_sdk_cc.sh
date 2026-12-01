#!/usr/bin/env bash
set -euo pipefail
exec "${H3_JIT_HOST_CC:-/usr/bin/cc}" -I"${H3_PYTHON_SDK_INCLUDE:?Bundled CPython headers unavailable}" "$@"
