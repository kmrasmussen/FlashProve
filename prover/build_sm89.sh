#!/usr/bin/env bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
#
# Wrapper around prover/build.sh for Ada Lovelace (sm_89: NVIDIA L4, RTX 4090, L40S).
# Compiles with -gencode arch=compute_89,code=[sm_89,compute_89] and -DFP_COMPACT_SMEM_96K
# without modifying prover/build.sh or the default Hopper (sm_90a) build.
#
# Proof bytes, commitment IDs, and verifier behavior are 100% bit-for-bit identical to sm_90a.
# See prover/docs/sm89-portability.md for the full SMEM budget and kernel audit.
#
# Usage:
#   ./build_sm89.sh [target] [args...]
#
# Defaults:
#   target : tests (builds cp_prove, cp_commit, and make_model)
#   OUT    : build-sm89 (override with OUT=<dir>)
#
# Examples:
#   ./build_sm89.sh                       # builds tests (cp_prove, cp_commit, make_model)
#   ./build_sm89.sh cp_prove              # builds test-enabled cp_prove only
#   ./build_sm89.sh cp_commit             # builds test-enabled cp_commit only
#   OUT=build ./build_sm89.sh tests       # install into prover/build/ instead of prover/build-sm89/

set -euo pipefail
unset CDPATH

PROVER_DIR=$(cd "$(dirname "$0")" && pwd -P)

for word in "$@"; do
  if [[ $word == -h || $word == --help ]]; then
    cat <<'EOF'
usage: ./build_sm89.sh [tests|cp_prove|cp_commit|make_model|compiler_sample|<build.sh target>] [args...]

Builds FlashProve GPU binaries for Ada Lovelace (sm_89 / compute_89) with
-DFP_COMPACT_SMEM_96K (<= 96 KiB dynamic SMEM ceiling, 24 GiB VRAM profile).

Default target: tests (builds cp_prove, cp_commit, and make_model)
Default OUT:    build-sm89 (relative to prover/)

See prover/docs/sm89-portability.md for details.
EOF
    exit 0
  fi
done

if [ $# -eq 0 ]; then
  set -- tests
fi

export OUT="${OUT:-build-sm89}"

TMP_BUILD_SH=$(mktemp "${TMPDIR:-/tmp}/flashprove_build_sm89.XXXXXX.sh")
cleanup() {
  rm -f -- "$TMP_BUILD_SH"
}
trap cleanup EXIT

# Generate an ephemeral sm_89 copy of build.sh outside prover/ so prover/ stays clean
# and prover/build.sh remains 100% untouched for default H100 (sm_90a) builds.
sed \
  -e "s|if \[ -z \"\$sourced\" \]; then cd \"\$(dirname \"\$0\")\"; fi|if [ -z \"\$sourced\" ]; then cd \"$PROVER_DIR\"; fi|" \
  -e 's|-arch=sm_90a|-gencode arch=compute_89,code=[sm_89,compute_89] -DFP_COMPACT_SMEM_96K|g' \
  -e "s|\\./build\\.sh --dw|\"$TMP_BUILD_SH\" --dw|g" \
  "$PROVER_DIR/build.sh" >"$TMP_BUILD_SH"

chmod +x "$TMP_BUILD_SH"
exec bash "$TMP_BUILD_SH" "$@"
