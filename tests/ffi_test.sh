#!/bin/sh
# tests/ffi_test.sh -- build the tensor package into C and drive it from a C
# host, proving the exported kernel API works with zero-copy slices.
#
#   sh tests/ffi_test.sh
#
# GOOSE may name a compiler that is not on PATH (CI puts it there).

set -eu
cd "$(dirname "$0")/.."

GOOSE=${GOOSE:-goose}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

"$GOOSE" --standalone -o "$tmp/ffi.c" --header "$tmp/ffi.h" tests/ffi_host.goose
cc -O2 -I"$tmp" "$tmp/ffi.c" tests/ffi_main.c -o "$tmp/ffi_test" -lm -pthread
"$tmp/ffi_test"
