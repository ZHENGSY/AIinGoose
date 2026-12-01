#!/bin/sh
# tests/run.sh -- everything, in the order that fails fastest.
#
#   sh tests/run.sh
#
# GOOSE may name a compiler that is not on PATH (CI puts it there).

set -eu
cd "$(dirname "$0")/.."

GOOSE=${GOOSE:-goose}

fail() { echo "FAIL  $*"; exit 1; }

echo "== typecheck =="
"$GOOSE" check tensor/tensor.goose || fail "tensor/tensor.goose"
"$GOOSE" check engine/engine.goose || fail "engine/engine.goose"
"$GOOSE" check facilities/facilities.goose || fail "facilities/facilities.goose"

echo "== unit tests =="
"$GOOSE" run tests/tensor_test.goose || fail "tests/tensor_test.goose"
"$GOOSE" run tests/engine_test.goose || fail "tests/engine_test.goose"
"$GOOSE" run tests/facilities_test.goose || fail "tests/facilities_test.goose"

echo "== example =="
"$GOOSE" run examples/tensor_demo.goose >/dev/null || fail "examples/tensor_demo.goose"
echo "ok   tensor_demo"

echo "== C host / FFI =="
GOOSE="$GOOSE" sh tests/ffi_test.sh || fail "tests/ffi_test.sh"
