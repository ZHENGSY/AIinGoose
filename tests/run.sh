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
"$GOOSE" check gguf/gguf.goose || fail "gguf/gguf.goose"

echo "== unit tests =="
"$GOOSE" run tests/tensor_test.goose || fail "tests/tensor_test.goose"
"$GOOSE" run tests/engine_test.goose || fail "tests/engine_test.goose"
"$GOOSE" run tests/facilities_test.goose || fail "tests/facilities_test.goose"

# The GGUF path needs a real checkpoint. Name one with AIGOOSE_MODEL; otherwise
# the tests look in the models volume, then in the cache directory.
MODEL=${AIGOOSE_MODEL:-"/Volumes/aiModel/LLModels/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf"}
if [ ! -f "$MODEL" ]; then
    MODEL="$HOME/.cache/aigoose-models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
fi
if [ -f "$MODEL" ]; then
    echo "== gguf (Qwen2 checkpoint) =="
    "$GOOSE" run tests/gguf_test.goose -- "$MODEL" || fail "tests/gguf_test.goose"
else
    echo "skip gguf tests (no checkpoint; set AIGOOSE_MODEL)"
fi

echo "== example =="
"$GOOSE" run examples/tensor_demo.goose >/dev/null || fail "examples/tensor_demo.goose"
echo "ok   tensor_demo"

echo "== cli =="
"$GOOSE" check cli/main.goose || fail "cli/main.goose"

tmp="${TMPDIR:-/tmp}/aigoose_run.$$"
tmp2="${TMPDIR:-/tmp}/aigoose_run2.$$"
trap 'rm -f "$tmp" "$tmp2"' EXIT

"$GOOSE" run cli/main.goose -- --prompt hi --max-tokens 4 --ids >"$tmp" \
    || fail "cli/main.goose run"
grep -q "tokens   4" "$tmp" || fail "cli/main.goose did not generate 4 tokens"
grep -q "^ids      " "$tmp" || fail "cli/main.goose did not print ids"
echo "ok   cli/main.goose"

# The same model and seeds must repeat, or a run is not reproducible.
"$GOOSE" run cli/main.goose -- --prompt hi --max-tokens 4 --ids >"$tmp2" \
    || fail "cli/main.goose second run"
cmp -s "$tmp" "$tmp2" || fail "cli/main.goose is not deterministic"
echo "ok   cli/main.goose deterministic"

# The TUI is a separate program over the goose-tui package. When that package
# cannot be fetched (offline), the CLI above is still fully tested.
if "$GOOSE" check cli/chat.goose >/dev/null 2>&1; then
    "$GOOSE" run cli/chat.goose -- --keys 'hi\r' --dump >"$tmp" \
        || fail "cli/chat.goose --dump"
    grep -q "you> hi" "$tmp" || fail "cli/chat.goose did not echo the prompt"
    grep -q "bot> " "$tmp" || fail "cli/chat.goose did not show a reply"
    echo "ok   cli/chat.goose --dump"
else
    echo "skip cli/chat.goose (goose-tui is not available)"
fi

echo "== C host / FFI =="
GOOSE="$GOOSE" sh tests/ffi_test.sh || fail "tests/ffi_test.sh"
