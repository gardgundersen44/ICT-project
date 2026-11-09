#!/usr/bin/env bash
# Build a patched pyrfr 0.9.0 wheel for Python 3.11 into vendor/.
# PyPI ships pyrfr wheels only up to Python 3.10, so on 3.11 it is compiled
# from source. Its bundled rapidjson (include/cereal/external/rapidjson/
# document.h:319) has an ill-formed, never-used assignment operator that
# GCC >= 14 rejects; replacing it with `= delete` changes nothing at runtime.
# Usage (from the project root): bash scripts/build_pyrfr.sh
set -euo pipefail

VERSION=0.9.0
ROOT="$(pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

curl -sSL -o "$WORK/pyrfr-$VERSION.tar.gz" \
  "https://files.pythonhosted.org/packages/source/p/pyrfr/pyrfr-$VERSION.tar.gz"
tar -xzf "$WORK/pyrfr-$VERSION.tar.gz" -C "$WORK"

HEADER="$WORK/pyrfr-$VERSION/include/cereal/external/rapidjson/document.h"
OLD='    GenericStringRef& operator=(const GenericStringRef& rhs) { s = rhs.s; length = rhs.length; }'
if [[ "$(sed -n 319p "$HEADER")" != "$OLD" ]]; then
  echo "Unexpected content at $HEADER:319; not patching." >&2
  exit 1
fi
sed -i '319s/.*/    GenericStringRef\& operator=(const GenericStringRef\& rhs) = delete;/' "$HEADER"

mkdir -p "$ROOT/vendor"
PATH="$ROOT/.venv/bin:$PATH" uv build --wheel -p 3.11 \
  --out-dir "$ROOT/vendor" "$WORK/pyrfr-$VERSION"

echo "Built:"; ls "$ROOT"/vendor/pyrfr-$VERSION-*.whl
