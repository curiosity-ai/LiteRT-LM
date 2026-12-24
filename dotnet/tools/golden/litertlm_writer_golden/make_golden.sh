#!/bin/bash
# Runs upstream's LitertlmWriter (schema/core/litertlm_writer.cc, unmodified) on the cases of harness.cc and records
# the size and SHA-256 of every file it writes in dotnet/tests/golden/litertlm_writer/writer_golden.json.
# absl and LiteRT-LM's ScopedFile are replaced by the small shims in shim/ (only the parts the writer uses).
# Needs g++, flatc and the flatbuffers headers of the same version as flatc (e.g. a checkout of
# https://github.com/google/flatbuffers at the matching tag): FLATBUFFERS_INCLUDE=<checkout>/include.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
: "${FLATBUFFERS_INCLUDE:?set FLATBUFFERS_INCLUDE to the flatbuffers include directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/schema/core" "$work/out"
flatc --cpp -o "$work/schema/core" "$root/schema/core/litertlm_header_schema.fbs"
cp "$root/schema/core/litertlm_header.h" "$root/schema/core/litertlm_writer.h" "$work/schema/core/"
g++ -std=c++17 -O1 -I"$here/shim" -I"$work" -I"$FLATBUFFERS_INCLUDE" -o "$work/harness" "$here/harness.cc" \
  "$root/schema/core/litertlm_writer.cc"
"$work/harness" "$work/out"
python3 - "$work/out" "$root/dotnet/tests/golden/litertlm_writer/writer_golden.json" <<'PY'
import hashlib, json, os, sys
out, dst = sys.argv[1], sys.argv[2]
cases = {}
for name in sorted(os.listdir(out)):
    data = open(os.path.join(out, name), "rb").read()
    cases[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "header_hex": data[:min(len(data), 16384)].rstrip(b"\0").hex()}
os.makedirs(os.path.dirname(dst), exist_ok=True)
json.dump(cases, open(dst, "w"), indent=1)
print(dst, len(cases), "cases")
PY
