#!/usr/bin/env bash
# Installs the .NET 11 SDK if needed, packs the local LiteRT port, builds and tests the LiteRT-LM port.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=$HOME/.dotnet:$PATH DOTNET_CLI_TELEMETRY_OPTOUT=1
if ! dotnet --list-sdks 2>/dev/null | grep -q '^11\.'; then
  curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 11.0 --quality preview --install-dir "$HOME/.dotnet"
fi
if [ "${SKIP_LITERT_PACK:-0}" != 1 ] || ! ls "$HERE"/artifacts/packages/LiteRT.Runtime.*.nupkg >/dev/null 2>&1; then
  "$HERE/pack-litert.sh"
fi
cd "$HERE"
# Floating 0.1.0-* versions are only re-resolved by a forced restore (a no-op restore keeps the old package).
dotnet restore --force LiteRT.LM.slnx
dotnet build -c Release --no-restore LiteRT.LM.slnx
dotnet test -c Release tests/LiteRT.LM.Tests --no-build
