#!/usr/bin/env bash
# Packs the C# LiteRT port (not published to NuGet yet) into artifacts/packages.
# LITERT_DOTNET points at its dotnet/ folder; default: a LiteRT checkout next to this repository.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LITERT_DOTNET=${LITERT_DOTNET:-$HERE/../../LiteRT/dotnet}
if [ ! -f "$LITERT_DOTNET/LiteRT.slnx" ]; then
  echo "LiteRT .NET sources not found at $LITERT_DOTNET (clone curiosity-ai/LiteRT next to this repository or set LITERT_DOTNET)" >&2
  exit 1
fi
VERSION=0.1.0-local.$(date -u +%Y%m%d%H%M%S)
mkdir -p "$HERE/artifacts/packages"
dotnet pack -c Release "$LITERT_DOTNET/LiteRT.slnx" -p:Version="$VERSION" -o "$HERE/artifacts/packages" -v quiet -nologo
echo "LiteRT $VERSION packed into $HERE/artifacts/packages"
