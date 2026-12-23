#!/bin/zsh -f
set -euo pipefail
ROOT="${0:A:h}/.."
OUT="${1:-$ROOT/Shaders/build}"
mkdir -p "$OUT"

xcrun metal -Werror -std=metal4.1 -fno-fast-math -c "$ROOT/Shaders/MuseMetal4Variants.metal" -o "$OUT/Variants.air"
xcrun metallib "$OUT/Variants.air" -o "$OUT/Variants.metallib"
xcrun metal -Werror -std=metal4.1 -fno-fast-math -c "$ROOT/Shaders/MuseBase.metal" -o "$OUT/Muse.air"
xcrun metallib "$OUT/Muse.air" -o "$OUT/Muse.metallib"
rm -f "$OUT/Variants.air" "$OUT/Muse.air"

echo "Built $OUT/Variants.metallib and $OUT/Muse.metallib"
