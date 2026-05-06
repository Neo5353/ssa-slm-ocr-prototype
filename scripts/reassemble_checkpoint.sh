#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")/../artifacts/ocr_slm_v6_switch" && pwd)"
OUT="$DIR/best.pt"

cat "$DIR"/best.pt.part-* > "$OUT"
echo "Reassembled $OUT"
