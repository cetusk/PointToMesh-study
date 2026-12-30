#!/usr/bin/env bash
# Stages a self-contained static GitHub Pages site at _site/ (ready for gh-pages push).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SITE="${1:-$ROOT/_site}"
rm -rf "$SITE"
mkdir -p "$SITE/wasm" "$SITE/presets" "$SITE/paper" "$SITE/media"

cp "$ROOT/web/index.html" "$ROOT/web/mobile.html" "$ROOT/web/papers.html" "$ROOT/web/worker.js" "$ROOT/web/walkthrough.html" "$ROOT/web/manifest.webmanifest" "$SITE/"
cp "$ROOT/paper/p2m"*.pdf "$SITE/paper/"
cp "$ROOT/docs/p2m_algorithm_walkthrough.mp4" "$ROOT/docs/p2m_algorithm_walkthrough_poster.jpg" "$SITE/media/" 2>/dev/null || true

if [ -f "$ROOT/web/wasm/p2m_wasm.js" ] && [ -f "$ROOT/web/wasm/p2m_wasm.wasm" ]; then
  cp "$ROOT/web/wasm/p2m_wasm.js" "$ROOT/web/wasm/p2m_wasm.wasm" "$SITE/wasm/"
else
  bash "$ROOT/wasm/build_wasm.sh" "$SITE/wasm"
fi

python3 "$ROOT/demo/generate_presets.py"
cp "$ROOT/demo/presets/"*.ply "$SITE/presets/"
cp "$ROOT/demo/presets/"*.las "$SITE/presets/" 2>/dev/null || true
cp "$ROOT/demo/presets/"*.bin "$SITE/presets/" 2>/dev/null || true
touch "$SITE/.nojekyll"
echo "Staged GitHub Pages site at $SITE"
ls -lh "$SITE" "$SITE/wasm" "$SITE/presets" "$SITE/paper"
