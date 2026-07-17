#!/usr/bin/env bash
set -euo pipefail
SRC="$HOME/bin/src/whisper.cpp"
if [ ! -d "$SRC" ]; then
  git clone --depth 1 https://github.com/ggml-org/whisper.cpp "$SRC"
fi
cd "$SRC"
echo "=== whisper.cpp commit ==="
git log --oneline -1
cmake -B build -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=ON 2>&1
cmake --build build --config Release -j 4 2>&1
echo "=== BUILD DONE ==="
ls -la build/bin/ 2>&1 | grep -E "whisper-cli|main|whisper-bench" || ls -la build/bin/
