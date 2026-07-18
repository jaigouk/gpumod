"""gpumod audio_apps — FastAPI service wrappers for STT/TTS sidecars.

These apps ship in-repo but their runtime deps (kokoro-onnx, onnxruntime,
espeakng_loader) live in a separate operator-managed venv. The gpumod core
pyproject.toml does NOT declare them. See docs/internal/presets.md
"FastAPI audio sidecar apps" section.
"""
