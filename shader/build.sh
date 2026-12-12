#!/usr/bin/env sh
# Builds the shaders and their host: SPIR-V from the GLSL, the library from the C. Both go to
# shader/build, and are built again when a source is newer than what it built.
set -eu
cd "$(dirname "$0")/.."
PYTHONPATH=src python3 -c "from waeq.shader.build import build; print(build())"
