#!/bin/sh
# What the Godot project takes from waeq: the built SPIR-V of every shader, and the curve axis.
# Run from anywhere:    sh examples/godot/build.sh
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
PYTHONPATH="$root/src" python3 -c "import sys; from waeq.shader.export import export_godot; print('\n'.join(export_godot(sys.argv[1])))" "$here/waeq/generated"
