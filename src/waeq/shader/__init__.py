"""The equations as compute shaders: a .waeq archive decoded and run on a GPU, with no Python
in the loop between one token and the next.

The GLSL is in ``shader/glsl`` and its host in ``shader/host``; ``waeq.shader.build`` compiles
both. ``decode`` evaluates the page equations into float16 weights that are the Python
decoders' to the bit.
"""
from waeq.shader.build import SHADERS, build

__all__ = ["SHADERS", "build"]
