"""The shaders by name, and building them.

The GLSL is in ``shader/glsl``: one Vulkan compute shader to a file. A shader includes
``waeq_float.glsl`` and nothing else, which holds what several of them need of floating point,
but the two that read a matrix's pages, with ``PAGES`` defined, include ``waeq_pages.glsl`` too;
``source_text`` writes those includes into a shader's text, which is how ``glslc`` and an engine
that compiles at run time both get the same shader. SPIR-V and the host's library are built
into ``shader/build`` by ``shader/build.sh`` or on first use, and again when a source, an
include, or this file is newer than what it built.

On Windows the host is a DLL that MSVC's ``cl`` builds, in the environment of a developer prompt
or in the one ``vcvars64.bat`` makes, found through vswhere; and ``glslc``, Vulkan's headers and
its import library are the Vulkan SDK's, by ``VULKAN_SDK``, where they are not on the path.

The push constants a shader takes are not listed here: they are read from its SPIR-V
(``waeq.shader.spirv``), and a dispatch is packed against them by name.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[3]
SHADER_DIR = Path(os.environ.get("WAEQ_SHADER_DIR") or CHECKOUT / "shader")
GLSL_DIR = SHADER_DIR / "glsl"
BUILD_DIR = SHADER_DIR / "build"
HOST_SOURCE = SHADER_DIR / "host" / "waeq_vk.c"
HOST_SOURCES = (HOST_SOURCE, SHADER_DIR / "host" / "waeq_vk.h", Path(__file__).resolve())

WINDOWS = sys.platform == "win32"

# glslc is run without its optimizer on purpose: -O strips the names of the push block's
# members, and a dispatch is packed against those names. The driver optimizes the SPIR-V when it
# builds the pipeline, so nothing is lost at run time.
GLSLC_FLAGS = ("-O0",)

# What the kernels that read a matrix's pages share, included by the shaders that define PAGES.
PAGES_HELPERS = "waeq_pages.glsl"

_INCLUDE = re.compile(r'^[ \t]*#include[ \t]+"([^"]+)"', re.MULTILINE)


@dataclass(frozen=True)
class Shader:
    source: str
    defines: tuple[str, ...] = ()


SHADERS: dict[str, Shader] = {
    # the page equations: a tensor's pages to its weights, in float16
    "decode_entropy_levels": Shader("decode_entropy_levels.comp"),
    "decode_spline_quantile": Shader("decode_spline_quantile.comp"),
    # the levels alone of pages whose knots come from records, a thread a page: what the
    # residencies `pages` and `stream` have made where the kernel above gives a page a workgroup
    "levels_spline_record": Shader("levels_spline_record.comp"),
    "decode_quantile_curve": Shader("decode_quantile_curve.comp"),
    "decode_passthrough": Shader("decode_passthrough.comp"),
    # the division and the float16 conversions of the device and of waeq_float.glsl, for tests
    "conversions": Shader("conversions.comp"),
    "division": Shader("division.comp"),
    # the model: a Llama-family decoder layer (RMSNorm, rotary attention with grouped queries,
    # a gated MLP), a layer of experts, and a linear-attention layer: one recorded batch to a step
    "embed": Shader("embed.comp"),
    "embed_pages": Shader("embed.comp", defines=("PAGES",)),  # the embedding read from its pages
    "slice": Shader("slice.comp"),
    "linear": Shader("linear.comp"),
    "linear16": Shader("linear.comp", defines=("M_TILE=16",)),
    # the same two over a matrix's pages, the residency `pages` of waeq.shader.model
    "linear_pages": Shader("linear.comp", defines=("PAGES",)),
    "linear16_pages": Shader("linear.comp", defines=("PAGES", "M_TILE=16")),
    # a token's kernel over pages of four bits a coordinate and 512 weights a page, built for them:
    # the width and the size constants of the shader, and a lane's eight coordinates one word. The
    # model gives it a tensor's pages only where they are of that width and that size
    "linear_pages4": Shader("linear.comp", defines=("PAGES", "P_BITS=4", "P_SHIFT=9")),
    "rmsnorm": Shader("rmsnorm.comp"),
    "rope": Shader("rope.comp"),
    "attention": Shader("attention.comp"),
    # the sparse attention of a GLM-5.3-Flash layer: the indexer's keys under their LayerNorm,
    # the pooled keys of its compression groups, its scores and the selection they pick, the
    # attention over what was picked, and the count of cached positions those read (waeq.shader.glm5_sparse)
    "dsa_norm": Shader("dsa_norm.comp"),
    "dsa_pool": Shader("dsa_pool.comp"),
    "dsa_score": Shader("dsa_score.comp"),
    "dsa_select": Shader("dsa_select.comp"),
    "dsa_attend": Shader("dsa_attend.comp"),
    "dsa_advance": Shader("dsa_advance.comp"),
    "gate": Shader("gate.comp"),
    "swiglu": Shader("swiglu.comp"),
    "route": Shader("route.comp"),
    "moe_sum": Shader("moe_sum.comp"),
    "conv": Shader("conv.comp"),
    "delta": Shader("delta.comp"),
    "gnorm": Shader("gnorm.comp"),
    # GLM-5.3-Flash's linear attention: its convolution over the three matrices' own blocks, its
    # delta rule under a decay a key channel has, and its output norm under a sigmoid gate
    "kda_conv": Shader("kda_conv.comp"),
    "kda_step": Shader("kda_step.comp"),
    "kda_gnorm": Shader("kda_gnorm.comp"),
    "sample": Shader("sample.comp"),
    # a residual kept in several streams, a hyper-connection (GLM-5.3's), and the clamped activation
    "hc_gates": Shader("hc_gates.comp"),
    "hc_collapse": Shader("hc_collapse.comp"),
    "hc_write": Shader("hc_write.comp"),
    "hc_spread": Shader("hc_spread.comp"),
    "hc_head": Shader("hc_head.comp"),
    "swiglu_limit": Shader("swiglu_limit.comp"),
}


def library_path() -> Path:
    """The host's library: a shared object, a DLL on Windows."""
    return BUILD_DIR / ("waeq_vk.dll" if WINDOWS else "libwaeq_vk.so")


def spirv_path(name: str) -> Path:
    return BUILD_DIR / f"{name}.spv"


def includes(path: Path) -> list[Path]:
    """The files a shader includes, each followed by what it includes."""
    found: list[Path] = []
    for name in _INCLUDE.findall(path.read_text()):
        included = path.parent / name
        if included not in found:
            found.append(included)
        for deeper in includes(included):
            if deeper not in found:
                found.append(deeper)
    return found


def source_text(name: str) -> str:
    """The GLSL of a shader with its includes written in, and its defines set above it."""
    shader = SHADERS[name]

    def open(path: Path) -> str:
        def included(match: re.Match[str]) -> str:
            # a shader includes its pages guarded by PAGES: where its defines do not set it, the
            # include is written out as the nothing the guard makes of it
            if match[1] == PAGES_HELPERS and "PAGES" not in shader.defines:
                return ""
            return open(path.parent / match[1])

        return _INCLUDE.sub(included, path.read_text())

    text = open(GLSL_DIR / shader.source)
    defines = "".join(f"#define {define.replace('=', ' ')}\n" for define in shader.defines)
    # the defines go after #version, where they must
    version, rest = text.split("\n", 1)
    return f"{version}\n{defines}{rest}"


def _run(command: list[str], what: str, *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    tool = Path(command[0]).name
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False, cwd=cwd, env=env)
    except FileNotFoundError:
        raise RuntimeError(f"{tool} is not installed, and it builds {what}") from None
    if done.returncode:
        raise RuntimeError(f"{' '.join(command)} failed:\n{done.stderr.strip()}")


def _stale(target: Path, sources) -> bool:
    return not target.exists() or any(source.stat().st_mtime > target.stat().st_mtime for source in sources)


def _glslc() -> str:
    """glslc: the one on the path, else on Windows the Vulkan SDK's."""
    found = shutil.which("glslc")
    if found or not WINDOWS:
        return found or "glslc"
    sdk = os.environ.get("VULKAN_SDK")
    return str(Path(sdk) / "Bin" / "glslc.exe") if sdk else "glslc"


def _msvc() -> tuple[str, dict[str, str]]:
    """``cl`` and the environment it builds in, on Windows: as they stand where cl is on the
    path, which a developer prompt's are; else as ``vcvars64.bat`` makes them, of the newest
    Visual Studio with the C++ tools, which vswhere names."""
    if shutil.which("cl"):
        return "cl", dict(os.environ)
    vswhere = Path(os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)") / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    found = subprocess.run(
        [str(vswhere), "-latest", "-prerelease", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        capture_output=True, text=True, check=False,
    )
    vcvars = Path(found.stdout.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if found.returncode or not vcvars.is_file():
        raise RuntimeError(f"MSVC was not found ({vswhere}), and it builds the host: build from a developer prompt, or install the C++ build tools") from None
    made = subprocess.run(f'cmd.exe /d /c ""{vcvars}" >nul && set"', capture_output=True, text=True, check=False)
    # the variables by their upper-case names, Windows finding them whatever their case, and none
    # of the lines a drive's current directory leaves, which begin with an equals sign
    env = {
        line.split("=", 1)[0].upper(): line.split("=", 1)[1] for line in made.stdout.splitlines() if "=" in line and not line.startswith("=")
    }
    compiler = shutil.which("cl", path=env.get("PATH"))
    if made.returncode or compiler is None:
        raise RuntimeError(f"{vcvars} made no environment with cl in it") from None
    return compiler, env


def _build_host(library: Path) -> None:
    """The host's library from its C: by cc into a shared object, and on Windows by MSVC's cl
    into a DLL, built in ``shader/build``, with what of Vulkan the SDK has."""
    if not WINDOWS:
        _run(
            ["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Wno-unused-parameter", "-shared", "-fPIC",
             "-o", str(library), str(HOST_SOURCE), "-lvulkan"],
            "the host",
        )
        return
    compiler, env = _msvc()
    sdk = Path(os.environ["VULKAN_SDK"]) if os.environ.get("VULKAN_SDK") else None
    command = [compiler, "/nologo", "/O2", "/std:c11", "/TC", "/W3", "/D_CRT_SECURE_NO_WARNINGS", "/LD"]
    command += [f"/I{sdk / 'Include'}"] if sdk else []
    command += [f"/Fe{library}", str(HOST_SOURCE), "/link"]
    command += [f"/LIBPATH:{sdk / 'Lib'}"] if sdk else []
    command += ["vulkan-1.lib"]
    _run(command, "the host", cwd=BUILD_DIR, env=env)


def build(*, force: bool = False) -> Path:
    """Build the host's library and the SPIR-V of every shader that is missing or stale."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    library = library_path()
    if force or _stale(library, HOST_SOURCES):
        _build_host(library)
    for name, shader in SHADERS.items():
        source = GLSL_DIR / shader.source
        target = spirv_path(name)
        if force or _stale(target, (source, *includes(source), Path(__file__).resolve())):
            _run(
                [_glslc(), *GLSLC_FLAGS, *[f"-D{define}" for define in shader.defines], "-o", str(target), str(source)],
                name,
            )
    return BUILD_DIR
