"""A language model on a device, whole: the archive's page equations made weights by the
equation shaders, and the forward pass in the compute shaders of ``shader/glsl``.

The architecture is the Llama family's, an RMSNorm, rotary attention with grouped queries and a
gated MLP, which is what Llama, Mistral and Qwen2 are. A decoder step is recorded once as a batch
of dispatches and run again for every token: it reads where it is from a small block of
parameters that its last kernel advances, and writes the token it chose where its first kernel
reads, so between two tokens the host only submits.

Where the weights are is chosen at load. ``weights`` evaluates every page equation once, and a
step reads float16. ``equations`` keeps each layer's tensors off the device, and a step evaluates
that layer's equations into scratch before it uses them: a slower token for a model that takes
little more room than the file it came in.
"""
from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import torch

from waeq.container import WaeqReader, extract_tokenizer_files
from waeq.shader.decode import Code, Equations, PageData, of_basis, of_entry, weight_bytes
from waeq.shader.spirv import float_bits
from waeq.shader.vk import Buffer, Device, open_device

# The rows a chunk of a prompt has room for, and the slots the three batches live in.
ROWS = 16
PREFILL, SCORE, DECODE = 0, 1, 2

RESIDENCIES = ("weights", "equations")

# A cache for the model's `max_position_embeddings` and no more than this, unless asked for.
DEFAULT_POSITIONS = 4096

# A layer's tensors, by the part of their name after the layer's, and the place a step evaluates
# them into when it evaluates them itself.
LAYER_PARTS = (
    ("norm1", "input_layernorm.weight"),
    ("q", "self_attn.q_proj.weight"),
    ("q_bias", "self_attn.q_proj.bias"),
    ("k", "self_attn.k_proj.weight"),
    ("k_bias", "self_attn.k_proj.bias"),
    ("v", "self_attn.v_proj.weight"),
    ("v_bias", "self_attn.v_proj.bias"),
    ("o", "self_attn.o_proj.weight"),
    ("norm2", "post_attention_layernorm.weight"),
    ("gate", "mlp.gate_proj.weight"),
    ("up", "mlp.up_proj.weight"),
    ("down", "mlp.down_proj.weight"),
)
SCRATCH_OF = {part: role for role, part in LAYER_PARTS}


@dataclass(frozen=True)
class Shape:
    """What the layers are: the config's hyperparameters, and the sizes its tensors have."""

    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    vocab: int  # the tokens there are, and the width of the logits
    eps: float
    rope_theta: float
    window: int  # a sliding window's width, or 0 for none

    @property
    def q_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim


@dataclass
class _Tensor:
    """A model tensor: the pages the archive keeps it in, and where the device holds its float16.

    `resident` is where they always lie: plain float16 in the payload itself, or a buffer its
    equations were evaluated into at load. `scratch` is where a step evaluates them first, when
    the archive is all the device keeps.
    """

    data: PageData
    code: Code | None = None
    resident: Buffer | tuple[Buffer, int] | None = None
    scratch: Buffer | None = None

    def binding(self) -> Buffer | tuple[Buffer, int]:
        if self.scratch is not None:
            return self.scratch
        if self.resident is None:
            raise RuntimeError("a tensor that no step evaluates has nowhere to be read from")
        return self.resident


def _entry_of(reader: WaeqReader, name: str) -> tuple[Any, int | None]:
    """Where an archive keeps a model tensor: its entry, and which basis of a trajectory.
    A tied tensor is kept under the name it is tied to."""
    tied = reader.manifest.tied_weights
    seen: set[str] = set()
    while name in tied and name not in seen:
        seen.add(name)
        name = tied[name]
    return reader.lookup_member(name)


def _has_tensor(reader: WaeqReader, name: str) -> bool:
    try:
        _entry_of(reader, name)
    except KeyError:
        return False
    return True


def _pages_of(reader: WaeqReader, name: str) -> PageData:
    entry, k = _entry_of(reader, name)
    return of_entry(reader, entry) if k is None else of_basis(reader, entry, k)


def read_shape(reader: WaeqReader) -> Shape:
    """What the model in an archive is, from its config and the shapes of its tensors.

    Only what the shaders know how to run is taken: a gated MLP with silu, positions rotated as
    they are, and attention from every layer alike. Anything else is refused here, before a
    device is touched.
    """
    config = dict(reader.manifest.model_config)
    if config.get("hidden_act", "silu") != "silu":
        raise NotImplementedError(f"the shaders know silu, and this model's activation is {config['hidden_act']!r}")
    scaling = config.get("rope_scaling")
    if scaling and scaling.get("rope_type", scaling.get("type")) not in (None, "default"):
        raise NotImplementedError(f"the shaders rotate positions as they are, not under {scaling!r}")
    kinds = set(config.get("layer_types") or ["full_attention"])
    if kinds != {"full_attention"}:
        raise NotImplementedError(f"the shaders attend from every layer alike, and these are {sorted(kinds)}")

    heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads") or heads)
    embedding = _pages_of(reader, "model.embed_tokens.weight")
    q_width = int(_pages_of(reader, "model.layers.0.self_attn.q_proj.weight").shape[0])
    kv_width = int(_pages_of(reader, "model.layers.0.self_attn.k_proj.weight").shape[0])
    intermediate = int(_pages_of(reader, "model.layers.0.mlp.gate_proj.weight").shape[0])
    hidden = int(embedding.shape[1])
    for width in (hidden, q_width, kv_width, intermediate):
        if width % 2:
            raise NotImplementedError(
                f"a tensor {width} wide puts a weight across the edge of a word, which the shaders do not read"
            )
    if heads % kv_heads or q_width % heads or kv_width != q_width // heads * kv_heads:
        raise ValueError(f"{heads} heads over {kv_width} keys do not make whole heads")
    head_dim = q_width // heads
    if head_dim % 2:
        raise NotImplementedError(f"rotary attention with a head {head_dim} wide has no halves")
    layers = 0
    while _has_tensor(reader, f"model.layers.{layers}.self_attn.o_proj.weight"):
        layers += 1

    rows = int(embedding.shape[0])
    vocab = int(config.get("vocab_size") or rows)
    if vocab > rows:
        raise ValueError(f"the config counts {vocab} tokens and the embedding has {rows} rows")
    return Shape(
        hidden=hidden,
        intermediate=intermediate,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        layers=layers,
        vocab=vocab,
        eps=float(config.get("rms_norm_eps", 1e-6)),
        rope_theta=float(config.get("rope_theta", 10000.0)),
        window=int(config["sliding_window"]) if config.get("use_sliding_window") else 0,
    )


class ShaderCausalLM:
    """A ``.waeq`` archive on a Vulkan device, generating tokens from its equations."""

    def __init__(
        self,
        reader: WaeqReader,
        device: Device,
        *,
        residency: str = "weights",
        max_positions: int | None = None,
    ) -> None:
        if residency not in RESIDENCIES:
            raise ValueError(f"residency is one of {RESIDENCIES}, not {residency!r}")
        self.reader = reader
        self.device = device
        self.residency = residency
        self.shape = read_shape(reader)
        config = reader.manifest.model_config
        if max_positions is None:
            max_positions = min(int(config.get("max_position_embeddings", DEFAULT_POSITIONS)), DEFAULT_POSITIONS)
        if int(max_positions) < 1:
            raise ValueError(f"a cache of {max_positions} positions holds no token")
        self.max_positions = int(max_positions)
        self._eps_bits = float_bits(np.float32(self.shape.eps))
        self._tokenizer = None
        self._tokenizer_dir: Path | None = None
        self._sample: tuple[float, int, int] | None = None
        self._own_device = False

        self.equations = Equations(device)
        payload = reader.read_payload()
        self.payload = device.buffer((len(payload) + 255) // 256 * 256 + 256)
        self.payload.write(payload)
        self._tensors: dict[str, _Tensor] = {}
        self._scratch: dict[tuple[str, int], Buffer] = {}
        self._load(residency)

        s = self.shape
        self.params = device.buffer(32)
        self.tokens = device.buffer(4 * ROWS)
        self.x, self.normed = self._f32(ROWS, s.hidden), self._f32(ROWS, s.hidden)
        self.q, self.qrot, self.attn = self._f32(ROWS, s.q_width), self._f32(ROWS, s.q_width), self._f32(ROWS, s.q_width)
        self.k, self.v = self._f32(ROWS, s.kv_width), self._f32(ROWS, s.kv_width)
        self.gate, self.up = self._f32(ROWS, s.intermediate), self._f32(ROWS, s.intermediate)
        self.scores = self._f32(ROWS, s.heads, self.max_positions)
        self._logits = self._f32(ROWS, s.vocab)
        self._cache_layer = 4 * self.max_positions * s.kv_width
        self.cache_k = device.buffer(s.layers * self._cache_layer)
        self.cache_v = device.buffer(s.layers * self._cache_layer)
        self.rope_table = device.buffer(4 * self.max_positions * s.head_dim)
        # a row a position: the cosines of its angles, then the sines. As transformers makes them:
        # position times the negative powers of theta, in float32. A device's own sine and cosine
        # are approximations, and how far they are out grows with the angle.
        inv_freq = 1.0 / (s.rope_theta ** (torch.arange(0, s.head_dim, 2, dtype=torch.float32) / s.head_dim))
        angles = torch.outer(torch.arange(self.max_positions, dtype=torch.float32), inv_freq)
        self.rope_table.write(torch.cat([angles.cos(), angles.sin()], dim=1).contiguous().numpy())

        self._record(PREFILL, wide=True, head=False, sample=None)
        self._record(SCORE, wide=True, head=True, sample=None)
        self._record_decode(0.0, 0, 0)
        self.reset()

    # Loading

    def _load(self, residency: str) -> None:
        """Every tensor of the model on the device, as the residency asks."""
        names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
        names += [f"model.layers.{layer}.{part}" for layer in range(self.shape.layers) for _, part in LAYER_PARTS]
        by_entry: dict[tuple[str, int | None], _Tensor] = {}
        to_decode: list[_Tensor] = []
        for name in names:
            try:
                entry, k = _entry_of(self.reader, name)
            except KeyError:
                if name.endswith(".bias"):
                    continue
                raise ValueError(f"{self.reader.path} does not keep {name!r}") from None
            if (entry.name, k) in by_entry:
                # tied: the head reads the embedding's buffer, not a second copy of it
                self._tensors[name] = by_entry[(entry.name, k)]
                continue
            tensor = _Tensor(_pages_of(self.reader, name))
            by_entry[(entry.name, k)] = tensor
            if tensor.data.codec == "passthrough":
                # plain float16, read where it lies in the payload
                tensor.resident = (self.payload, int(tensor.data.arrays["weights"]))
            else:
                if tensor.data.codec == "entropy_levels":
                    tensor.code = self.equations.huffman_tables(tensor.data)
                role = SCRATCH_OF.get(name.split(".", 3)[3]) if name.startswith("model.layers.") else None
                if residency == "weights" or role is None:
                    tensor.resident = self.device.buffer(weight_bytes(tensor.data))
                    to_decode.append(tensor)
                else:
                    # a place the layer's equations are evaluated into, one a kind of tensor
                    key = (role, weight_bytes(tensor.data))
                    tensor.scratch = self._scratch.setdefault(key, self.device.buffer(key[1]))
            self._tensors[name] = tensor
        self.device.begin()
        # Each decode writes a buffer of its own and reads the archive alone, so they all run
        # alongside each other: one after another, a model's entropy-coded tensors take seconds
        # in the one submit, which is long enough for a driver to take the GPU for hung.
        for tensor in to_decode:
            self.equations.decode(self.payload, tensor.data, out=tensor.resident, code=tensor.code, independent=True)
        self.device.submit()

    # The batches

    def _f32(self, *dims: int) -> Buffer:
        size = 4
        for d in dims:
            size *= d
        return self.device.buffer(size)

    def _binding(self, name: str) -> Buffer | tuple[Buffer, int]:
        return self._tensors[name].binding()

    def _norm(self, gain: str, x: Buffer, y: Buffer, *, rows: int = ROWS) -> None:
        self.device.dispatch(
            "rmsnorm",
            (self.params, x, self._binding(gain), y),
            {"hidden": self.shape.hidden, "stride": self.shape.hidden, "eps_bits": self._eps_bits},
            x=rows,
        )

    def _linear(
        self,
        kernel: str,
        x: Buffer,
        weight: str,
        y: Buffer,
        *,
        inputs: int,
        outputs: int,
        bias: str | None = None,
        residual: Buffer | None = None,
    ) -> None:
        flags = (1 if bias is not None else 0) | (2 if residual is not None else 0)
        self.device.dispatch(
            kernel,
            (self.params, x, self._binding(weight), y, self._binding(bias) if bias else None, residual),
            {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": flags},
            x=(outputs + 63) // 64,
        )

    def _evaluate(self, layer: int) -> None:
        """Record the equations of a layer's tensors, as far as a step evaluates them itself.

        The first waits for the layer before, whose kernels read these scratch buffers. The
        others write buffers of their own and read the archive alone, so they run alongside it.
        """
        at = f"model.layers.{layer}."
        first = True
        for _role, part in LAYER_PARTS:
            tensor = self._tensors.get(at + part)
            if tensor is not None and tensor.scratch is not None:
                self.equations.decode(self.payload, tensor.data, out=tensor.scratch, code=tensor.code, independent=not first)
                first = False

    def _layer(self, layer: int, kernel: str, rows: int) -> None:
        s = self.shape
        at = f"model.layers.{layer}"
        d = self.device
        self._evaluate(layer)
        self._norm(f"{at}.input_layernorm.weight", self.x, self.normed)
        for name, out, width in (("q", self.q, s.q_width), ("k", self.k, s.kv_width), ("v", self.v, s.kv_width)):
            bias = f"{at}.self_attn.{name}_proj.bias"
            self._linear(
                kernel,
                self.normed,
                f"{at}.self_attn.{name}_proj.weight",
                out,
                inputs=s.hidden,
                outputs=width,
                bias=bias if bias in self._tensors else None,
            )
        cache_at = layer * self._cache_layer
        d.dispatch(
            "rope",
            (self.params, self.q, self.k, self.v, self.qrot, (self.cache_k, cache_at), (self.cache_v, cache_at), self.rope_table),
            {"heads": s.heads, "kv_heads": s.kv_heads, "head_dim": s.head_dim, "cache_stride": s.kv_width},
            x=s.heads,
            y=rows,
        )
        d.dispatch(
            "attention",
            (self.params, self.qrot, (self.cache_k, cache_at), (self.cache_v, cache_at), self.scores, self.attn),
            {
                "heads": s.heads,
                "kv_heads": s.kv_heads,
                "head_dim": s.head_dim,
                "cache_stride": s.kv_width,
                "score_stride": self.max_positions,
                "scale_bits": float_bits(np.float32(s.head_dim**-0.5)),
                "window": s.window,
            },
            x=s.heads,
            y=rows,
        )
        self._linear(kernel, self.attn, f"{at}.self_attn.o_proj.weight", self.x, inputs=s.q_width, outputs=s.hidden, residual=self.x)
        self._norm(f"{at}.post_attention_layernorm.weight", self.x, self.normed)
        for name, out in (("gate", self.gate), ("up", self.up)):
            self._linear(kernel, self.normed, f"{at}.mlp.{name}_proj.weight", out, inputs=s.hidden, outputs=s.intermediate)
        d.dispatch("swiglu", (self.params, self.gate, self.up, self.gate), {"width": s.intermediate}, x=(s.intermediate + 63) // 64, y=rows)
        self._linear(kernel, self.gate, f"{at}.mlp.down_proj.weight", self.x, inputs=s.intermediate, outputs=s.hidden, residual=self.x)

    def _record(self, slot: int, *, wide: bool, head: bool, sample: dict[str, int] | None, rows: int = ROWS) -> None:
        """Record a batch in a slot: the layers over `rows` rows of a prompt, and what follows them.

        `rows` is how many rows the batch is launched for, ROWS for a chunk of a prompt or 1 for
        a token. A batch is run once as it is recorded, so one for a token is launched for a row
        and no more whatever the parameters say: its matrix kernel computes the first row alone,
        and a second row of it would write what was never computed into the cache.
        """
        s = self.shape
        d = self.device
        d.begin(slot)
        d.dispatch("embed", (self.params, self.tokens, self._binding("model.embed_tokens.weight"), self.x), {"hidden": s.hidden}, x=rows)
        kernel = "linear16" if wide else "linear"
        for layer in range(s.layers):
            self._layer(layer, kernel, rows)
        if head:
            self._norm("model.norm.weight", self.x, self.normed, rows=rows)
            self._linear(kernel, self.normed, "lm_head.weight", self._logits, inputs=s.hidden, outputs=s.vocab)
        if sample is not None:
            d.dispatch("sample", (self.params, self._logits, self.tokens), sample)
        d.submit()

    def _record_decode(self, temperature: float, top_k: int, seed: int) -> None:
        """The decoder step, with how it chooses its token: recorded again when that changes."""
        settings = (float(temperature), int(top_k), int(seed) % 2**32)
        if self._sample == settings:
            return
        self._sample = settings
        self._record(
            DECODE,
            wide=False,
            head=True,
            sample={
                "vocab": self.shape.vocab,
                "temperature_bits": float_bits(np.float32(settings[0])),
                "top_k": settings[1] % 2**32,
                "seed": settings[2],
            },
            rows=1,
        )

    # Running

    def reset(self) -> None:
        """Before a prompt: position 0, no rows, and the step counter the sampler is seeded by."""
        self.params.write(np.zeros(8, np.uint32))

    def _place(self, position: int, chunk: Sequence[int]) -> None:
        self.params.write(np.array([position, len(chunk), 0, 0, 0], np.uint32))
        self.tokens.write(np.array(list(chunk) + [0] * (ROWS - len(chunk)), np.uint32))

    def _prompt(self, token_ids: Iterable[int]) -> list[int]:
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("a prompt has at least one token")
        if any(t < 0 or t >= self.shape.vocab for t in tokens):
            raise ValueError(f"the model has tokens 0 to {self.shape.vocab - 1}")
        if len(tokens) > self.max_positions:
            raise ValueError(f"a prompt of {len(tokens)} tokens does not fit the cache of {self.max_positions} positions")
        return tokens

    def logits(self, token_ids: Iterable[int]) -> np.ndarray:
        """The logits of a prompt, a row a token: ``[len(token_ids), vocab]`` of float32."""
        tokens = self._prompt(token_ids)
        self.reset()
        rows = []
        for at in range(0, len(tokens), ROWS):
            chunk = tokens[at : at + ROWS]
            self._place(at, chunk)
            self.device.replay(SCORE)
            rows.append(self._logits.read(np.empty((len(chunk), self.shape.vocab), np.float32)))
        return rows[0] if len(rows) == 1 else np.concatenate(rows)

    def generate(
        self,
        token_ids: Iterable[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        seed: int = 0,
        stop: Iterable[int] = (),
    ) -> list[int]:
        """Generate from a prompt of tokens: the prompt and what followed it.

        A temperature of 0 takes the most likely token every step. Above it the token is sampled
        from the `top_k` most likely (all of them when 0), under softmax(logits / temperature),
        from a draw a `seed` replays exactly. Generation ends at `max_new_tokens`, at a token in
        `stop`, or when the cache runs out of positions.
        """
        tokens = self._prompt(token_ids)
        if int(max_new_tokens) < 1:
            raise ValueError(f"{max_new_tokens} new tokens is none")
        room = self.max_positions - len(tokens) + 1
        self.reset()
        # the step is recorded before anything is in the cache: recording it runs it once
        self._record_decode(temperature, top_k, seed)
        # all of the prompt but its last token, a chunk at a time: the decode step takes that one
        for at in range(0, len(tokens) - 1, ROWS):
            self._place(at, tokens[at : at + ROWS])
            self.device.replay(PREFILL)
        self._place(len(tokens) - 1, tokens[-1:])
        stopping = {int(t) for t in stop}
        one = np.empty(1, np.uint32)
        for _ in range(min(int(max_new_tokens), room)):
            self.device.replay(DECODE)
            token = int(self.tokens.read(one)[0])
            tokens.append(token)
            if token in stopping:
                break
        return tokens

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """`generate` on text, with the archive's own tokenizer; returns what followed the prompt."""
        tokenizer = self.tokenizer()
        ids = tokenizer(prompt)["input_ids"]
        return tokenizer.decode(self.generate(ids, **kwargs)[len(ids) :], skip_special_tokens=True)

    def tokenizer(self):
        """The tokenizer the archive carries, as transformers reads it. Transformers is not a
        dependency of waeq: it has to be installed apart."""
        if self._tokenizer is None:
            files = self.reader.manifest.tokenizer_files
            if not files:
                raise RuntimeError(f"{self.reader.path} carries no tokenizer files")
            from transformers import AutoTokenizer

            self._tokenizer_dir = Path(tempfile.mkdtemp(prefix="waeq_shader_tok_"))
            extract_tokenizer_files(files, self._tokenizer_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(str(self._tokenizer_dir))
        return self._tokenizer

    @property
    def weights_bytes(self) -> int:
        """The bytes of float16 the device holds apart from the archive: little under ``equations``."""
        return sum(t.resident.size for t in {id(t): t for t in self._tensors.values()}.values() if isinstance(t.resident, Buffer))

    def close(self) -> None:
        self.reader.close()
        device, self._own_device = self.device if self._own_device else None, False
        if device is not None:
            device.close()
        if self._tokenizer_dir is not None:
            shutil.rmtree(self._tokenizer_dir, ignore_errors=True)
            self._tokenizer_dir = None

    def __enter__(self) -> ShaderCausalLM:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        s = self.shape
        return (
            f"ShaderCausalLM({s.layers} layers, hidden {s.hidden}, {s.vocab} tokens, "
            f"{self.device.name!r}, {self.residency})"
        )

    @classmethod
    def from_waeq(
        cls,
        path: str | PathLike[str],
        *,
        device: Device | int | str | None = None,
        residency: str = "weights",
        max_positions: int | None = None,
        verify_checksum: bool = False,
    ) -> ShaderCausalLM:
        """Load an archive onto a device: one given, one by index or name, or the best there is.

        A ``Device`` given is the caller's to close. One opened here goes with the model, and the
        device closes when the model does.
        """
        reader = WaeqReader(path)
        try:
            if verify_checksum and not reader.verify_checksum():
                raise ValueError(f"SHA-256 checksum verification failed for {path}")
            own = not isinstance(device, Device)
            opened = open_device(device) if own else device
            try:
                model = cls(reader, opened, residency=residency, max_positions=max_positions)
            except BaseException:
                if own:
                    opened.close()
                raise
            model._own_device = own
            return model
        except BaseException:
            reader.close()
            raise
