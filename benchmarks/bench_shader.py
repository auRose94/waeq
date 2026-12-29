#!/usr/bin/env python3
"""The compute shaders on a real archive: what a device makes of a .waeq, and how fast.

    PYTHONPATH=src python3 -m benchmarks.bench_shader ARCHIVE [--device N|NAME]
                            [--residency weights,pages,equations,stream] [--kept N] [--prompt TEXT]
                            [--tokens N] [--temperature T] [--top-k K] [--seed S] [--reference]

Under each residency it reports how long the archive takes to load (its payload uploaded, and
its page equations evaluated as far as they are at load), what the device holds apart from the
archive, the prompt's prefill, and the tokens a second of greedy or sampled generation.
`weights` evaluates every equation once; `equations` keeps each layer's weights off the device
and evaluates them anew for every token; `pages` expands nothing, the matrix kernels reading
each tensor's coordinates and the levels of its pages, made once at load. `stream` holds none
of a layer's experts, reading from the archive the ones a token chose, and `--kept N` keeps the
N most lately chosen experts of each layer on the device from token to token.

With --reference, torch runs the weights the device decoded, in float32: the logits of the
prompt are compared with the device's, and so is the greedy continuation. That needs the
model twice over in memory, 6 GB for a 1.5B.

    PYTHONPATH=src python3 -m benchmarks.bench_shader ~/.cache/waeq/bench/qwen25-1.5b-instruct/v2_hybrid_pchip_6b.waeq --reference
"""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from waeq.shader.decode import weights as read_weights
from waeq.shader.model import RESIDENCIES, ShaderCausalLM
from waeq.shader.vk import Buffer, open_device


def _timed(call: Callable[[], object]) -> tuple[object, float]:
    started = time.perf_counter()
    result = call()
    return result, time.perf_counter() - started


def _prefill_and_decode(lm: ShaderCausalLM, ids: list[int], counts: tuple[int, int], **sampling) -> tuple[float, float]:
    """(seconds to prefill the prompt, seconds a token after it), from two generation lengths:
    a token costs the same after a prefill, so the difference of the two is the extra tokens."""
    seconds = []
    for count in counts:
        _, taken = _timed(lambda: lm.generate(ids, count, **sampling))
        seconds.append(taken)
    a_token = (seconds[1] - seconds[0]) / (counts[1] - counts[0])
    return max(seconds[0] - counts[0] * a_token, 0.0), a_token


def _device_weights(lm: ShaderCausalLM, torch_names: set[str] | None = None) -> dict[str, torch.Tensor]:
    """Every tensor as the device holds it, float16: read back from its buffer, or from the
    payload where it lies as plain float16. A layer's experts are held side by side, and come
    back stacked as torch names them (`torch_names`), or a tensor an expert where it names them so."""
    state = {}
    for name, tensor in lm._tensors.items():
        numel = 1
        for d in tensor.data.shape:
            numel *= int(d)
        if tensor.pages is not None:
            # read as pages: expanded here for the reference alone. The batch goes in the last
            # slot, and it is the last thing asked of the model: the decoders record into the batch
            # being recorded, and this one runs at once
            lm.device.begin(7)
            array = read_weights(lm.equations.decode(lm.payload, tensor.data), tensor.data)
            lm.device.submit()
        elif isinstance(tensor.resident, Buffer):
            array = read_weights(tensor.resident, tensor.data)
        else:
            words = np.empty((numel + 1) // 2, np.uint32)
            lm.payload.read(words.view(np.uint8), tensor.resident[1])
            array = words.view(np.uint16)[:numel].view(np.float16).reshape(tensor.data.shape)
        state[lm._names.get(name, name)] = torch.from_numpy(np.ascontiguousarray(array))
    for layer, held in enumerate(lm._expert_weights):
        if held is None:
            continue
        experts = lm.shape.experts[layer]
        count, width, hidden = experts.count, experts.intermediate, lm.shape.hidden
        # the tree the layer is under, as the checkpoint names it
        at = lm._names.get(f"layers.{layer}.mlp.experts.0.gate_proj.weight").rsplit(".mlp.", 1)[0]

        def read(buffer: Buffer, rows: int, cols: int) -> torch.Tensor:
            words = np.empty(count * rows * cols // 2, np.uint32)
            buffer.read(words)
            return torch.from_numpy(np.ascontiguousarray(words.view(np.uint16)[: count * rows * cols].view(np.float16).reshape(count, rows, cols)))

        feed, out = read(held[0], 2 * width, hidden), read(held[1], hidden, width)
        for end in ("", ".weight"):  # transformers names the two stacks with or without what every other tensor has
            if torch_names is None or f"{at}.mlp.experts.gate_up_proj{end}" in torch_names:
                state[f"{at}.mlp.experts.gate_up_proj{end}"], state[f"{at}.mlp.experts.down_proj{end}"] = feed, out
                break
        else:
            for index in range(count):
                for part, rows in (("gate", feed[index, :width]), ("up", feed[index, width:]), ("down", out[index])):
                    state[f"{at}.mlp.experts.{index}.{part}_proj.weight"] = rows.clone()
    return state


def _reference(lm: ShaderCausalLM, ids: list[int], tokens: int) -> dict[str, object]:
    """torch in float32 on the device's own weights: how close the device's forward pass is.
    Under `equations` no layer's weights are resident to read, so there is nothing to compare."""
    if any(tensor.resident is None for tensor in lm._tensors.values()):
        return {"against_torch": "not under equations: the layers hold no weights to read"}
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(**lm.reader.manifest.model_config)
    net = AutoModelForCausalLM.from_config(config).float()
    loaded = net.load_state_dict(_device_weights(lm, set(net.state_dict())), strict=False)
    net.eval()
    # the runtime generates the tokens asked for: the reference must not stop at an end of text
    net.generation_config.eos_token_id = None
    mine = lm.logits(ids)
    with torch.no_grad():
        want = net(torch.tensor([ids])).logits[0].numpy()
        theirs = net.generate(torch.tensor([ids]), max_new_tokens=tokens, do_sample=False)[0].tolist()
    return {
        "missing_in_torch": list(loaded.missing_keys),
        "logit_max_abs_diff": float(np.abs(mine - want).max()),
        "logit_max": float(np.abs(want).max()),
        "logit_cosine_min": float(((mine * want).sum(1) / (np.linalg.norm(mine, axis=1) * np.linalg.norm(want, axis=1))).min()),
        "greedy_identical": lm.generate(ids, tokens) == theirs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", default=None, help="a device's index, or part of its name")
    parser.add_argument("--residency", default=",".join(RESIDENCIES))
    parser.add_argument("--kept", type=int, default=0, help="experts a layer keeps on the device from token to token, under stream")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=64, help="tokens a generation is timed over")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", action="store_true", help="against torch in float32 on the same weights")
    args = parser.parse_args()
    sampling = {"temperature": args.temperature, "top_k": args.top_k, "seed": args.seed}

    with open_device(args.device) as device:
        tokenizer = None
        for residency in args.residency.split(","):
            lm, load = _timed(lambda: ShaderCausalLM.from_waeq(args.archive, device=device, residency=residency, kept=args.kept))
            with lm:
                if tokenizer is None:
                    tokenizer = lm.tokenizer()
                ids = tokenizer(args.prompt)["input_ids"]
                s = lm.shape
                routed = [e for e in s.experts if e is not None]
                experts = f", {len(routed)} layers of {routed[0].count} experts, {routed[0].taken} a token" if routed else ""
                print(f"{lm}: {s.heads} heads over {s.kv_heads}, head {s.head_dim}, intermediate {s.intermediate}{experts}")
                print(f"  loaded in {load:.2f} s: archive {lm.payload.size / 1e6:.0f} MB, held apart from it {lm.weights_bytes / 1e6:.0f} MB")
                print(f"  a decode step is {lm.device.batch_length_in(2)} dispatches")
                prefill, a_token = _prefill_and_decode(lm, ids, (max(args.tokens // 4, 1), args.tokens), **sampling)
                print(
                    f"  prompt of {len(ids)}: prefill {1000 * prefill:.1f} ms, "
                    f"then {1000 * a_token:.1f} ms a token, {1 / a_token:.1f} tokens a second"
                )
                out = lm.generate(ids, args.tokens, **sampling)
                print(f"  {tokenizer.decode(out[len(ids) :], skip_special_tokens=True)!r}")
                if args.reference:
                    for key, value in _reference(lm, ids, min(args.tokens, 24)).items():
                        print(f"  against torch fp32: {key} {value}")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
