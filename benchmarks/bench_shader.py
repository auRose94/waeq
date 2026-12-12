#!/usr/bin/env python3
"""The compute shaders on a real archive: what a device makes of a .waeq, and how fast.

    PYTHONPATH=src python3 -m benchmarks.bench_shader ARCHIVE [--device N|NAME]
                            [--residency weights,equations] [--prompt TEXT] [--tokens N]
                            [--temperature T] [--top-k K] [--seed S] [--reference]

Under each residency it reports how long the archive takes to load (its payload uploaded, and
its page equations evaluated as far as they are at load), the float16 the device holds apart
from the archive, the prompt's prefill, and the tokens a second of greedy or sampled
generation. `weights` evaluates every equation once; `equations` keeps each layer's weights
off the device and evaluates them anew for every token.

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


def _device_weights(lm: ShaderCausalLM) -> dict[str, torch.Tensor]:
    """Every tensor as the device holds it, float16: read back from its buffer, or from the
    payload where it lies as plain float16."""
    state = {}
    for name, tensor in lm._tensors.items():
        numel = 1
        for d in tensor.data.shape:
            numel *= int(d)
        if isinstance(tensor.resident, Buffer):
            array = read_weights(tensor.resident, tensor.data)
        else:
            words = np.empty((numel + 1) // 2, np.uint32)
            lm.payload.read(words.view(np.uint8), tensor.resident[1])
            array = words.view(np.uint16)[:numel].view(np.float16).reshape(tensor.data.shape)
        state[name] = torch.from_numpy(np.ascontiguousarray(array))
    return state


def _reference(lm: ShaderCausalLM, ids: list[int], tokens: int) -> dict[str, object]:
    """torch in float32 on the device's own weights: how close the device's forward pass is."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(**lm.reader.manifest.model_config)
    net = AutoModelForCausalLM.from_config(config).float()
    loaded = net.load_state_dict(_device_weights(lm), strict=False)
    net.eval()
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
            lm, load = _timed(lambda: ShaderCausalLM.from_waeq(args.archive, device=device, residency=residency))
            with lm:
                if tokenizer is None:
                    tokenizer = lm.tokenizer()
                ids = tokenizer(args.prompt)["input_ids"]
                s = lm.shape
                print(f"{lm}: {s.heads} heads over {s.kv_heads}, head {s.head_dim}, intermediate {s.intermediate}")
                print(f"  loaded in {load:.2f} s: archive {lm.payload.size / 1e6:.0f} MB, float16 held {lm.weights_bytes / 1e6:.0f} MB")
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
