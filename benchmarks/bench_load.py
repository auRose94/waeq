#!/usr/bin/env python3
"""Time an archive from cold: how long the load takes, how long the first token takes, and
how fast the ones after it come.

    python -m benchmarks.bench_load ARCHIVE TOKENIZER_DIR OUT_JSON [--workers 16] [--decoder auto]

With weight caching on, as the model would be run: the first token pays for synthesizing
every layer's weights that were not materialized by the load, and the others do not. On
CPU, in bf16. One archive to a run, in a process of its own, so nothing is warm.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import torch

from waeq.eval import token_speeds
from waeq.runtime import EquationCausalLM

PROMPT = "Explain in two concise sentences why cubic splines avoid Runge oscillations compared to high-degree polynomials:"


def measure(archive: Path, tokenizer_dir: Path, *, workers: int, decoder: str, settle_tokens: int = 32,
            steady_tokens: int = 64) -> dict:
    """The timings of one cold load and generation, as a record for the results files.

    After the load the kernel is still at work on tens of GiB of fresh pages, so the rate
    is taken once `settle_tokens` tokens have gone by: over the `steady_tokens` after them.
    """
    started = time.perf_counter()
    lm = EquationCausalLM.from_waeq(
        archive, device="cpu", dtype=torch.bfloat16, tokenizer_path=str(tokenizer_dir),
        residency="disk_stream", workers=workers, decoder=decoder,
    )
    loaded = time.perf_counter()
    lm.set_weight_caching(True)
    cold_started = time.perf_counter()
    lm.generate(PROMPT, max_new_tokens=1, do_sample=False)
    cold_finished = time.perf_counter()
    # Now every weight is in memory: the rate of the tokens after the first.
    stamps: list[float] = []
    steady_started = time.perf_counter()
    total = 1 + settle_tokens + steady_tokens
    lm.generate(PROMPT, max_new_tokens=total, do_sample=False,
                token_cb=lambda _piece: stamps.append(time.perf_counter()))
    steady_finished = time.perf_counter()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    lm.close()
    settled = stamps[1 + settle_tokens :]
    rate = (len(settled) - 1) / (settled[-1] - settled[0])
    return {
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "decoder": decoder,
        "load_workers": workers,
        "torch_threads": torch.get_num_threads(),
        "load_sec": loaded - started,
        "cold_first_token_sec": cold_finished - cold_started,
        "warm_first_token_sec": stamps[0] - steady_started,
        "steady_tokens_per_sec": rate,
        "steady_tokens": len(settled),
        "settle_tokens": settle_tokens,
        "all_tokens_per_sec": (len(stamps) - 1) / (stamps[-1] - stamps[0]),
        "steady_sec": steady_finished - steady_started,
        "peak_rss_gb": peak / 2**20,
        "time_to_second_token_sec": (loaded - started) + (cold_finished - cold_started) + (stamps[1] - stamps[0]),
        # Milliseconds from each token to the next: whether the rate is still climbing.
        "token_ms": [1000.0 * (b - a) for a, b in zip(stamps, stamps[1:])],
        "generation_timing": token_speeds(stamps, steady_started),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path)
    parser.add_argument("tokenizer_dir", type=Path)
    parser.add_argument("out_json", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--decoder", choices=("auto", "native", "python"), default="auto")
    parser.add_argument("--settle-tokens", type=int, default=32)
    parser.add_argument("--steady-tokens", type=int, default=64)
    args = parser.parse_args()
    record = measure(args.archive, args.tokenizer_dir, workers=args.workers, decoder=args.decoder,
                     settle_tokens=args.settle_tokens, steady_tokens=args.steady_tokens)
    record["machine"] = platform.processor() or platform.machine()
    record["torch"] = torch.__version__
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{record['archive']}: load {record['load_sec']:.1f}s, cold first token "
          f"{record['cold_first_token_sec']:.1f}s, then {record['all_tokens_per_sec']:.2f} tokens/s at once and "
          f"{record['steady_tokens_per_sec']:.2f} over the {record['steady_tokens'] - 1} after {record['settle_tokens']}; "
          f"peak {record['peak_rss_gb']:.1f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
