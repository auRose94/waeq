"""CLI integration tests for waeq subcommands."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from waeq.cli import _codec_config, build_parser, main as cli_main
from waeq.codecs.curve_record import OFFERED
from waeq.container import WaeqReader


def test_cli_encode_inspect_generate_eval_bench(tmp_path: Path, capsys, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    waeq_path = tmp_path / "out.waeq"

    # 1. encode
    rc = cli_main([
        "encode",
        str(src_dir),
        str(waeq_path),
        "--codec", "hybrid",
        "--bits", "4",
        "--page-size", "256",
        "--device", "cpu",
        "--quiet",
        "--json",
    ])
    assert rc == 0
    enc_out = json.loads(capsys.readouterr().out)
    assert enc_out["compression_ratio"] > 3.0

    # 2. inspect --verify
    rc = cli_main(["inspect", str(waeq_path), "--verify", "--json"])
    assert rc == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert ins_out["checksum_verified"] is True
    assert ins_out["trajectory_groups"] > 0

    # 3. generate
    rc = cli_main([
        "generate",
        str(waeq_path),
        "--prompt", "once upon a time",
        "--max-new-tokens", "6",
        "--greedy",
        "--device", "cpu",
        "--json",
    ])
    assert rc == 0
    gen_out = json.loads(capsys.readouterr().out)
    assert gen_out["generated_tokens"] > 0
    assert gen_out["synthesis_stats"]["fp16_bytes_per_equation_byte"] > 3.0

    # 4. eval
    rc = cli_main([
        "eval",
        str(src_dir),
        str(waeq_path),
        "--text", "once upon a time the fox ran fast through the forest",
        "--device", "cpu",
        "--json",
    ])
    assert rc == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["mean_logit_cos"] > 0.97

    # 5. bench
    rc = cli_main([
        "bench",
        str(src_dir),
        "--max-tensors", "2",
        "--device", "cpu",
        "--json",
    ])
    assert rc == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert len(bench_out) >= 5


def test_cli_verify_reports_match_against_the_source(tmp_path: Path, capsys, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    waeq_path = tmp_path / "out.waeq"
    assert cli_main(["encode", str(src_dir), str(waeq_path), "--codec", "hybrid", "--bits", "6",
                     "--hybrid-sub-codec", "spline_quantile", "--page-size", "256", "--device", "cpu",
                     "--quiet", "--no-tokenizer"]) == 0
    capsys.readouterr()  # drop the encode report so the verify JSON is the only stdout left
    assert cli_main(["verify", str(src_dir), str(waeq_path), "--json", "--device", "cpu"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows and all(row["misplaced"] == [] and not row["skipped_reason"] for row in rows)
    assert any(row["kind"] == "trajectory" and row["max_abs_dx"] < 0.01 for row in rows)


def test_cli_takes_the_spline_end_options(tmp_path: Path, capsys, tiny_hf_llama_factory) -> None:
    args = build_parser().parse_args(["encode", "a", "b", "--trajectory-ratio", "0.75", "--ghost-knots", "1", "--pin-ends"])
    assert (args.ghost_knots, args.pin_ends) == (1, True)
    assert build_parser().parse_args(["encode", "a", "b"]).ghost_knots == 0
    with pytest.raises(SystemExit):
        build_parser().parse_args(["encode", "a", "b", "--ghost-knots", "2"])

    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    waeq_path = tmp_path / "pinned.waeq"
    common = ["--codec", "hybrid", "--hybrid-sub-codec", "spline_quantile", "--bits", "4", "--page-size", "256",
              "--trajectory-ratio", "0.5", "--device", "cpu", "--quiet", "--no-tokenizer"]
    assert cli_main(["encode", str(src_dir), str(waeq_path), "--pin-ends", *common]) == 0
    capsys.readouterr()
    assert cli_main(["inspect", str(waeq_path), "--json"]) == 0
    config = json.loads(capsys.readouterr().out)["codec_config"]
    assert config["pin_ends"] is True and "ghost_knots" not in config

    # Every group of the tiny model has four pages: two knots and two false ones would be as many
    # knots as pages, which is an interpolation and not a fit, so the encoder refuses it.
    with pytest.raises(ValueError, match="ghost_knots needs at most three fewer knots than samples"):
        cli_main(["encode", str(src_dir), str(tmp_path / "never.waeq"), "--ghost-knots", "1", *common])


def test_cli_takes_the_entropy_levels_codec_and_its_rate(tmp_path: Path, capsys, tiny_hf_llama_factory) -> None:
    config = _codec_config(build_parser().parse_args(
        ["encode", "a", "b", "--hybrid-sub-codec", "entropy_levels", "--code-bits", "4.219"]))
    assert (config.hybrid_sub_codec, config.bits, config.code_bits) == ("entropy_levels", 4, 4.219)
    assert _codec_config(build_parser().parse_args(["encode", "a", "b"])).code_bits == 0.0
    assert build_parser().parse_args(["encode", "a", "b", "--codec", "entropy_levels"]).codec == "entropy_levels"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["encode", "a", "b", "--hybrid-sub-codec", "no_such_codec"])

    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    waeq_path = tmp_path / "entropy.waeq"
    # the archive carries its tokenizer, so generate needs nothing but the archive
    assert cli_main(["encode", str(src_dir), str(waeq_path), "--hybrid-sub-codec", "entropy_levels", "--code-bits", "4.219",
                     "--page-size", "256", "--device", "cpu", "--quiet"]) == 0
    capsys.readouterr()
    assert cli_main(["inspect", str(waeq_path), "--json"]) == 0
    config = json.loads(capsys.readouterr().out)["codec_config"]
    assert config["hybrid_sub_codec"] == "entropy_levels" and config["code_bits"] == 4.219
    assert cli_main(["generate", str(waeq_path), "--prompt", "once upon a time", "--max-new-tokens", "2",
                     "--greedy", "--device", "cpu", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["generated_tokens"] > 0
    assert cli_main(["eval", str(src_dir), str(waeq_path), "--text", "once upon a time the fox ran fast through the forest",
                     "--device", "cpu", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["mean_logit_cos"] > 0.9
    assert cli_main(["verify", str(src_dir), str(waeq_path), "--json", "--device", "cpu"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows and all(row["misplaced"] == [] for row in rows)


@pytest.mark.parametrize("compensate", ["none", "gptq"])
def test_cli_encode_without_metrics_prints_the_summary_it_has(tmp_path: Path, capsys, tiny_hf_llama_factory,
                                                             compensate: str) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    text_file = tmp_path / "calib.txt"
    text_file.write_text("once upon a time the fox ran fast through the forest. " * 80, encoding="utf-8")
    args = ["encode", str(src_dir), str(tmp_path / "no_metrics.waeq"), "--skip-metrics", "--device", "cpu", "--quiet"]
    if compensate == "gptq":
        args += ["--compensate", "gptq", "--calib-text-file", str(text_file), "--calib-samples", "2", "--calib-length", "32"]
    assert cli_main(args) == 0
    out = capsys.readouterr().out
    assert "Compression:" in out and "Global RMSE" not in out
    # the compensation's own summary is not a metric of the archive, and prints either way
    assert ("Compensation: gptq on 28 tensors" in out) == (compensate == "gptq")
    with WaeqReader(tmp_path / "no_metrics.waeq") as reader:
        assert reader.verify_checksum()


def test_cli_takes_the_curve_record_and_inspect_counts_it(tmp_path: Path, capsys, tiny_hf_llama_factory) -> None:
    args = build_parser().parse_args(["encode", "a", "b", "--curve-record", "67"])
    assert (args.curve_record, _codec_config(args).curve_record) == (67, 67)
    assert build_parser().parse_args(["encode", "a", "b"]).curve_record == 0
    # every record the benchmark measured is offered, and no other width is
    for width in OFFERED:
        assert build_parser().parse_args(["encode", "a", "b", "--curve-record", str(width)]).curve_record == width
    with pytest.raises(SystemExit):
        build_parser().parse_args(["encode", "a", "b", "--curve-record", "68"])

    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    # page_size 64: the tiny model's wide matrices then hold the 128 pages that clear the 103
    # where a 67-bit record starts to pay (the narrow k/v projections fall back to their knots)
    common = ["--codec", "hybrid", "--hybrid-sub-codec", "spline_quantile", "--num-knots", "8",
              "--bits", "4", "--page-size", "64", "--device", "cpu", "--quiet"]
    waeq_path = tmp_path / "record.waeq"
    assert cli_main(["encode", str(src_dir), str(waeq_path), "--curve-record", "67", *common]) == 0
    out = capsys.readouterr().out
    assert "Curve record: 67 bits a page on" in out and "saved against float16 knots" in out

    assert cli_main(["inspect", str(waeq_path), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    record = info.pop("curve_record")
    assert record["widths"] == [67] and record["curves"] == [64]
    assert record["blobs"] > 0 and record["saved_bytes"] > 0
    assert info["codec_config"]["curve_record"] == 67

    # the record archive still decodes against its source
    assert cli_main(["verify", str(src_dir), str(waeq_path), "--json", "--device", "cpu"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows and all(row["misplaced"] == [] for row in rows)

    # without the flag: no record anywhere in the summary or the manifest
    plain_path = tmp_path / "plain.waeq"
    assert cli_main(["encode", str(src_dir), str(plain_path), *common]) == 0
    assert "Curve record" not in capsys.readouterr().out
    assert cli_main(["inspect", str(plain_path), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["curve_record"] is None and "curve_record" not in info["codec_config"]
