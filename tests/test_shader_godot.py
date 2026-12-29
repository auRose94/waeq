"""What a Godot project takes from this package, the tokenizer it reads an archive with, and the
model it runs.

``export_godot`` writes a project its shaders, its curve axis and the tables NFC takes. The
tokenizer itself is GDScript, and the only thing that can hold it to the tokenizers library it
stands in for is Godot: those tests run it headless, on tokenizers made here and on those in a
Hugging Face cache, and skip where Godot is not installed. A model needs a rendering device,
which Godot has none of without a display: the example's own script runs beside this runtime's
own model where there is one.
"""
from __future__ import annotations

import glob
import json
import os
import random
import shutil
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from waeq.shader.export import NFC, SYLLABLES, export_godot, nfc_tables

PROJECT = Path(__file__).resolve().parents[1] / "examples" / "godot"


def _find_godot() -> str | None:
    """`godot`, as a package manager or CI names it. WinGet on Windows keeps the version in the
    executable's name and puts its folder on the PATH, so `Godot_*_win64.exe` is taken from the
    first folder of the PATH that has one; the console launcher beside it is not, as a run's
    output is read from a pipe. None where there is neither."""
    found = shutil.which("godot")
    if found is not None:
        return found
    for folder in os.get_exec_path():
        named = sorted(glob.glob(os.path.join(folder, "Godot*_win64.exe")))
        if named:
            return named[0]
    return None


GODOT = _find_godot()
requires_godot = pytest.mark.skipif(GODOT is None, reason="godot is not installed")


@pytest.fixture(scope="session", autouse=True)
def godot_class_cache() -> None:
    """A fresh checkout has no `.godot/`, and without the class cache Godot builds there it does
    not know the scripts' `class_name`s: every script that names WaeqModel or WaeqTokenizer
    fails to parse. One headless import builds it before anything here launches Godot; no window
    is opened, and where Godot is not installed or the cache stands nothing is done."""
    if GODOT is None or (PROJECT / ".godot" / "global_script_class_cache.cfg").exists():
        return
    done = subprocess.run(
        [GODOT, "--headless", "--path", str(PROJECT), "--import"], capture_output=True, text=True, timeout=600
    )
    assert (PROJECT / ".godot" / "global_script_class_cache.cfg").exists(), done.stdout + done.stderr


# the splits a byte-level BPE comes in: Qwen's, Llama 3's, and the pattern GPT-2's byte level carries
QWEN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
LLAMA = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
SPECIAL = ["<|endoftext|>", "<|im_start|>"]
CACHED = [("Qwen--Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"), ("Qwen--Qwen3-0.6B", "Qwen3-0.6B"), ("HuggingFaceTB--SmolLM2-360M-Instruct", "SmolLM2-360M-Instruct")]

# what a game might be given: prose, code, digits in their forms, every kind of space, other
# scripts, emoji, the byte alphabet's own characters, and its last ones
TEXTS = [
    "The capital of France is", "Hello, world!  How are you?\n\nI'm fine — thanks.",
    "def f(x):\n    return x**2 + 1  # a comment", "日本語のテキストと emoji 😊 mixed together", "a",
    " leading and trailing ", "1234567890 3.14159", "I'M FINE, don'T, it's", "1,000,000 2024-01-31 -42 +7 0xFF 1e9",
    "٣ ½ ² Ⅻ 𝟙 ①", " ", "  ", "\n", "\r\n", "\r", "\t", "a\n\nb", "a  \n  b", " \xa0 ", "\u200b", "\ufeff", "\u202f",
    "a\u3000b", "café\u00a0:", "x\u202fy", "\u2003\u00a0\u3000", "\u0085\u1680", "日本\u3000語　です",
    "中文测试 한국어 텍스트 Ελληνικά русский العربية עברית हिन्दी ไทย Tiếng Việt",
    "¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿", "Ǆǅǆ", "क़ क़", "😀 😃 👍🏽 👨‍👩‍👧‍👦 🇯🇵 🏳️‍🌈 ❤️",
    "x = a[i] * (b + c) // d", '<div class="a">&amp;</div>', "https://example.com/path?q=1&r=2#frag",
    "C:\\Users\\name\\file.txt", "a" * 300, "ab" * 400, "\x07\x1f\x7f\x01\x02", "ÿÿÿ", "\ud7a3\ud7a3", "荒 キ ツ", "",
]
CORPUS = """The capital of France is Paris, and the capital of Japan is Tokyo.
def f(x):
    return x**2 + 1  # a comment
Hello, world! How are you? I'm fine, thanks.
The quick brown fox jumps over the lazy dog. 12345 67.89 1,000,000
Éclair café 日本語 😀 Ελληνικά русский текст
a b c d e f g h i j k l m n o p q r s t u v w x y z
""".splitlines() * 20


def _godot(*args: str) -> tuple[dict, str]:
    """The RESULT line of a headless Godot run, and all it printed."""
    done = subprocess.run(
        [GODOT, "--headless", "--path", str(PROJECT), "--script", "res://tests/tokenizer_check.gd", "--", *args],
        capture_output=True, text=True, timeout=600,
    )
    printed = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in printed, printed
    line = next((out[7:] for out in done.stdout.splitlines() if out.startswith("RESULT ")), None)
    assert line is not None, printed
    return json.loads(line), printed


def _godot_model(archive: Path, *args: str) -> tuple[dict, str]:
    """The RESULT line of the example's own model script on an archive, and all it printed. The
    script goes through the display, since it needs a rendering device, and is skipped where
    there is none. A script that errors before it quits never ends, so a run is given a time
    limit. The text the script made holds control characters as they are, and it is the last
    thing on the line, so it is cut off there before the rest is read."""
    done = subprocess.run(
        [GODOT, "--path", str(PROJECT), "--script", "res://tests/run_model.gd", "--", "--archive", str(archive), *args],
        capture_output=True, text=True, timeout=180,
    )
    printed = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in printed, printed
    line = next((out[7:] for out in done.stdout.splitlines() if out.startswith("RESULT ")), None)
    assert line is not None, printed
    if "no rendering device" in line:
        pytest.skip(f"Godot has no rendering device here: {line}")
    assert '"error"' not in line, printed
    at = line.find(',"text":')
    return json.loads(line[:at] + "}" if at >= 0 else line), printed


def _cases(tokenizer, directory: Path) -> tuple[Path, int]:
    """What the library makes of the strings, with each added token alone, in a word and twice
    over: the ids with the special tokens a template lays round them and without, and what the
    first read back as with those left out."""
    texts = list(TEXTS)
    for entry in tokenizer.get_added_tokens_decoder().values():
        texts.extend([entry.content, "x" + entry.content + "y", entry.content + entry.content])
    cases = []
    for text in texts:
        ids = tokenizer.encode(text).ids
        cases.append({
            "text": text, "ids": ids, "alone": tokenizer.encode(text, add_special_tokens=False).ids,
            "read": tokenizer.decode(ids, skip_special_tokens=True),
        })
    path = directory / "cases.json"
    path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    return path, len(cases)


def _bpe(
    pre_tokenizer, directory: Path, *, normalizer=None, template=None, learner="every byte", merges="as saved", unknown=None, fuse=False
) -> Path:
    """A byte-level BPE trained on a few lines, written as tokenizer.json: small enough to be
    made here, and with merges of its own. `template` is the lay-out its post-processor gives a
    prompt, Llama 3's for one. `unknown` names an unknown token, kept in the vocabulary."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers as pre, processors, trainers

    tokenizer = Tokenizer(models.BPE(unk_token=unknown, fuse_unk=fuse))
    tokenizer.pre_tokenizer, tokenizer.normalizer, tokenizer.decoder = pre_tokenizer, normalizer, decoders.ByteLevel()
    alphabet = {"initial_alphabet": pre.ByteLevel.alphabet()} if learner == "every byte" else {}
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=SPECIAL + ([unknown] if unknown else []), show_progress=False, **alphabet)
    # one that saw only these ASCII lines never learns the rest of the bytes, nor a double quote:
    # SmolLM2's own vocabulary lacks 21 of them
    tokenizer.train_from_iterator([line for line in CORPUS if learner == "every byte" or line.isascii()], trainer=trainer)
    tokenizer.add_tokens(["<|tool|>"])
    if template:
        # as Llama 3's file has it: the template, then a byte level that moves offsets only
        tokenizer.post_processor = processors.Sequence([
            processors.TemplateProcessing(
                single=template, pair=template + " $B", special_tokens=[(token, tokenizer.token_to_id(token)) for token in SPECIAL]
            ),
            processors.ByteLevel(),
        ])
    written = json.loads(tokenizer.to_str())
    if merges == "as an older file wrote them":
        written["model"]["merges"] = [merge if isinstance(merge, str) else " ".join(merge) for merge in written["model"]["merges"]]
    path = directory / "tokenizer.json"
    path.write_text(json.dumps(written, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def nfc_written() -> Path:
    """The tables in the project's generated folder, as the export writes them now."""
    (PROJECT / "waeq" / "generated").mkdir(parents=True, exist_ok=True)
    path = PROJECT / "waeq" / "generated" / NFC
    path.write_text(json.dumps(nfc_tables(), separators=(",", ":")))
    return path


# The tables, which need no Godot


def _composed(text: str, tables: dict) -> str:
    """The rule the GDScript follows, said here: down to the last, the marks of a run in order,
    then joined where two make a third, with nothing of as high a class left standing between."""
    apart, classes = tables["apart"], tables["classes"]
    pairs = {tuple(map(int, pair.split())): whole for pair, whole in tables["pairs"].items()}
    points = [part for point in map(ord, text) for part in apart.get(point, [point])]
    ordered, run = [], []
    for point in points:
        if classes.get(point, 0):
            run.append(point)
        else:
            ordered.extend(sorted(run, key=lambda mark: classes[mark]))
            ordered.append(point)
            run.clear()
    ordered.extend(sorted(run, key=lambda mark: classes[mark]))
    out, starter, between = [], -1, 0
    for point in ordered:
        kind = classes.get(point, 0)
        joined = -1
        if starter >= 0 and (len(out) == starter + 1 or kind > between):
            joined = pairs.get((out[starter], point), -1)
            lead, vowel, syllable, trailing = out[starter] - 0x1100, point - 0x1161, out[starter] - 0xAC00, point - 0x11A7
            if joined < 0 and len(out) == starter + 1:
                if 0 <= lead < 19 and 0 <= vowel < 21:
                    joined = 0xAC00 + (lead * 21 + vowel) * 28
                elif 0 <= syllable < 11172 and syllable % 28 == 0 and 0 < trailing <= 27:
                    joined = out[starter] + trailing
        if joined >= 0:
            out[starter] = joined
        else:
            starter = len(out) if kind == 0 else starter
            out.append(point)
            between = kind
    return "".join(map(chr, out))


def test_the_nfc_tables_say_what_unicode_says() -> None:
    """Each table against unicodedata: what a character is made of, a mark's class, and which
    two make a third, where NFC makes it and only there."""
    tables = nfc_tables()
    for point, full in tables["apart"].items():
        assert "".join(map(chr, full)) == unicodedata.normalize("NFD", chr(point)), hex(point)
    for point, kind in tables["classes"].items():
        assert kind == unicodedata.combining(chr(point)), hex(point)
    for pair, whole in tables["pairs"].items():
        first, second = map(int, pair.split())
        assert unicodedata.normalize("NFC", chr(first) + chr(second)) == chr(whole), pair
        assert unicodedata.combining(chr(first)) == 0, pair  # no pair begins with a mark
    devanagari = f"{0x915} {0x93C}"  # क and ़: NFC leaves them two, so they are no pair
    assert devanagari not in tables["pairs"] and 0x958 in tables["apart"]
    assert tables["pairs"][f"{0x112} {0x300}"] == 0x1E14  # made in two steps: the second joins the first
    assert not set(tables["apart"]) & set(SYLLABLES)
    assert tables["unicode"] == unicodedata.unidata_version


def test_the_nfc_tables_bring_every_character_back_to_its_own_form() -> None:
    """Unicode's: a character taken all the way down and put together again by the tables and
    the rule alone is NFC of it, for every character there is, and for sequences of marks."""
    tables = nfc_tables()
    marked = sorted({*tables["apart"], *tables["classes"], *(int(pair.split()[0]) for pair in tables["pairs"])})
    changed = [
        point for point in range(0x110000)
        if not 0xD800 <= point < 0xE000 and unicodedata.normalize("NFC", chr(point)) != chr(point)
    ]
    assert set(changed) <= set(tables["apart"])
    for point in marked + list(SYLLABLES)[::7] + [0x41, 0xE9]:
        if 0xD800 <= point < 0xE000:
            continue
        apart = unicodedata.normalize("NFD", chr(point))
        assert _composed(apart, tables) == unicodedata.normalize("NFC", chr(point)), hex(point)
        assert _composed("e" + apart + "s", tables) == unicodedata.normalize("NFC", "e" + apart + "s"), hex(point)
    random.seed(7)
    jamo = [0x1100, 0x1105, 0x1161, 0x1173, 0x11A8, 0x11C2, 0xAC00, 0xAC01, 0xAC08]
    for _ in range(20000):
        text = "".join(chr(random.choice(marked + jamo)) for _ in range(random.randint(1, 8)))
        assert _composed(text, tables) == unicodedata.normalize("NFC", text), [hex(ord(c)) for c in text]


# The tokenizer, in Godot


@requires_godot
@pytest.mark.parametrize("shape, older, learner, template, unknown, fuse", [
    ("qwen", False, "every byte", "", None, False), ("qwen", True, "every byte", "", None, False),
    ("llama3", False, "every byte", "<|endoftext|> $A", None, False), ("smollm", False, "every byte", "", None, False),
    ("gpt2", False, "every byte", "", None, False), ("digits_grouped", False, "every byte", "", None, False),
    ("whole", False, "every byte", "", None, False), ("qwen", False, "ascii only", "", None, False),
    ("llama3", False, "every byte", "<|im_start|> $A <|endoftext|>", None, False),
    ("qwen", False, "ascii only", "", "<unk>", False), ("qwen", False, "ascii only", "", "<unk>", True),
], ids=["qwen", "qwen-as-an-older-file-wrote-it", "llama3", "smollm", "gpt2", "digits-grouped", "no-split", "bytes-it-never-learnt", "wrapped-in-a-template", "an-unknown-token", "an-unknown-token-fused"])
def test_a_byte_level_bpe_encodes_as_the_library_does(
    tmp_path: Path, nfc_written: Path, shape: str, older: bool, learner: str, template: str, unknown: str | None, fuse: bool
) -> None:
    """A tokenizer made here in each shape there is, with merges of its own, special tokens and a
    plain added one, a template round the prompt or none, and an unknown token or none; some saw
    so little text that their vocabularies lack bytes, which are left out, or are the unknown
    token, as the library has them. The same ids for the same text, and the same text back, as
    the tokenizers library gives."""
    from tokenizers import Tokenizer, normalizers, pre_tokenizers as pre, Regex

    split = pre.Split(Regex(QWEN if shape == "qwen" else LLAMA), behavior="isolated")
    plain = pre.ByteLevel(add_prefix_space=False, use_regex=False)
    pattern = pre.ByteLevel(add_prefix_space=shape == "gpt2", use_regex=True)
    pre_tokenizer = {
        "qwen": pre.Sequence([split, plain]), "llama3": pre.Sequence([split, plain]),
        "smollm": pre.Sequence([pre.Digits(individual_digits=True), pattern]), "gpt2": pattern,
        "digits_grouped": pre.Sequence([pre.Digits(individual_digits=False), plain]), "whole": plain,
    }[shape]
    path = _bpe(
        pre_tokenizer, tmp_path, normalizer=normalizers.NFC() if shape == "qwen" else None,
        learner=learner, merges="as an older file wrote them" if older else "as saved", template=template, unknown=unknown, fuse=fuse,
    )
    cases, count = _cases(Tokenizer.from_file(str(path)), tmp_path)
    result, printed = _godot("--tokenizer", str(path), "--cases", str(cases))
    assert result == {"same": count, "total": count}, printed


@requires_godot
def test_the_tokenizers_of_models_in_a_hugging_face_cache(tmp_path: Path, nfc_written: Path) -> None:
    """The files as Qwen and SmolLM2 ship them: merges as strings and as pairs, a normaliser, a
    digits step, and, in SmolLM2's, a vocabulary that never learnt some bytes."""
    from tokenizers import Tokenizer

    checked = []
    for cache, name in CACHED:
        found = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{cache}/snapshots/*/tokenizer.json"))
        if not found:
            continue
        path = found[0]
        cases, count = _cases(Tokenizer.from_file(path), tmp_path)
        result, printed = _godot("--tokenizer", path, "--cases", str(cases))
        assert result == {"same": count, "total": count}, f"{name}: {printed}"
        checked.append(name)
    if not checked:
        pytest.skip("no tokenizer of Qwen2.5-1.5B, Qwen3-0.6B or SmolLM2-360M in the Hugging Face cache")


@requires_godot
@pytest.mark.parametrize("how, reason", [
    ("wordpiece", "another kind of tokenizer"), ("unigram", "another kind of tokenizer"),
    ("whitespace", "a pre-tokenizer step this does not know"), ("no_byte_level", "a BPE with no byte-level step"),
    ("lowercase", "a normaliser this does not know"), ("ignore_merges", "a BPE that leaves a word of its vocabulary whole"),
    ("metaspace", "a decoder this does not know"), ("bert_processing", "a post-processor this does not know"),
    ("text_twice", "a template this does not know: the text twice over"),
])
def test_what_is_not_understood_is_left_unread_and_said(tmp_path: Path, nfc_written: Path, how: str, reason: str) -> None:
    """Ids made from a file read halfway would be wrong, and quietly: such a file gives null,
    and the log says what in it was not read."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers as pre, processors, Regex

    byte = pre.ByteLevel(add_prefix_space=False, use_regex=False)
    split = pre.Split(Regex(QWEN), behavior="isolated")
    # made one at a time, so that what one refuses to be does not stop the others being made
    tokenizer, normalizer, pre_tokenizer = {
        "wordpiece": lambda: (Tokenizer(models.WordPiece(unk_token="[UNK]")), None, None),
        "unigram": lambda: (Tokenizer(models.Unigram(vocab=(("<unk>", 0.0),), unk_id=0)), None, None),
        "whitespace": lambda: (Tokenizer(models.BPE()), None, pre.Sequence([pre.Whitespace(), byte])),
        "no_byte_level": lambda: (Tokenizer(models.BPE()), None, split),
        "lowercase": lambda: (Tokenizer(models.BPE()), normalizers.Lowercase(), byte),
        "ignore_merges": lambda: (Tokenizer(models.BPE(ignore_merges=True)), None, byte),
        "metaspace": lambda: (Tokenizer(models.BPE()), None, byte),
        "bert_processing": lambda: (Tokenizer(models.BPE()), None, byte),
        "text_twice": lambda: (Tokenizer(models.BPE()), None, byte),
    }[how]()
    tokenizer.normalizer, tokenizer.pre_tokenizer = normalizer, pre_tokenizer
    tokenizer.add_tokens(SPECIAL)
    if how == "metaspace":
        tokenizer.decoder = decoders.Metaspace(replacement="_")
    elif how == "bert_processing":
        # tokenizers 0.23 renamed BertProcessing's second parameter from cls to cls_token: the
        # file is built with whichever of the two this tokenizers reads its signature with
        signature = processors.BertProcessing.__text_signature__ or ""
        second = "cls_token" if "cls_token" in signature else "cls"
        tokenizer.post_processor = processors.BertProcessing(
            sep=("<|endoftext|>", tokenizer.token_to_id("<|endoftext|>")),
            **{second: ("<|im_start|>", tokenizer.token_to_id("<|im_start|>"))},
        )
    elif how == "text_twice":
        tokenizer.post_processor = processors.TemplateProcessing(
            single="$A $A", pair="$A $B", special_tokens=[(token, tokenizer.token_to_id(token)) for token in SPECIAL]
        )
    path = tmp_path / "tokenizer.json"
    path.write_text(tokenizer.to_str(), encoding="utf-8")
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"text": "a", "ids": [], "read": ""}]), encoding="utf-8")
    result, printed = _godot("--tokenizer", str(path), "--cases", str(cases))
    assert result == {"unread": True} and "WaeqTokenizer: " + reason in printed, printed


@requires_godot
def test_the_composition_is_unicodedata_s(tmp_path: Path, nfc_written: Path) -> None:
    """Godot's own, on every character that comes apart or is a mark, set in a word too, on
    syllables and jamo, and on sequences of marks in every order."""
    tables = nfc_tables()
    strings = []
    for point in sorted({*tables["apart"], *tables["classes"]}):
        apart = unicodedata.normalize("NFD", chr(point))
        strings.extend([apart, "e" + apart + "s"])
    strings.extend(unicodedata.normalize("NFD", chr(point)) for point in SYLLABLES)
    strings.extend(["\u1100\u1161\u11a8\u11a8", "\u1100\u1161\u1161", "가\u11a8", "abc", "", "é", "é"])
    random.seed(11)
    jamo = [0x1100, 0x1161, 0x11A8, 0xAC00, 0xAC01, 0xAC08]
    for _ in range(20000):
        strings.append("".join(chr(random.choice(sorted(tables["classes"]) + jamo)) for _ in range(random.randint(1, 8))))
    asked, back = tmp_path / "in.json", tmp_path / "out.json"
    asked.write_text(json.dumps(strings, ensure_ascii=False), encoding="utf-8")
    result, printed = _godot("--compose", str(asked), "--out", str(back))
    assert result == {"composed": len(strings)}, printed
    for text, points in zip(strings, json.loads(back.read_text(encoding="utf-8"))):
        assert "".join(map(chr, points)) == unicodedata.normalize("NFC", text), [hex(ord(c)) for c in text]


# The model, in Godot

# the three codecs a model's pages come in
CODECS = [("spline_quantile", 6), ("quantile_curve", 4), ("entropy_levels", 4)]
# a prompt of 21 tokens: a chunk and five rows of another. The tiny checkpoint's tokenizer is a
# word level one, which Godot reads none of, so the script is given the prompt as ids.
PROMPT = [1, 5, 7, 8, 9, 3, 12] * 3
IDS = ",".join(map(str, PROMPT))


def _encoded(directory: Path, codec: str, bits: int, **options: object) -> Path:
    """The tiny Llama in an archive, its pages coded as asked, and the rest of its coding too."""
    from conftest import build_tiny_hf_llama_checkpoint
    from waeq.encoder import encode_safetensors_model
    from waeq.types import CodecConfig

    source = build_tiny_hf_llama_checkpoint(directory / "source", tied=True)
    archive = directory / "tiny.waeq"
    encode_safetensors_model(
        source, archive, CodecConfig(codec="hybrid", hybrid_sub_codec=codec, bits=bits, page_size=512, **options), device="cpu"
    )
    return archive


@requires_godot
@pytest.mark.parametrize("codec, bits", CODECS, ids=[codec for codec, _ in CODECS])
def test_the_project_runs_a_model_as_python_does(tmp_path: Path, codec: str, bits: int) -> None:
    """The example's own script on the tiny Llama, against this runtime on the same device: the
    logits of a prompt of more than one chunk, and the tokens that follow it, greedy from weights
    evaluated at load and sampled from pages evaluated anew by every step. Each of the three
    codecs is run: an entropy-coded page has metadata of its own, and the model once read a
    curve's from it and went on giving token 0 at every step."""
    from waeq.shader.model import ShaderCausalLM

    export_godot(PROJECT / "waeq" / "generated")
    archive = _encoded(tmp_path, codec, bits)
    # what is asked of the script, and what of the runtime
    asks = [
        (("--tokens", "12"), dict(max_new_tokens=12)),
        (
            ("--residency", "equations", "--tokens", "12", "--temperature", "0.8", "--top-k", "4", "--seed", "3"),
            dict(max_new_tokens=12, temperature=0.8, top_k=4, seed=3),
        ),
    ]
    with ShaderCausalLM.from_waeq(archive) as lm:
        logits = lm.logits(PROMPT)
        made = [lm.generate(PROMPT, **ask) for _, ask in asks]
    theirs, printed = _godot_model(archive, "--ids", IDS, "--logits")
    assert theirs["vocab"] == logits.shape[1], printed
    np.testing.assert_allclose(theirs["logits"], logits.ravel(), rtol=0, atol=1e-6, err_msg=printed)
    for (args, _), tokens in zip(asks, made):
        theirs, printed = _godot_model(archive, "--ids", IDS, *args)
        assert theirs["prompt_ids"] == PROMPT and theirs["ids"] == tokens, printed


@requires_godot
@pytest.mark.parametrize("codec, bits", CODECS, ids=[codec for codec, _ in CODECS])
def test_the_project_runs_a_model_under_pages_as_python_does(tmp_path: Path, codec: str, bits: int) -> None:
    """The example's own script on the tiny Llama held as pages, against this runtime on the same
    archive: nothing is expanded to float16 that the kernels can read without it, the levels of
    the rest are made once at load, and a step's matrix kernels take each weight from its page's
    level. The entropy-coded one has no levels to keep and falls back to expanded weights, and
    must still be right. Both must hold the same bytes apart from the archive: under pages only
    the levels, and the norms and the like, and no float16 matrix where pages are read."""
    from waeq.shader.model import ShaderCausalLM

    export_godot(PROJECT / "waeq" / "generated")
    archive = _encoded(tmp_path, codec, bits)
    with ShaderCausalLM.from_waeq(archive) as lm:
        weights_held = lm.weights_bytes
    with ShaderCausalLM.from_waeq(archive, residency="pages") as lm:
        logits = lm.logits(PROMPT)
        tokens = lm.generate(PROMPT, 12)
        held = lm.weights_bytes
    theirs, printed = _godot_model(archive, "--ids", IDS, "--logits", "--tokens", "12", "--residency", "pages")
    assert theirs["vocab"] == logits.shape[1], printed
    np.testing.assert_allclose(theirs["logits"], logits.ravel(), rtol=0, atol=1e-6, err_msg=printed)
    assert theirs["prompt_ids"] == PROMPT and theirs["ids"] == tokens, printed
    assert theirs["held_bytes"] == held, printed
    if codec != "entropy_levels":
        # the levels of the pages, not the float16 of the tensors
        assert held < weights_held, printed


@requires_godot
def test_the_project_runs_a_mixture_under_pages_as_python_does(tmp_path: Path) -> None:
    """The example's own script on a tiny Qwen3-MoE held as pages, where a layer's experts stay
    where they lie in the archive and a slot reads the pages of the expert its token chose
    through a table, against this runtime on the same archive: the logits of a prompt, the tokens
    that follow it, and the same bytes held apart from it."""
    from test_shader_models import MOE, _encode, _unstacked
    from transformers import Qwen3MoeConfig
    from waeq.shader.model import ShaderCausalLM

    export_godot(PROJECT / "waeq" / "generated")
    tiny = _encode(tmp_path, Qwen3MoeConfig(**MOE), make=_unstacked)
    with ShaderCausalLM.from_waeq(tiny.archive, residency="pages") as lm:
        logits = lm.logits(PROMPT)
        tokens = lm.generate(PROMPT, 12)
        held = lm.weights_bytes
    theirs, printed = _godot_model(tiny.archive, "--ids", IDS, "--logits", "--tokens", "12", "--residency", "pages")
    assert theirs["vocab"] == logits.shape[1], printed
    np.testing.assert_allclose(theirs["logits"], logits.ravel(), rtol=0, atol=1e-6, err_msg=printed)
    assert theirs["prompt_ids"] == PROMPT and theirs["ids"] == tokens, printed
    assert theirs["held_bytes"] == held, printed


@requires_godot
def test_the_project_expands_what_no_matrix_kernel_reads(tmp_path: Path) -> None:
    """The tiny Llama with its tensors of one dimension coded in pages too, as `--quantize-1d`
    keeps them, held as pages against this runtime on the same archive. Only a matrix is read
    from its pages: the gains of the norms are expanded to float16 all the same, as they are
    under weights, and what the two give is the same, down to the bytes held."""
    from waeq.shader.model import ShaderCausalLM

    export_godot(PROJECT / "waeq" / "generated")
    archive = _encoded(tmp_path, "spline_quantile", 6, keep_1d_fp16=False)
    with ShaderCausalLM.from_waeq(archive, residency="pages") as lm:
        logits = lm.logits(PROMPT)
        tokens = lm.generate(PROMPT, 12)
        held = lm.weights_bytes
    theirs, printed = _godot_model(archive, "--ids", IDS, "--logits", "--tokens", "12", "--residency", "pages")
    assert theirs["vocab"] == logits.shape[1], printed
    np.testing.assert_allclose(theirs["logits"], logits.ravel(), rtol=0, atol=1e-6, err_msg=printed)
    assert theirs["prompt_ids"] == PROMPT and theirs["ids"] == tokens, printed
    assert theirs["held_bytes"] == held, printed


@requires_godot
@pytest.mark.parametrize("residency", ["weights", "pages"])
def test_the_project_runs_a_model_whose_pages_keep_curve_records(tmp_path: Path, residency: str) -> None:
    """The example's own script on the wide Llama encoded with a curve record configured, where
    every matrix of the hybrid trajectory is a spline_quantile blob past the size where the
    record pays, against this runtime on the same archive: the logits of a prompt, and the tokens
    that follow it. Both decoders read the same records through the same kernel, and are held to
    give the same weights, to the bit: under weights as they are expanded, and under pages as the
    levels made from them once at load."""
    from test_shader import build_wide_hf_llama_checkpoint
    from waeq.container import WaeqReader
    from waeq.encoder import encode_safetensors_model
    from waeq.shader.model import ShaderCausalLM
    from waeq.types import CodecConfig

    export_godot(PROJECT / "waeq" / "generated")
    source = build_wide_hf_llama_checkpoint(tmp_path / "source", tied=True)
    out = tmp_path / "records.waeq"
    encode_safetensors_model(
        source, out, CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=4, page_size=512, curve_record=67), device="cpu"
    )
    with WaeqReader(out) as reader:
        kept = [
            name
            for name in reader.tensor_names
            if reader.lookup_member(name)[0].codec == "hybrid"
            and any("curve_record" in meta for meta in reader.lookup_member(name)[0].meta.get("sub_metas", ()))
        ]
    assert kept  # the archive does keep records
    with ShaderCausalLM.from_waeq(out, residency=residency) as lm:
        logits = lm.logits(PROMPT)
        tokens = lm.generate(PROMPT, 8)
    theirs, printed = _godot_model(out, "--ids", IDS, "--logits", "--tokens", "8", "--residency", residency)
    assert theirs["vocab"] == logits.shape[1], printed
    np.testing.assert_allclose(theirs["logits"], logits.ravel(), rtol=0, atol=1e-6, err_msg=printed)
    assert theirs["prompt_ids"] == PROMPT and theirs["ids"] == tokens, printed
