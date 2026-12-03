"""Tests for eval/score.py, the NepTel benchmark scorer."""
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

import score


def _identity(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------- wer (edit distance)

def test_wer_identical_is_zero() -> None:
    assert score.wer(["नमस्ते", "हजुर"], ["नमस्ते", "हजुर"]) == 0


def test_wer_counts_substitution() -> None:
    assert score.wer(["म", "घर", "जान्छु"], ["म", "स्कुल", "जान्छु"]) == 1


def test_wer_counts_insertion_and_deletion() -> None:
    assert score.wer(["a", "b", "c"], ["a", "x", "b", "c"]) == 1
    assert score.wer(["a", "b", "c"], ["a", "c"]) == 1


def test_wer_empty_sides() -> None:
    assert score.wer([], []) == 0
    assert score.wer(["a", "b", "c"], []) == 3
    assert score.wer([], ["a", "b"]) == 2


def test_wer_classic_levenshtein() -> None:
    # kitten -> sitting is 3 edits at character level.
    assert score.wer(list("kitten"), list("sitting")) == 3


def test_wer_is_symmetric_on_examples() -> None:
    a, b = ["एक", "दुई", "तीन", "चार"], ["दुई", "तीन", "पाँच"]
    assert score.wer(a, b) == score.wer(b, a) == 2


# ---------------------------------------------------------------- load_refs

def _write_refs(tmp_path: Path, segments: List[Dict[str, Any]]) -> str:
    p = tmp_path / "references.json"
    p.write_text(json.dumps({"segments": segments}, ensure_ascii=False), encoding="utf-8")
    return str(p)


def test_load_refs_skips_excluded_and_empty(tmp_path: Path) -> None:
    refs = _write_refs(tmp_path, [
        {"seg": "a.wav", "reference": "एक दुई", "dur_s": 2.0},
        {"seg": "b.wav", "reference": "तीन", "dur_s": 2.0, "excluded": True},
        {"seg": "c.wav", "reference": "", "dur_s": 2.0},
    ])
    assert score.load_refs(refs, _identity) == [{"seg": "a.wav", "ref": "एक दुई"}]


def test_load_refs_falls_back_to_chirp2(tmp_path: Path) -> None:
    refs = _write_refs(tmp_path, [{"seg": "a.wav", "chirp2": "हेलो सर", "dur_s": 3.0}])
    assert score.load_refs(refs, _identity) == [{"seg": "a.wav", "ref": "हेलो सर"}]


def test_load_refs_rate_gate(tmp_path: Path) -> None:
    refs = _write_refs(tmp_path, [
        {"seg": "ok.wav", "reference": " ".join(["w"] * 6), "dur_s": 1.0},     # exactly 6 w/s: kept
        {"seg": "fast.wav", "reference": " ".join(["w"] * 7), "dur_s": 1.0},   # 7 w/s: dropped
    ])
    assert [s["seg"] for s in score.load_refs(refs, _identity)] == ["ok.wav"]


def test_load_refs_missing_duration_uses_floor(tmp_path: Path) -> None:
    # dur_s missing or 0 -> 0.1 s floor, so any reference over 0.6 words is gated out.
    refs = _write_refs(tmp_path, [
        {"seg": "nodur.wav", "reference": "एक"},
        {"seg": "zero.wav", "reference": "एक", "dur_s": 0},
    ])
    assert score.load_refs(refs, _identity) == []


def test_load_refs_applies_normalizer(tmp_path: Path) -> None:
    refs = _write_refs(tmp_path, [{"seg": "a.wav", "reference": "Hello  World", "dur_s": 5.0}])
    assert score.load_refs(refs, str.lower) == [{"seg": "a.wav", "ref": "hello  world"}]


def test_load_refs_rate_uses_raw_text(tmp_path: Path) -> None:
    # The normalizer would shrink the text to 1 word, but the gate counts the raw 7 words.
    refs = _write_refs(tmp_path, [{"seg": "a.wav", "reference": " ".join(["w"] * 7), "dur_s": 1.0}])
    assert score.load_refs(refs, lambda t: "w") == []


# ---------------------------------------------------------------- load_normalizer + main

@pytest.fixture
def fake_nc_repo(tmp_path: Path) -> Any:
    """A stand-in NepaliConformer checkout with a trivial normalizer."""
    repo = tmp_path / "nepaliconformer"
    (repo / "asr").mkdir(parents=True)
    (repo / "benchmark").mkdir()
    (repo / "asr" / "nepali_normalize.py").write_text(
        "import re\n"
        "def normalize(t):\n"
        "    t = re.sub(r'[।,?!]', ' ', t)\n"
        "    return ' '.join(t.lower().split())\n",
        encoding="utf-8",
    )
    saved_path = list(sys.path)
    yield repo
    sys.path[:] = saved_path
    sys.modules.pop("nepali_normalize", None)


def test_load_normalizer_missing_repo_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        score.load_normalizer(str(tmp_path / "nope"))
    assert "git clone" in str(exc.value)


def test_load_normalizer_imports_official_module(fake_nc_repo: Path) -> None:
    normalize = score.load_normalizer(str(fake_nc_repo))
    assert normalize("नमस्ते,  हजुर।") == "नमस्ते हजुर"


def test_main_end_to_end(fake_nc_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                         capsys: pytest.CaptureFixture[str]) -> None:
    (fake_nc_repo / "benchmark" / "references.json").write_text(json.dumps({"segments": [
        {"seg": "s1.wav", "reference": "म घर जान्छु।", "dur_s": 2.0},
        {"seg": "s2.wav", "reference": "धन्यवाद हजुर", "dur_s": 2.0},
        {"seg": "s3.wav", "reference": "एक दुई तीन चार", "dur_s": 2.0},
        {"seg": "gone.wav", "reference": "हटाइएको", "dur_s": 2.0, "excluded": True},
    ]}, ensure_ascii=False), encoding="utf-8")
    hyp = tmp_path / "hyp.json"
    hyp.write_text(json.dumps([
        {"seg": "s1.wav", "text": "म <breath> घर जान्छु"},  # <breath> dropped: 0 errors
        {"seg": "s2.wav", "text": "धन्यवाद सर"},           # 1 substitution
        {"seg": "gone.wav", "text": "anything"},           # excluded: not scored
        # s3 missing: 4 deletions
    ], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["score.py", "--hyp", str(hyp), "--nc-repo", str(fake_nc_repo)])
    score.main()
    out = capsys.readouterr().out
    # 5 errors over 9 reference words.
    assert out.strip() == "WER 55.56   (scored 3 segments, 9 reference words)"


def test_main_explicit_refs_path(fake_nc_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    refs = _write_refs(tmp_path, [{"seg": "a.wav", "reference": "एक दुई", "dur_s": 1.0}])
    hyp = tmp_path / "hyp.json"
    hyp.write_text(json.dumps([{"seg": "a.wav", "text": "एक दुई"}], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["score.py", "--hyp", str(hyp), "--refs", refs,
                                      "--nc-repo", str(fake_nc_repo)])
    score.main()
    assert capsys.readouterr().out.startswith("WER 0.00 ")
