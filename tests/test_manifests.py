"""Tests for manifest building in train/v2.

- prep_iv.py: IndicVoices parquet rows -> NeMo manifest rows (clean(), do())
- prep_tel.py: phone-line simulation row rewrite (tel())
- build_manifest.py: train/dev manifest mix (run whole, with its /home paths
  redirected to tmp files)
"""
import ast
import builtins
import io
import json
import os
import random
import re
import runpy
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from _extract import REPO, load_defs

# ---------------------------------------------------------------- prep_iv.clean


def _clean() -> Any:
    return load_defs("train/v2/prep_iv.py", ["TAG", "clean"], re=re)["clean"]


@pytest.mark.parametrize("raw,expected", [
    ("<noise> नमस्ते [laugh]  हजुर", "नमस्ते हजुर"),
    ("म <inaudible>घर</inaudible> जान्छु", "म घर जान्छु"),
    ("  धेरै   ठाउँ \n\t  ", "धेरै ठाउँ"),
    ("[music]", ""),
    ("", ""),
    (None, ""),
])
def test_clean_strips_tags_and_whitespace(raw: Any, expected: str) -> None:
    assert _clean()(raw) == expected


# ---------------------------------------------------------------- prep_iv.do


class FakeTable:
    def __init__(self, rows: List[Dict[str, Any]]) -> None:
        self.rows = rows

    def to_pylist(self) -> List[Dict[str, Any]]:
        return self.rows


def _iv_row(**over: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "verification_report": "{'decision': 'accept'}",
        "duration": 3.0,
        "normalized": "<noise> नमस्ते हजुर",
        "text": "raw text",
        "audio_filepath": {"bytes": b"stereo"},
        "speaker_id": "spk1",
        "scenario": "read",
    }
    row.update(over)
    return row


def _run_do(fname: str, rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, int]]]:
    written: List[Tuple[str, int]] = []

    def read(buf: io.BytesIO, dtype: str) -> Tuple[Any, int]:
        data = buf.read()
        if data == b"broken":
            raise RuntimeError("bad audio")
        if data == b"stereo":
            return np.ones((32000, 2), dtype=np.float32), 16000
        return np.ones(16000 * 3, dtype=np.float32), 16000

    def write(path: str, a: Any, sr: int) -> None:
        assert a.ndim == 1
        written.append((path, sr))

    sf = types.SimpleNamespace(read=read, write=write)
    pq = types.SimpleNamespace(read_table=lambda f: FakeTable(rows))
    ns = load_defs("train/v2/prep_iv.py", ["TAG", "clean", "do"], re=re, ast=ast, os=os, io=io,
                   sf=sf, pq=pq, OUT="/out")
    return ns["do"](fname), written


def test_do_builds_manifest_row() -> None:
    rows, written = _run_do("/data/train-00001.parquet", [_iv_row()])
    assert written == [("/out/train-00001_0.wav", 16000)]
    assert rows == [{
        "audio_filepath": "/out/train-00001_0.wav", "duration": 2.0, "text": "नमस्ते हजुर",
        "lang": "ne", "split": "train", "speaker": "spk1", "scenario": "read", "decision": "accept",
    }]


def test_do_detects_valid_split_and_text_fallback() -> None:
    rows, _ = _run_do("/data/valid-00000.parquet", [_iv_row(normalized=None, text="[x] पाठ")])
    assert rows[0]["split"] == "valid" and rows[0]["text"] == "पाठ"


@pytest.mark.parametrize("over", [
    {"verification_report": "{'decision': 'reject'}"},
    {"verification_report": "{'decision': 'rejected'}"},
    {"verification_report": "{'decision': 'bad'}"},
    {"duration": 0.5},
    {"duration": 30},
    {"duration": None},
    {"normalized": "<noise> [music]"},
    {"audio_filepath": {"bytes": b"broken"}},
])
def test_do_filters_rows(over: Dict[str, Any]) -> None:
    rows, written = _run_do("/data/train-00001.parquet", [_iv_row(**over)])
    assert rows == [] and written == []


def test_do_accepts_missing_or_non_dict_report() -> None:
    rows, _ = _run_do("/data/train-00001.parquet", [
        _iv_row(verification_report=None, audio_filepath={"bytes": b"mono"}),
        _iv_row(verification_report="not a dict", audio_filepath={"bytes": b"mono"}),
    ])
    assert [r["decision"] for r in rows] == ["", ""]
    assert [r["audio_filepath"] for r in rows] == ["/out/train-00001_0.wav", "/out/train-00001_1.wav"]
    assert rows[0]["duration"] == 3.0


# ---------------------------------------------------------------- prep_tel.tel


def _tel(fail: bool = False) -> Tuple[Any, List[List[str]], List[str]]:
    runs: List[List[str]] = []
    removed: List[str] = []

    def run(cmd: List[str], check: bool) -> None:
        assert check is True
        runs.append(cmd)
        if fail:
            raise RuntimeError("ffmpeg failed")

    subprocess = types.SimpleNamespace(run=run)
    fake_os = types.SimpleNamespace(path=os.path, remove=removed.append)
    rnd = random.Random(7)
    ns = load_defs("train/v2/prep_tel.py", ["CODECS", "tel"], random=rnd, os=fake_os,
                   subprocess=subprocess, OUT="/tel")
    return ns["tel"], runs, removed


def test_tel_rewrites_row_and_runs_ffmpeg() -> None:
    tel, runs, removed = _tel()
    src = {"audio_filepath": "/iv/clip_7.wav", "duration": 2.5, "text": "नमस्ते"}
    out = tel(src)
    codec = out["codec"]
    assert codec in {"gsm", "mulaw", "alaw", "g726", "opus"}
    assert out["audio_filepath"] == f"/tel/clip_7_{codec}.wav"
    assert out["text"] == "नमस्ते" and out["duration"] == 2.5
    assert src["audio_filepath"] == "/iv/clip_7.wav"          # input row not mutated
    first, second = runs
    assert first[first.index("-i") + 1] == "/iv/clip_7.wav"
    assert "highpass=f=300,lowpass=f=3400" in first[first.index("-af") + 1]
    assert "8000" in first
    assert second[-1] == out["audio_filepath"]
    assert second[second.index("-ar") + 1] == "16000"
    assert removed == [first[-1]] and first[-1].startswith("/dev/shm/clip_7.")


def test_tel_returns_none_on_ffmpeg_failure() -> None:
    tel, _, _ = _tel(fail=True)
    assert tel({"audio_filepath": "/iv/clip.wav"}) is None


# ---------------------------------------------------------------- build_manifest.py


def _jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_build_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                        capsys: pytest.CaptureFixture[str]) -> None:
    _jsonl(tmp_path / "iv_train.json", [
        {"audio_filepath": "/ivwav/a_0.wav", "duration": 2.0, "text": "क", "speaker": "s"},
        {"audio_filepath": "/ivwav/b_1.wav", "duration": 3.0, "text": "ख"},
    ])
    _jsonl(tmp_path / "iv_train_tel.json", [
        {"audio_filepath": "/ivtel/a_0_gsm.wav", "duration": 2.0, "text": "क", "codec": "gsm"},
    ])
    _jsonl(tmp_path / "mixed_train.json", [
        {"audio_filepath": "/mix/m.wav", "duration": 4.0, "text": "<unk> ग <unk>"},
    ])
    _jsonl(tmp_path / "iv_valid_tel.json", [
        {"audio_filepath": f"/ivtel/v{i}.wav", "duration": 1.0, "text": "v"} for i in range(805)
    ])
    mapping = {
        "/home/rani_beat/iv_train.json": tmp_path / "iv_train.json",
        "/home/rani_beat/iv_train_tel.json": tmp_path / "iv_train_tel.json",
        "/home/kriti/manifests/mixed_train.json": tmp_path / "mixed_train.json",
        "/home/rani_beat/iv_valid_tel.json": tmp_path / "iv_valid_tel.json",
        "/home/rani_beat/train_v2.json": tmp_path / "train_v2.json",
        "/home/rani_beat/dev_v2.json": tmp_path / "dev_v2.json",
    }
    real_open = builtins.open

    def fake_open(file: Any, *a: Any, **k: Any) -> Any:
        if isinstance(file, str) and file.startswith("/home/"):
            file = str(mapping[file])
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    runpy.run_path(str(REPO / "train/v2/build_manifest.py"), run_name="__main__")
    monkeypatch.setattr(builtins, "open", real_open)

    train = _read_jsonl(tmp_path / "train_v2.json")
    paths = sorted(r["audio_filepath"] for r in train)
    # Phone copy replaces clip a; clip b has none so the clean copy stays; mixed rows appear twice.
    assert paths == ["/ivtel/a_0_gsm.wav", "/ivwav/b_1.wav", "/mix/m.wav", "/mix/m.wav"]
    assert all(set(r) == {"audio_filepath", "duration", "text", "lang"} for r in train)
    assert all(r["lang"] == "ne" for r in train)
    assert [r["text"] for r in train if r["audio_filepath"] == "/mix/m.wav"] == ["ग", "ग"]

    dev = _read_jsonl(tmp_path / "dev_v2.json")
    assert len(dev) == 800
    assert len({r["audio_filepath"] for r in dev}) == 800

    out = capsys.readouterr().out
    assert out.strip() == "train 4 hours 0.0 tel 1"
