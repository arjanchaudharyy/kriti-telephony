"""Tests for silence-based audio chunking.

- chunk_silence() from benchmark/cut_neptel_segments.py (NepTel segment cutter)
- chunks() from train/v2/prep_extra2.py (YODAS / parliament clip splitter)

Both scripts read hard-coded data paths at import time, so the functions are
extracted from source. librosa is replaced by a stub that returns fixed
non-silent intervals; the merge / split logic under test is the script's own.
"""
import types
from typing import Any, List, Tuple

import numpy as np
import pytest

from _extract import load_defs

SR = 1000  # small sample rate keeps the fixtures readable


def _chunk_silence() -> Any:
    return load_defs("benchmark/cut_neptel_segments.py", ["SR", "chunk_silence"], np=np)["chunk_silence"]


def test_chunk_silence_module_rate_is_16k() -> None:
    assert load_defs("benchmark/cut_neptel_segments.py", ["SR"])["SR"] == 16000


def test_chunk_silence_cuts_at_last_silence_before_cap() -> None:
    y = np.ones(12 * SR, dtype=np.float32)
    y[3000:4000] = 0.0   # silent frames 30..39
    y[8000:8500] = 0.0   # silent frames 80..84
    got = _chunk_silence()(y, sr=SR, max_s=5.0, min_s=1.0, win_ms=100)
    assert got == [(0, 3900), (3900, 8400), (8400, 12000)]


def test_chunk_silence_hard_cut_without_silence() -> None:
    y = np.ones(12 * SR, dtype=np.float32)
    got = _chunk_silence()(y, sr=SR, max_s=5.0, min_s=1.0, win_ms=100)
    assert got == [(0, 5000), (5000, 10000), (10000, 12000)]


def test_chunk_silence_short_audio_is_one_chunk() -> None:
    y = np.ones(3 * SR, dtype=np.float32)
    assert _chunk_silence()(y, sr=SR, max_s=5.0, min_s=1.0, win_ms=100) == [(0, 3000)]


def test_chunk_silence_ignores_silence_before_min_length() -> None:
    y = np.ones(12 * SR, dtype=np.float32)
    y[200:500] = 0.0     # silence at 0.2-0.5 s is before min_s=1.0, so it is not a cut point
    got = _chunk_silence()(y, sr=SR, max_s=5.0, min_s=1.0, win_ms=100)
    assert got[0] == (0, 5000)


def test_chunk_silence_covers_signal_without_gaps() -> None:
    rng = np.random.default_rng(0)
    y = rng.uniform(-1, 1, 30 * SR).astype(np.float32)
    y[7000:7600] = 0.0
    y[19000:19300] = 0.0
    got = _chunk_silence()(y, sr=SR, max_s=8.0, min_s=1.0, win_ms=100)
    assert got[0][0] == 0 and got[-1][1] == len(y)
    for (a, b), (c, _) in zip(got, got[1:]):
        assert b == c and b > a
    assert all((b - a) <= 8 * SR for a, b in got)


def _chunks(intervals: List[Tuple[int, int]]) -> Any:
    calls: List[Any] = []

    def split(a: Any, top_db: int, frame_length: int, hop_length: int) -> List[Tuple[int, int]]:
        calls.append((top_db, frame_length, hop_length))
        return intervals

    librosa = types.SimpleNamespace(effects=types.SimpleNamespace(split=split))
    fn = load_defs("train/v2/prep_extra2.py", ["chunks"], librosa=librosa)["chunks"]
    return fn, calls


def test_chunks_passes_split_settings() -> None:
    fn, calls = _chunks([(0, 3000)])
    fn(np.zeros(3000), SR)
    assert calls == [(35, 1024, 256)]


def test_chunks_merges_close_intervals() -> None:
    fn, _ = _chunks([(0, 1000), (1500, 3000)])     # gap 0.5 s < 1 s, span 3 s <= 16 s
    assert fn(None, SR) == [(0, 3000)]


def test_chunks_keeps_far_intervals_apart() -> None:
    fn, _ = _chunks([(0, 2500), (4000, 6500)])     # gap 1.5 s
    assert fn(None, SR) == [(0, 2500), (4000, 6500)]


def test_chunks_respects_16s_merge_cap() -> None:
    fn, _ = _chunks([(0, 10000), (10500, 17000)])  # merged span would be 17 s
    assert fn(None, SR) == [(0, 10000), (10500, 17000)]


def test_chunks_drops_clips_under_2s() -> None:
    fn, _ = _chunks([(0, 1500), (5000, 8000)])
    assert fn(None, SR) == [(5000, 8000)]


def test_chunks_splits_long_runs_into_16s_pieces() -> None:
    fn, _ = _chunks([(0, 40000)])                  # 40 s of speech
    assert fn(None, SR) == [(0, 16000), (16000, 32000), (32000, 40000)]


def test_chunks_remainder_up_to_18s_stays_whole() -> None:
    fn, _ = _chunks([(0, 33000)])                  # 33 s -> 16 s piece, then 17 s (not > 18) kept whole
    assert fn(None, SR) == [(0, 16000), (16000, 33000)]


def test_chunks_empty() -> None:
    fn, _ = _chunks([])
    assert fn(None, SR) == []


@pytest.mark.parametrize("dur_s", [18, 17])
def test_chunks_up_to_18s_is_not_split(dur_s: int) -> None:
    fn, _ = _chunks([(0, dur_s * SR)])
    assert fn(None, SR) == [(0, dur_s * SR)]
