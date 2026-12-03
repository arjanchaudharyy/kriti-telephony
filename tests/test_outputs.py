"""Check the committed per-segment benchmark outputs that eval/score.py reads."""
import json
from pathlib import Path

import pytest

from _extract import REPO

OUT = REPO / "benchmark" / "outputs"
NEPTEL = sorted(p for p in OUT.glob("*.json") if "fleurs" not in p.name)
FLEURS = sorted(OUT.glob("*fleurs*.json"))


def test_outputs_exist() -> None:
    assert len(NEPTEL) >= 5 and FLEURS


@pytest.mark.parametrize("path", NEPTEL, ids=lambda p: p.name)
def test_neptel_output_schema(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(rows, list) and rows
    segs = [r["seg"] for r in rows]
    assert len(segs) == len(set(segs)), "duplicate segment ids"
    for r in rows:
        assert set(r) >= {"seg", "text"}
        assert r["seg"].endswith(".wav")
        assert isinstance(r["text"], str)


@pytest.mark.parametrize("path", FLEURS, ids=lambda p: p.name)
def test_fleurs_output_schema(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(rows, list) and rows
    for r in rows:
        assert set(r) == {"file", "text"}
        assert r["file"].endswith(".wav") and isinstance(r["text"], str)
