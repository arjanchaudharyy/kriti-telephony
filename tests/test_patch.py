"""Tests for train/v2/patch.py (beam-search patch for the multilingual Kriti fork)."""
import sys
import types
from typing import Any, Dict, Iterator, List

import pytest

import patch as patch_mod


class FakeBeamRNNTInfer:
    def __call__(self, *a: Any, **k: Any) -> Any:
        return ("called", a, k)


@pytest.fixture
def fake_nemo(monkeypatch: pytest.MonkeyPatch) -> Iterator[type]:
    """Install a minimal nemo.collections.asr.parts.submodules.rnnt_beam_decoding."""
    cls = type("BeamRNNTInfer", (FakeBeamRNNTInfer,), {})
    names = ["nemo", "nemo.collections", "nemo.collections.asr", "nemo.collections.asr.parts",
             "nemo.collections.asr.parts.submodules"]
    mods = {n: types.ModuleType(n) for n in names}
    beam = types.ModuleType("nemo.collections.asr.parts.submodules.rnnt_beam_decoding")
    setattr(beam, "BeamRNNTInfer", cls)
    setattr(mods["nemo.collections.asr.parts.submodules"], "rnnt_beam_decoding", beam)
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.setitem(sys.modules, beam.__name__, beam)
    yield cls


class FakeJoint:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def joint_after_projection(self, f: Any, g: Any, language_ids: Any = None) -> str:
        self.calls.append({"f": f, "g": g, "language_ids": language_ids})
        return "joint-out"


class FakeModel:
    def __init__(self) -> None:
        self.joint = FakeJoint()


def test_patch_defaults_language_ids(fake_nemo: type) -> None:
    m = FakeModel()
    calls = m.joint.calls
    assert patch_mod.patch(m) is m
    assert m.joint.joint_after_projection(1, 2) == "joint-out"
    assert calls[-1] == {"f": 1, "g": 2, "language_ids": ["ne"]}


def test_patch_keeps_explicit_language_ids(fake_nemo: type) -> None:
    m = FakeModel()
    calls = m.joint.calls
    patch_mod.patch(m, lang="hi")
    m.joint.joint_after_projection(1, 2)
    assert calls[-1]["language_ids"] == ["hi"]
    m.joint.joint_after_projection(1, 2, language_ids=["en"])
    assert calls[-1]["language_ids"] == ["en"]


def test_patch_drops_language_ids_in_beam_infer(fake_nemo: type) -> None:
    patch_mod.patch(FakeModel())
    inst = fake_nemo()
    result = inst("x", beam=4, language_ids=["ne"])
    assert result == ("called", ("x",), {"beam": 4})
    assert getattr(fake_nemo, "_ne_patched") is True


def test_patch_wraps_beam_infer_only_once(fake_nemo: type) -> None:
    patch_mod.patch(FakeModel())
    first = fake_nemo.__call__
    patch_mod.patch(FakeModel())
    assert fake_nemo.__call__ is first
