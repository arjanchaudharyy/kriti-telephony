"""Tests for the orthographic canonicalization in eval/eval_neptel.py and eval/ortho_analysis.py.

Both scripts load NeMo or large corpora at import time, so the functions are
extracted from the source files (see tests/_extract.py).
"""
from collections import Counter
from typing import Any, Dict

import pytest

from _extract import load_defs

EVAL_NEPTEL = "eval/eval_neptel.py"
ORTHO = "eval/ortho_analysis.py"


def _okey(path: str) -> Any:
    return load_defs(path, ["okey"])["okey"]


@pytest.mark.parametrize("path", [EVAL_NEPTEL, ORTHO])
@pytest.mark.parametrize("word,key", [
    ("पानी", "पानि"),       # long i -> short i
    ("मूल", "मुल"),         # long u -> short u
    ("संसार", "ससार"),      # anusvara removed
    ("चाँद", "चाद"),        # chandrabindu removed
    ("दुःख", "दुख"),        # visarga removed
    ("ज़मिन", "जमिन"),      # nukta removed
    ("ऱ", "र"),             # eyelash ra -> ra
    ("घर", "घर"),           # unchanged
])
def test_okey(path: str, word: str, key: str) -> None:
    assert _okey(path)(word) == key


def test_okey_same_in_both_scripts() -> None:
    a, b = _okey(EVAL_NEPTEL), _okey(ORTHO)
    for w in ["पानी", "मूल्य", "संसारँ", "दुःखी", "क़लम", "नेपाली"]:
        assert a(w) == b(w)


def _lexicon(okey: Any, freq: Dict[str, int]) -> Dict[str, str]:
    # Same construction as ortho_analysis.py: most frequent surface form per key.
    groups: Dict[str, list] = {}
    for w, c in freq.items():
        groups.setdefault(okey(w), []).append((c, w))
    return {k: sorted(v, reverse=True)[0][1] for k, v in groups.items()}


FREQ = Counter({"पानी": 50, "पानि": 3, "नेपाली": 40, "नेपालि": 1, "घर": 10, "पूजा": 2, "पुजा": 1})


def test_eval_neptel_canonicalize() -> None:
    okey = _okey(EVAL_NEPTEL)
    canon = _lexicon(okey, FREQ)
    ns = load_defs(EVAL_NEPTEL, ["okey", "canonicalize"], canon=canon, freq=dict(FREQ))
    c = ns["canonicalize"]
    assert c("पानि नेपालि घर") == "पानी नेपाली घर"     # rarer spelling -> common one
    assert c("पानी") == "पानी"                         # already canonical
    assert c("अज्ञात") == "अज्ञात"                     # unknown word untouched
    assert c("") == ""


def test_ortho_analysis_canonicalize_min_count() -> None:
    okey = _okey(ORTHO)
    canon = _lexicon(okey, FREQ)
    c = load_defs(ORTHO, ["okey", "canonicalize"], canon=canon, freq=FREQ)["canonicalize"]
    # "पूजा" has count 2: below the default min_count=3, so no replacement.
    assert c("पुजा") == "पुजा"
    assert c("पुजा", 2) == "पूजा"
    assert c("पानि नेपालि", 3) == "पानी नेपाली"
    assert c("पानि", 51) == "पानि"


def test_ortho_analysis_word_not_in_lexicon_is_replaced_when_key_matches() -> None:
    okey = _okey(ORTHO)
    canon = _lexicon(okey, FREQ)
    c = load_defs(ORTHO, ["okey", "canonicalize"], canon=canon, freq=FREQ)["canonicalize"]
    # "पाणी" is not a key match ("ण" != "न"), but "पानीँ" is (chandrabindu stripped).
    assert c("पानीँ") == "पानी"
    assert c("पाणी") == "पाणी"
