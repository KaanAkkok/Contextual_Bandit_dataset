"""Rough keyword check: does a free-text reply state the persona's true answer?

Used by the runner (to regenerate refusals that leak the answer) and by the
pilot report. Matching is keyword-based on Turkish text folded to ASCII, so it
is approximate in both directions.
"""

from __future__ import annotations

import re

# Truths that are themselves non-answers: a refusal may legitimately say them.
NON_ANSWER_TRUTHS = {"IMM nedir?", "Emin degilim"}

_FOLD = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iissgguuoocc")


def fold(text: str | None) -> str:
    return (text or "").translate(_FOLD).lower()


def _canonical_truth(text: str | None) -> str:
    return fold(text).replace("dusecekse", "dususe")


_NON_ANSWER_TRUTHS_FOLDED = {_canonical_truth(x) for x in NON_ANSWER_TRUTHS}


def classify_answer(slot: str, answer: str | None) -> str | None:
    """Map a free-text answer onto one of the slot's option values (rough keyword rules)."""
    a = fold(answer)
    if not a:
        return None
    rules: dict[str, list[tuple[str, str]]] = {
        "usage_profile": [("ikisi", "Ikisi de"), ("karisik", "Ikisi de"), ("uzun", "Uzun yol"), ("sehir", "Sehir ici")],
        "has_second_car": [("tek", "Hayir, tek aracim"), ("yok", "Hayir, tek aracim"), ("hayir", "Hayir, tek aracim"),
                           ("var", "Evet, var"), ("evet", "Evet, var")],
        "original_parts_importance": [("degil", "Onemli degil"), ("fiyat", "Fiyata gore degisir"),
                                      ("duruma", "Fiyata gore degisir"), ("onemli", "Cok onemli")],
        "damage_history": [("emin", "Emin degilim"), ("hatirla", "Emin degilim"), ("bilmiyorum", "Emin degilim"),
                           ("hayir", "Hayir"), ("yok", "Hayir"), ("olmadi", "Hayir"), ("evet", "Evet"), ("oldu", "Evet")],
        "needs_replacement_car": [("gerek yok", "Gerek yok"), ("ihtiyac yok", "Gerek yok"), ("hayir", "Gerek yok"),
                                  ("birkac", "Birkac gun yeterli"), ("kisa", "Birkac gun yeterli"),
                                  ("sart", "Evet, sart"), ("evet", "Evet, sart"), ("lazim", "Evet, sart")],
        "deductible_tolerance": [("dusuk", "Dusuk olsun"), ("prim", "Prim dususe yuksek olabilir"),
                                 ("yuksek", "Prim dususe yuksek olabilir"), ("orta", "Orta")],
        "service_preference": [("fark etmez", "Fark etmez"), ("farketmez", "Fark etmez"), ("yetkili", "Yetkili servis"),
                               ("serbest", "Serbest servis"), ("ozel", "Serbest servis")],
        "imm_preference": [("nedir", "IMM nedir?"), ("ne demek", "IMM nedir?"), ("bilmiyorum", "IMM nedir?"),
                           ("en yuksek", "Evet, en yuksek"), ("yuksek", "Evet, en yuksek"), ("orta", "Orta seviye yeterli"),
                           ("yeterli", "Orta seviye yeterli"), ("evet", "Evet, en yuksek")],
    }
    if slot == "budget_ceiling":
        if "onemli degil" in a:
            return "Butce onemli degil"
        numbers = [float(n.replace(".", "")) for n in re.findall(r"\d[\d.]*", a)]
        numbers = [n * 1000 if n < 1000 else n for n in numbers]
        return f"~{int(numbers[0])}" if numbers else None
    for keyword, value in rules.get(slot, []):
        if keyword in a:
            return value
    return None


def truth_agrees(slot: str, truth: str, mapped: str | None) -> bool | None:
    if mapped is None:
        return None
    if slot == "budget_ceiling":
        if _canonical_truth(truth) == "butce onemli degil" or _canonical_truth(mapped) == "butce onemli degil":
            return _canonical_truth(truth) == _canonical_truth(mapped)
        true_tl = float(re.sub(r"[^\d]", "", truth))
        return abs(float(mapped[1:]) - true_tl) <= 0.35 * true_tl
    return _canonical_truth(mapped) == _canonical_truth(truth)


def leaks_truth(slot: str, truth: str, reply: str | None) -> bool:
    """True if a reply meant to be a refusal still states the true answer."""
    if _canonical_truth(truth) in _NON_ANSWER_TRUTHS_FOLDED:
        return False
    return bool(truth_agrees(slot, truth, classify_answer(slot, reply)))