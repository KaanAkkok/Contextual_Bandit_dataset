from dataclasses import dataclass

import numpy as np

from .segmentation import SEGMENTS, SegmentProfile, classify

_BODY_TYPES: tuple[str, ...] = ("hatchback", "sedan", "suv", "ticari", "diger")
_STAGES: tuple[str, ...] = ("loading", "listing", "detail", "comparing", "checkout")

FEATURE_NAMES: tuple[str, ...] = (
    "vehicle_age",
    "annual_km",
    "metropolitan_city",
    "damage_history",
    *(f"body_{name}" for name in _BODY_TYPES),
    "dwell_seconds",
    "offer_clicks",
    "filter_changes",
    "cheap_offer_click_ratio",
    "coverage_dwell_seconds",
    "compare_uses",
    "chat_interactions",
    "questions_asked",
    "questions_answered",
    "profile_completeness",
    *(f"stage_{name}" for name in _STAGES),
    *(f"segment_{name}" for name in SEGMENTS),
    "bias",
)

CONTEXT_DIM: int = len(FEATURE_NAMES)


def _clip01(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))


def _num(source: dict, key: str, default: float = 0.0) -> float:
    value = source.get(key, default)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int | float):
        return float(value)
    return default


_TR_ASCII = str.maketrans(
    {"İ": "i", "I": "i", "ı": "i", "\u0307": None}
    | {tr: en for tr, en in zip("ŞşĞğÜüÖöÇç", "ssgguuoocc", strict=True)}
)


def _fold(value) -> str:
    return str(value or "").strip().translate(_TR_ASCII).lower()


def _affirmative(value) -> bool:
    if isinstance(value, str):
        return _fold(value).startswith(("evet", "true"))
    return bool(value)


def _one_hot(value: str | None, options: tuple[str, ...]) -> list[float]:
    normalized = _fold(value)
    vector = [0.0] * len(options)
    if normalized in options:
        vector[options.index(normalized)] = 1.0
    else:
        vector[-1] = 1.0
    return vector


@dataclass(frozen=True)
class BanditContext:
    vector: np.ndarray
    segment: SegmentProfile
    profile: dict
    behavior: dict
    session: dict

    def as_dict(self) -> dict:
        return {
            "dimension": int(self.vector.shape[0]),
            "features": {
                name: round(float(value), 4)
                for name, value in zip(FEATURE_NAMES, self.vector, strict=True)
            },
            "segment": self.segment.as_dict(),
        }


_METROPOLITAN = {
    "istanbul",
    "ankara",
    "izmir",
    "bursa",
    "antalya",
    "adana",
    "konya",
    "gaziantep",
}


def build_context(
    profile: dict | None = None,
    behavior: dict | None = None,
    session: dict | None = None,
) -> BanditContext:
    profile = dict(profile or {})
    behavior = dict(behavior or {})
    session = dict(session or {})

    segment = classify(profile, behavior)

    features: list[float] = []

    features.append(_clip01(_num(profile, "vehicle_age") / 20.0))
    features.append(_clip01(_num(profile, "annual_km") / 60000.0))
    city = _fold(profile.get("city"))
    features.append(1.0 if city in _METROPOLITAN else 0.0)
    features.append(1.0 if _affirmative(profile.get("damage_history")) else 0.0)
    features.extend(_one_hot(profile.get("body_type"), _BODY_TYPES))

    features.append(_clip01(_num(behavior, "dwell_seconds") / 180.0))
    features.append(_clip01(_num(behavior, "offer_clicks") / 10.0))
    features.append(_clip01(_num(behavior, "filter_changes") / 10.0))
    features.append(_clip01(_num(behavior, "cheap_offer_click_ratio")))
    features.append(_clip01(_num(behavior, "coverage_dwell_seconds") / 120.0))
    features.append(_clip01(_num(behavior, "compare_uses") / 5.0))
    features.append(_clip01(_num(behavior, "chat_interactions") / 10.0))

    features.append(_clip01(_num(session, "questions_asked") / 3.0))
    features.append(_clip01(_num(session, "questions_answered") / 3.0))
    features.append(_clip01(_num(session, "profile_completeness")))
    features.extend(_one_hot(session.get("stage"), _STAGES))

    features.extend(segment.vector)

    features.append(1.0)

    vector = np.asarray(features, dtype=float)
    if vector.shape[0] != CONTEXT_DIM:  # pragma: no cover
        raise ValueError(
            f"Context dimension mismatch: {vector.shape[0]} != {CONTEXT_DIM}"
        )
    return BanditContext(
        vector=vector,
        segment=segment,
        profile=profile,
        behavior=behavior,
        session=session,
    )
