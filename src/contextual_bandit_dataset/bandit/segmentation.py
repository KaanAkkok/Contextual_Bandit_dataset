from dataclasses import dataclass

SEGMENTS: tuple[str, ...] = ("price_sensitive", "value_seeking", "risk_averse")

_PREFERENCE_WEIGHTS: dict[str, dict[str, float]] = {
    "fiyat": {"price_sensitive": 1.6, "value_seeking": 0.4, "risk_averse": 0.1},
    "kapsam": {"price_sensitive": 0.1, "value_seeking": 0.7, "risk_averse": 1.4},
    "risk": {"price_sensitive": 0.1, "value_seeking": 0.5, "risk_averse": 1.6},
    "denge": {"price_sensitive": 0.4, "value_seeking": 1.4, "risk_averse": 0.4},
}


@dataclass(frozen=True)
class SegmentProfile:
    probabilities: dict[str, float]

    @property
    def dominant(self) -> str:
        return max(self.probabilities, key=lambda key: self.probabilities[key])

    @property
    def vector(self) -> list[float]:
        return [self.probabilities[name] for name in SEGMENTS]

    def as_dict(self) -> dict:
        return {
            "dominant": self.dominant,
            "probabilities": {
                name: round(value, 4) for name, value in self.probabilities.items()
            },
        }


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    total = sum(max(value, 0.0) for value in scores.values())
    if total <= 0:
        return {name: 1.0 / len(SEGMENTS) for name in SEGMENTS}
    return {name: max(scores[name], 0.0) / total for name in SEGMENTS}


def classify(
    profile: dict | None = None,
    behavior: dict | None = None,
) -> SegmentProfile:
    profile = profile or {}
    behavior = behavior or {}

    scores: dict[str, float] = {name: 0.6 for name in SEGMENTS}

    preference = str(profile.get("preference") or "").strip().lower()
    for keyword, weights in _PREFERENCE_WEIGHTS.items():
        if keyword in preference:
            for name, weight in weights.items():
                scores[name] += weight
            break

    vehicle_age = profile.get("vehicle_age")
    if isinstance(vehicle_age, int | float):
        if vehicle_age >= 10:
            scores["price_sensitive"] += 0.5
        elif vehicle_age <= 3:
            scores["risk_averse"] += 0.4
            scores["value_seeking"] += 0.3

    annual_km = profile.get("annual_km")
    if isinstance(annual_km, int | float) and annual_km >= 30000:
        scores["risk_averse"] += 0.3
        scores["value_seeking"] += 0.2

    if profile.get("damage_history") is True:
        scores["risk_averse"] += 0.4

    if profile.get("budget_ceiling"):
        scores["price_sensitive"] += 0.6

    cheap_ratio = float(behavior.get("cheap_offer_click_ratio") or 0.0)
    scores["price_sensitive"] += 1.3 * min(max(cheap_ratio, 0.0), 1.0)

    coverage_dwell = float(behavior.get("coverage_dwell_seconds") or 0.0)
    scores["risk_averse"] += 0.9 * min(coverage_dwell / 60.0, 1.0)

    compare_uses = float(behavior.get("compare_uses") or 0.0)
    scores["value_seeking"] += 0.7 * min(compare_uses / 3.0, 1.0)

    price_filter_uses = float(behavior.get("price_filter_uses") or 0.0)
    scores["price_sensitive"] += 0.6 * min(price_filter_uses / 3.0, 1.0)

    imm_filter_uses = float(behavior.get("imm_filter_uses") or 0.0)
    scores["risk_averse"] += 0.6 * min(imm_filter_uses / 3.0, 1.0)

    return SegmentProfile(probabilities=_normalize(scores))
