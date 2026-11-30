from dataclasses import asdict, dataclass

DEFAULT_WEIGHTS: dict[str, float] = {
    "response": 0.30,
    "conversion": 0.45,
    "engagement": 0.15,
    "churn": 0.35,
}


@dataclass
class RewardSignal:
    response: float = 0.0
    conversion: float = 0.0
    engagement: float = 0.0
    churn: float = 0.0

    def clipped(self) -> "RewardSignal":
        def unit(value: float) -> float:
            return float(min(max(float(value or 0.0), 0.0), 1.0))

        return RewardSignal(
            response=unit(self.response),
            conversion=unit(self.conversion),
            engagement=unit(self.engagement),
            churn=unit(self.churn),
        )

    def as_dict(self) -> dict:
        return asdict(self)


def compute_reward(
    signal: RewardSignal,
    weights: dict[str, float] | None = None,
) -> float:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    s = signal.clipped()
    reward = (
        w["response"] * s.response
        + w["conversion"] * s.conversion
        + w["engagement"] * s.engagement
        - w["churn"] * s.churn
    )
    return float(min(max(reward, -1.0), 1.0))


def engagement_from_events(
    events_before: int,
    events_after: int,
    window_seconds: float = 60.0,
) -> float:
    if window_seconds <= 0:
        return 0.0
    delta = events_after - events_before
    if delta <= 0:
        return 0.0
    return float(min(delta / 5.0, 1.0))
