from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POLICIES: tuple[str, ...] = ("linucb", "thompson")


@dataclass
class ArmState:
    dim: int
    A: np.ndarray
    b: np.ndarray
    pulls: int = 0
    reward_sum: float = 0.0

    @classmethod
    def fresh(cls, dim: int, prior_mean: np.ndarray | None = None) -> ArmState:
        A = np.identity(dim, dtype=float)
        b = np.zeros(dim, dtype=float)
        if prior_mean is not None:
            b = np.asarray(prior_mean, dtype=float).copy()
        return cls(dim=dim, A=A, b=b)

    @property
    def theta_hat(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    @property
    def A_inv(self) -> np.ndarray:
        return np.linalg.inv(self.A)

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.pulls if self.pulls else 0.0

    def update(self, x: np.ndarray, reward: float) -> None:
        x = np.asarray(x, dtype=float).reshape(-1)
        self.A += np.outer(x, x)
        self.b += reward * x
        self.pulls += 1
        self.reward_sum += float(reward)

    def decay(self, factor: float) -> None:
        if not 0.0 < factor < 1.0:
            return
        identity = np.identity(self.dim, dtype=float)
        self.A = identity + factor * (self.A - identity)
        self.b = factor * self.b

    def to_dict(self) -> dict:
        return {
            "dim": self.dim,
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "pulls": self.pulls,
            "reward_sum": self.reward_sum,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> ArmState:
        return cls(
            dim=int(payload["dim"]),
            A=np.asarray(payload["A"], dtype=float),
            b=np.asarray(payload["b"], dtype=float),
            pulls=int(payload.get("pulls", 0)),
            reward_sum=float(payload.get("reward_sum", 0.0)),
        )


@dataclass(frozen=True)
class ArmScore:
    arm_id: str
    score: float
    exploitation: float
    exploration: float
    pulls: int


def score_linucb(
    state: ArmState, x: np.ndarray, alpha: float
) -> tuple[float, float, float]:
    A_inv = state.A_inv
    theta = A_inv @ state.b
    exploitation = float(x @ theta)
    exploration = float(alpha * np.sqrt(max(x @ A_inv @ x, 0.0)))
    return exploitation + exploration, exploitation, exploration


def score_thompson(
    state: ArmState,
    x: np.ndarray,
    v: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    A_inv = state.A_inv
    theta_hat = A_inv @ state.b
    covariance = (v**2) * A_inv
    covariance = 0.5 * (covariance + covariance.T)
    theta_sample = rng.multivariate_normal(theta_hat, covariance, method="eigh")
    exploitation = float(x @ theta_hat)
    score = float(x @ theta_sample)
    return score, exploitation, score - exploitation


def adaptive_exploration(
    base: float, total_pulls: int, floor_ratio: float = 0.25
) -> float:
    decay = 1.0 / (1.0 + total_pulls / 50.0)
    return float(base * max(decay, floor_ratio))
