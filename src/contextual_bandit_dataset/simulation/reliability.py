"""Reliability of simulated reactions (paper 1, E1).

    python3 -m simulation.paper1.reliability --v1 v1-qwen v1-gemma [--v2 v2-pilot-qwen]

v1 (full-information branching, 3 samples per persona × action cell): a
two-way random-effects ANOVA with replication splits the variance of each
measure into persona, action, persona × action and residual (sampling) parts.
What a contextual bandit has to learn is the persona × action part (which
action suits which customer), so its single-sample reliability is
    R1 = var(persona × action) / (var(persona × action) + var(residual)),
and by Spearman–Brown, k samples per cell give R_k = k R1 / (1 + (k − 1) R1);
the samples needed for a target R are k = R (1 − R1) / ((1 − R) R1).

The residual includes the answer model's random draw (answered or not) as well
as the LLM's sampling noise; "LLM only" repeats the split within the cells
whose samples share the same answer decision.

v2 (repeated paths: same actions and answer decisions, different LLM seeds):
the intraclass correlation between repeats of the turn-by-turn change in
V = P(buy) − 0.35 P(leave), and of its level, per turn.
"""

from __future__ import annotations

import numpy as np


def anova_components(y: np.ndarray) -> dict[str, float]:
    """y: personas × actions × samples (balanced). Variance components by expected mean squares."""
    p, a, n = y.shape
    grand = y.mean()
    cell = y.mean(axis=2)
    pm, am = cell.mean(axis=1), cell.mean(axis=0)
    ms_p = a * n * ((pm - grand) ** 2).sum() / (p - 1)
    ms_a = p * n * ((am - grand) ** 2).sum() / (a - 1)
    inter = cell - pm[:, None] - am[None, :] + grand
    ms_pa = n * (inter ** 2).sum() / ((p - 1) * (a - 1))
    ms_e = ((y - cell[:, :, None]) ** 2).sum() / (p * a * (n - 1))
    comp = {"persona": max((ms_p - ms_pa) / (a * n), 0.0), "action": max((ms_a - ms_pa) / (p * n), 0.0),
            "persona × action": max((ms_pa - ms_e) / n, 0.0), "residual": ms_e}
    return comp


def samples_needed(r1: float, target: float) -> float:
    if r1 <= 0:
        return float("inf")
    return target * (1 - r1) / ((1 - target) * r1)
