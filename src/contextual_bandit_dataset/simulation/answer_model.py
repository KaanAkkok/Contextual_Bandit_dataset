"""Whether a simulated customer answers the assistant's question.

LLM role-players answer almost every question regardless of the persona (pilot
on Qwen3-30B-A3B: ~100% answer rate, no effect of privacy concern). So the
answer/no-answer decision is made here, by an explicit and tunable model, and
the LLM is told which way to play the turn. The LLM still writes the reply,
and still decides whether the customer leaves and how likely they are to buy.

    logit P(answer) = BIAS
                    + W_WILLINGNESS * willingness          (patience, chattiness, low privacy concern)
                    + W_RELEVANCE   * relevance            (does the topic matter to this person?)
                    - W_PRIVACY     * sensitivity * privacy_concern
                    - W_JARGON      * jargon * (1 - insurance_literacy)

All weights and per-question constants are modelling assumptions. BIAS is set
so that the population answer rate is about TARGET_ANSWER_RATE; once real
aggregate answer rates are available, BIAS (and the target) should be
calibrated to them. The constants are also natural axes for the sensitivity
analysis.
"""

from __future__ import annotations

import math

import numpy as np

from .bandit_core import ARMS_BY_ID, NULL_ARM_ID
from .personas import Persona

TARGET_ANSWER_RATE = 0.55  # assumption until real aggregate rates are available

W_WILLINGNESS = 3.0
W_RELEVANCE = 2.0
W_PRIVACY = 3.0
W_JARGON = 2.5
BIAS = -1.65  # tuned so the mean P(answer) over personas × questions is ~TARGET_ANSWER_RATE

# How personal the question feels (0 = neutral, 1 = very personal)
SENSITIVITY: dict[str, float] = {
    "q_usage_profile": 0.15,
    "q_second_car": 0.50,
    "q_original_parts": 0.05,
    "q_damage_history": 0.80,
    "q_replacement_car": 0.15,
    "q_deductible_tolerance": 0.25,
    "q_service_preference": 0.05,
    "q_budget_ceiling": 0.70,
    "q_imm_awareness": 0.10,
}
# How much insurance jargon the question needs (0 = none, 1 = only experts get it)
JARGON: dict[str, float] = {
    "q_usage_profile": 0.0,
    "q_second_car": 0.0,
    "q_original_parts": 0.15,
    "q_damage_history": 0.10,
    "q_replacement_car": 0.30,
    "q_deductible_tolerance": 0.75,
    "q_service_preference": 0.20,
    "q_budget_ceiling": 0.0,
    "q_imm_awareness": 0.85,
}


def willingness(persona: Persona) -> float:
    t = persona.traits
    return 0.45 * t["patience"] + 0.30 * t["chattiness"] + 0.25 * (1.0 - t["privacy_concern"])


def relevance(persona: Persona, arm_id: str) -> float:
    """How much the question's topic matters to this person, in [0, 1]."""
    t = persona.traits
    price, coverage, risk = t["price_focus"], t["coverage_focus"], t["risk_aversion"]
    return {
        "q_usage_profile": 0.4,
        "q_second_car": 0.3 + 0.3 * coverage,
        "q_original_parts": coverage,
        "q_damage_history": 0.3,
        "q_replacement_car": 0.5 * (coverage + risk),
        "q_deductible_tolerance": 0.5 * (price + risk),
        "q_service_preference": coverage,
        "q_budget_ceiling": price,
        "q_imm_awareness": risk,
    }[arm_id]


def answer_probability(persona: Persona, arm_id: str) -> float | None:
    """P(customer answers `arm_id`), or None for the no-question arm."""
    if arm_id == NULL_ARM_ID:
        return None
    if arm_id not in ARMS_BY_ID:
        raise KeyError(arm_id)
    t = persona.traits
    logit = (
        BIAS
        + W_WILLINGNESS * willingness(persona)
        + W_RELEVANCE * relevance(persona, arm_id)
        - W_PRIVACY * SENSITIVITY[arm_id] * t["privacy_concern"]
        - W_JARGON * JARGON[arm_id] * (1.0 - t["insurance_literacy"])
    )
    return 1.0 / (1.0 + math.exp(-logit))


def decide(persona: Persona, arm_id: str, seed: int) -> tuple[float | None, bool | None]:
    """(P(answer), realised decision) for one sample; deterministic in `seed`."""
    p = answer_probability(persona, arm_id)
    if p is None:
        return None, None
    return p, bool(np.random.default_rng(seed).random() < p)
