"""Delayed-credit contextual bandit harness with propensity logging and return-to-go updates."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from contextual_bandit_dataset.simulation.bandit_core import (
    ARMS_BY_ID,
    CONTEXT_DIM,
    NULL_ARM_ID,
    QUESTION_POOL,
    Arm,
    ArmState,
    adaptive_exploration,
    build_context,
    eligible_arm_ids,
    score_linucb,
)

from .belief_state import OfferBeliefState

HARNESS_DIM: int = CONTEXT_DIM + 7
SHARED_DIM: int = 6

_P_NULL_PROBABILITIES = [0.15, 0.35, 0.60]

_PRICE_ARMS = {"q_budget_ceiling", "q_deductible_tolerance", "q_second_car"}
_COVERAGE_ARMS = {
    "q_imm_awareness",
    "q_original_parts",
    "q_service_preference",
    "q_replacement_car",
    "q_usage_profile",
}


def resolve_arm(arm_id_or_slot: str) -> Arm | None:
    """Resolve canonical arm IDs and slot-prefixed aliases (e.g. q_needs_replacement_car)."""
    if not arm_id_or_slot:
        return None
    if arm_id_or_slot in ARMS_BY_ID:
        return ARMS_BY_ID[arm_id_or_slot]
    slot_candidate = arm_id_or_slot.removeprefix("q_")
    for arm in QUESTION_POOL:
        if arm.profile_slot and arm.profile_slot in {arm_id_or_slot, slot_candidate}:
            return arm
    return None


@dataclass
class HarnessDecision:
    decision_id: str
    session_id: str
    turn_idx: int
    phase: Literal["ask_or_null", "recommend_offer", "recommend_suppressed"]
    arm_id: str
    question: str | None
    options: tuple[str, ...]
    recommended_offer_id: str | None
    propensity: float
    all_propensities: dict[str, float]
    ucb_scores: dict[str, float]
    evpi: float
    entropy_before: float
    top_prob_before: float
    context_vector: list[float]
    eig_by_arm: dict[str, float] = field(default_factory=dict)
    p_null_level: float | None = None
    recommendation_suppressed: bool = False


@dataclass
class _BufferedDecision:
    decision_id: str
    session_id: str
    turn_idx: int
    phase: str
    arm_id: str
    context_vector: list[float]
    shared_vector: list[float]
    entropy_before: float
    evpi: float
    answered: bool = False
    refused: bool = False
    ignored: bool = False
    entropy_after: float | None = None
    ui_engagement: float = 0.0
    instant_reward: float = 0.0
    outcome_recorded: bool = False


class HarnessBanditEngine:
    """Delayed HybridLinUCB + Softmax-UCB exploration over OfferBeliefState."""

    def __init__(
        self,
        *,
        policy_mode: Literal["delayed_bandit", "random"] = "delayed_bandit",
        suppress_rec_prob: float = 0.0,
        alpha: float = 0.8,
        gamma: float = 0.85,
        tau: float = 0.25,
        eps_floor: float = 0.15,
        cooldown_turns: int = 2,
        seed: int = 0,
    ) -> None:
        if policy_mode not in {"delayed_bandit", "random"}:
            raise ValueError(f"Unsupported policy_mode: {policy_mode!r}")
        self.policy_mode: Literal["delayed_bandit", "random"] = policy_mode
        self.suppress_rec_prob = float(suppress_rec_prob)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.eps_floor = float(eps_floor)
        self.cooldown_turns = int(cooldown_turns)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        
        self.arm_states: dict[str, ArmState] = {}
        for arm in QUESTION_POOL:
            prior = np.zeros(HARNESS_DIM, dtype=float)
            if not arm.is_null:
                prior[CONTEXT_DIM + 4] = 0.35  # EVPI alignment prior
            self.arm_states[arm.arm_id] = ArmState.fresh(HARNESS_DIM, prior)

        self.shared_A = np.identity(SHARED_DIM, dtype=float)
        self.shared_b = np.zeros(SHARED_DIM, dtype=float)
        self.total_pulls = 0

        self._session_buffers: dict[str, list[_BufferedDecision]] = {}
        self._decision_index: dict[str, _BufferedDecision] = {}
        self._session_turns: dict[str, int] = {}
        self._session_refused: dict[str, set[str]] = {}
        self._session_cooldowns: dict[str, dict[str, int]] = {}
        self._session_p_null: dict[str, float] = {}
        self._session_rec_suppressed: dict[str, bool] = {}
        self._lock = threading.RLock()

    def _get_session_p_null(self, session_id: str) -> float:
        with self._lock:
            if session_id not in self._session_p_null:
                self._session_p_null[session_id] = float(self._rng.choice(_P_NULL_PROBABILITIES))
            return self._session_p_null[session_id]

    def is_recommendation_suppressed(self, session_id: str) -> bool:
        with self._lock:
            if self.policy_mode != "random" or self.suppress_rec_prob <= 0.0:
                return False
            if session_id not in self._session_rec_suppressed:
                self._session_rec_suppressed[session_id] = bool(
                    self._rng.random() < self.suppress_rec_prob
                )
            return self._session_rec_suppressed[session_id]

    def _belief_features(self, belief: OfferBeliefState) -> list[float]:
        probs = belief.offer_posterior()
        n_offers = max(len(belief.offers), 2)
        max_ent = float(np.log(n_offers))
        ent_norm = min(belief.entropy() / max(max_ent, 1e-6), 1.0)
        top_prob = belief.max_offer_prob()
        if probs.size >= 2:
            sorted_p = np.sort(probs)[::-1]
            margin = float(sorted_p[0] - sorted_p[1])
        else:
            margin = 1.0
        info_ratio = min(len(belief.answered_info_slots) / 8.0, 1.0)
        return [ent_norm, top_prob, margin, info_ratio]

    def _arm_features(
        self,
        arm: Arm,
        *,
        eig_val: float,
        segment_probs: dict[str, float],
        turn_idx: int,
        max_proactive_turns: int,
        belief_feats: list[float],
    ) -> tuple[list[float], list[float]]:
        expert_prior = sum(
            float(segment_probs.get(seg, 0.0)) * float(arm.expert_prior.get(seg, 0.0))
            for seg in ("price_sensitive", "value_seeking", "risk_averse")
        )
        turn_norm = min(turn_idx / max(max_proactive_turns, 1), 1.0)
        evpi_clipped = float(min(max(eig_val, 0.0), 1.0))
        arm_feats = [evpi_clipped, expert_prior, turn_norm]
        shared_vec = [
            evpi_clipped,
            expert_prior,
            turn_norm,
            belief_feats[0],
            1.0 if arm.arm_id in _PRICE_ARMS else 0.0,
            1.0 if arm.arm_id in _COVERAGE_ARMS else 0.0,
        ]
        return arm_feats, shared_vec

    def get_buffered_decision(self, decision_id: str) -> _BufferedDecision | None:
        with self._lock:
            return self._decision_index.get(decision_id)

    def decide(
        self,
        session_id: str,
        belief: OfferBeliefState,
        *,
        profile: dict[str, Any],
        behavior: dict[str, Any],
        session_state: dict[str, Any],
        answered_slots: set[str],
        asked_arm_ids: set[str] | None = None,
        max_proactive_turns: int = 3,
    ) -> HarnessDecision:
        with self._lock:
            return self._decide_unlocked(
                session_id,
                belief,
                profile=profile,
                behavior=behavior,
                session_state=session_state,
                answered_slots=answered_slots,
                asked_arm_ids=asked_arm_ids,
                max_proactive_turns=max_proactive_turns,
            )

    def _decide_unlocked(
        self,
        session_id: str,
        belief: OfferBeliefState,
        *,
        profile: dict[str, Any],
        behavior: dict[str, Any],
        session_state: dict[str, Any],
        answered_slots: set[str],
        asked_arm_ids: set[str] | None = None,
        max_proactive_turns: int = 3,
    ) -> HarnessDecision:
        turn_idx = self._session_turns.get(session_id, 0)
        base_ctx = build_context(profile, behavior, session_state)
        belief_feats = self._belief_features(belief)
        ent_before = belief.entropy()
        top_offer, top_prob = belief.top_offer()

        p_null_level = (
            self._get_session_p_null(session_id)
            if self.policy_mode == "random"
            else None
        )

        if belief.recommendation_ready or turn_idx >= max_proactive_turns:
            suppressed = self.is_recommendation_suppressed(session_id)

            null_arm = ARMS_BY_ID[NULL_ARM_ID]
            arm_feats, _ = self._arm_features(
                null_arm,
                eig_val=0.0,
                segment_probs=base_ctx.segment.probabilities,
                turn_idx=turn_idx,
                max_proactive_turns=max_proactive_turns,
                belief_feats=belief_feats,
            )
            x_full = np.concatenate(
                [
                    base_ctx.vector,
                    np.asarray(belief_feats, dtype=float),
                    np.asarray(arm_feats, dtype=float),
                ]
            )
            return HarnessDecision(
                decision_id=uuid.uuid4().hex,
                session_id=session_id,
                turn_idx=turn_idx,
                phase="recommend_suppressed" if suppressed else "recommend_offer",
                arm_id=NULL_ARM_ID,
                question=None,
                options=(),
                recommended_offer_id=None if suppressed else top_offer.offer_id,
                propensity=1.0,
                all_propensities={NULL_ARM_ID: 1.0},
                ucb_scores={NULL_ARM_ID: 0.0},
                evpi=0.0,
                entropy_before=ent_before,
                top_prob_before=top_prob,
                context_vector=[round(float(v), 6) for v in x_full],
                eig_by_arm={},
                p_null_level=p_null_level,
                recommendation_suppressed=suppressed,
            )

        refused = self._session_refused.get(session_id, set())
        cooldowns = self._session_cooldowns.get(session_id, {})
        excluded = set(asked_arm_ids or set()) | refused | {
            arm_id for arm_id, unlock_turn in cooldowns.items() if turn_idx < unlock_turn
        }

        raw_candidates = eligible_arm_ids(set(answered_slots))
        candidates = [
            arm_id
            for arm_id in raw_candidates
            if arm_id == NULL_ARM_ID or arm_id not in excluded
        ]
        if not candidates:
            candidates = [NULL_ARM_ID]

        pending_open = sum(
            1
            for rec in self._session_buffers.get(session_id, [])
            if not rec.outcome_recorded
        )
        delay_mult = float(np.sqrt(1.0 + pending_open))
        alpha_eff = adaptive_exploration(self.alpha, self.total_pulls) * delay_mult

        shared_inv = np.linalg.inv(self.shared_A)
        shared_beta = shared_inv @ self.shared_b

        ucb_scores: dict[str, float] = {}
        evpi_by_arm: dict[str, float] = {}
        vectors_by_arm: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for arm_id in candidates:
            arm = ARMS_BY_ID[arm_id]
            eig_val = 0.0 if arm.is_null else belief.eig(arm.profile_slot, arm.options)
            arm_feats, shared_vec_list = self._arm_features(
                arm,
                eig_val=eig_val,
                segment_probs=base_ctx.segment.probabilities,
                turn_idx=turn_idx,
                max_proactive_turns=max_proactive_turns,
                belief_feats=belief_feats,
            )
            x_a = np.concatenate(
                [
                    base_ctx.vector,
                    np.asarray(belief_feats, dtype=float),
                    np.asarray(arm_feats, dtype=float),
                ]
            )
            z_a = np.asarray(shared_vec_list, dtype=float)
            disjoint_total, exploit, explore = score_linucb(
                self.arm_states[arm_id], x_a, alpha_eff
            )
            shared_exploit = float(z_a @ shared_beta)
            shared_explore = float(alpha_eff * 0.25 * np.sqrt(max(float(z_a @ shared_inv @ z_a), 0.0)))

            # Structural bonus: EIG for informative arms, modest null bonus near gate
            prior_bonus = 0.35 * eig_val + 0.15 * arm_feats[1]
            if arm.is_null:
                prior_bonus += 0.05 if top_prob >= (belief.top_prob_threshold - 0.10) else 0.0

            score = disjoint_total + shared_exploit + shared_explore + prior_bonus
            ucb_scores[arm_id] = float(score)
            evpi_by_arm[arm_id] = float(eig_val)
            vectors_by_arm[arm_id] = (x_a, z_a)

        if self.policy_mode == "random":
            question_candidates = [aid for aid in candidates if aid != NULL_ARM_ID]
            if not question_candidates:
                all_propensities = {NULL_ARM_ID: 1.0}
            else:
                assert p_null_level is not None
                q_prob = (1.0 - p_null_level) / len(question_candidates)
                all_propensities = {
                    NULL_ARM_ID: p_null_level,
                    **{aid: q_prob for aid in question_candidates},
                }
            probs = np.asarray([all_propensities[aid] for aid in candidates], dtype=float)
            probs /= np.sum(probs)
            chosen_idx = int(self._rng.choice(len(candidates), p=probs))
            chosen_id = candidates[chosen_idx]
            ucb_scores = {aid: 0.0 for aid in candidates}
        else:
            score_arr = np.asarray([ucb_scores[aid] for aid in candidates], dtype=float)
            scaled = (score_arr - np.max(score_arr)) / max(self.tau, 1e-6)
            softmax_p = np.exp(scaled)
            softmax_p /= np.sum(softmax_p)
            k = len(candidates)
            mixed = (1.0 - self.eps_floor) * softmax_p + self.eps_floor / k
            mixed /= np.sum(mixed)

            chosen_idx = int(self._rng.choice(k, p=mixed))
            chosen_id = candidates[chosen_idx]
            all_propensities = {
                aid: float(p) for aid, p in zip(candidates, mixed, strict=True)
            }

        chosen_arm = ARMS_BY_ID[chosen_id]
        chosen_x, chosen_z = vectors_by_arm[chosen_id]

        decision_id = uuid.uuid4().hex
        buffered = _BufferedDecision(
            decision_id=decision_id,
            session_id=session_id,
            turn_idx=turn_idx,
            phase="ask_or_null",
            arm_id=chosen_id,
            context_vector=[round(float(v), 6) for v in chosen_x],
            shared_vector=[round(float(v), 6) for v in chosen_z],
            entropy_before=ent_before,
            evpi=evpi_by_arm[chosen_id],
        )
        self._session_buffers.setdefault(session_id, []).append(buffered)
        self._decision_index[decision_id] = buffered
        self._session_turns[session_id] = turn_idx + 1

        return HarnessDecision(
            decision_id=decision_id,
            session_id=session_id,
            turn_idx=turn_idx,
            phase="ask_or_null",
            arm_id=chosen_id,
            question=None if chosen_arm.is_null else chosen_arm.question,
            options=() if chosen_arm.is_null else chosen_arm.options,
            recommended_offer_id=None,
            propensity=all_propensities[chosen_id],
            all_propensities=all_propensities,
            ucb_scores=ucb_scores,
            evpi=evpi_by_arm[chosen_id],
            entropy_before=ent_before,
            top_prob_before=top_prob,
            context_vector=buffered.context_vector,
            eig_by_arm={aid: round(val, 6) for aid, val in evpi_by_arm.items()},
            p_null_level=p_null_level,
            recommendation_suppressed=False,
        )

    def record_turn_outcome(
        self,
        decision_id: str,
        *,
        answered: bool,
        refused: bool,
        ignored: bool,
        entropy_after: float,
        ui_engagement: float = 0.0,
    ) -> None:
        with self._lock:
            rec = self._decision_index.get(decision_id)
            if rec is None:
                raise KeyError(f"Unknown decision_id: {decision_id}")

            rec.answered = bool(answered)
            rec.refused = bool(refused)
            rec.ignored = bool(ignored)
            rec.entropy_after = float(entropy_after)
            rec.ui_engagement = float(ui_engagement)
            rec.outcome_recorded = True

            info_gain = max(0.0, rec.entropy_before - float(entropy_after))
            if rec.arm_id == NULL_ARM_ID:
                rec.instant_reward = 0.05 * float(ui_engagement)
            else:
                rec.instant_reward = (
                    0.20 * float(bool(answered))
                    - 0.12 * float(bool(refused))
                    - 0.08 * float(bool(ignored))
                    + 0.25 * info_gain
                    + 0.05 * float(ui_engagement)
                    - 0.03
                )
                if refused:
                    self._session_refused.setdefault(rec.session_id, set()).add(rec.arm_id)
                elif ignored:
                    self._session_cooldowns.setdefault(rec.session_id, {})[rec.arm_id] = (
                        rec.turn_idx + 1 + self.cooldown_turns
                    )

    def settle_session(
        self,
        session_id: str,
        *,
        outcome: Literal["buy", "abandon", "max_turns"],
        final_reward_bonus: float = 0.0,
    ) -> list[dict[str, Any]]:
        with self._lock:
            records = self._session_buffers.pop(session_id, [])
            self._session_turns.pop(session_id, None)
            self._session_refused.pop(session_id, None)
            self._session_cooldowns.pop(session_id, None)
            self._session_p_null.pop(session_id, None)
            self._session_rec_suppressed.pop(session_id, None)

            terminal_map = {
                "buy": 1.0 + float(final_reward_bonus),
                "abandon": -0.35,
                "max_turns": 0.0,
            }
            g_next = terminal_map[outcome]

            returns: list[float] = [0.0] * len(records)
            for i in range(len(records) - 1, -1, -1):
                g_t = records[i].instant_reward + self.gamma * g_next
                returns[i] = float(g_t)
                g_next = g_t

            updates: list[dict[str, Any]] = []
            for rec, g_t in zip(records, returns, strict=True):
                if self.policy_mode != "random":
                    x = np.asarray(rec.context_vector, dtype=float)
                    z = np.asarray(rec.shared_vector, dtype=float)
                    self.arm_states[rec.arm_id].update(x, g_t)
                    self.shared_A += np.outer(z, z)
                    self.shared_b += g_t * z
                    self.total_pulls += 1
                self._decision_index.pop(rec.decision_id, None)
                updates.append(
                    {
                        "decision_id": rec.decision_id,
                        "arm_id": rec.arm_id,
                        "turn_idx": rec.turn_idx,
                        "instant_reward": round(float(rec.instant_reward), 6),
                        "return_to_go": round(float(g_t), 6),
                        "entropy_before": round(float(rec.entropy_before), 6),
                        "entropy_after": (
                            round(float(rec.entropy_after), 6)
                            if rec.entropy_after is not None
                            else None
                        ),
                        "answered": rec.answered,
                        "refused": rec.refused,
                        "ignored": rec.ignored,
                        "outcome_recorded": rec.outcome_recorded,
                        "arm_pulls": self.arm_states[rec.arm_id].pulls,
                    }
                )
            return updates

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "policy_mode": self.policy_mode,
                "suppress_rec_prob": self.suppress_rec_prob,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "tau": self.tau,
                "eps_floor": self.eps_floor,
                "cooldown_turns": self.cooldown_turns,
                "seed": self.seed,
                "total_pulls": self.total_pulls,
                "shared_A": self.shared_A.tolist(),
                "shared_b": self.shared_b.tolist(),
                "arm_states": {
                    arm_id: state.to_dict() for arm_id, state in self.arm_states.items()
                },
                "rng_state": self._rng.bit_generator.state,
            }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HarnessBanditEngine":
        engine = cls(
            policy_mode=data.get("policy_mode", "delayed_bandit"),
            suppress_rec_prob=float(data.get("suppress_rec_prob", 0.0)),
            alpha=float(data.get("alpha", 0.8)),
            gamma=float(data.get("gamma", 0.85)),
            tau=float(data.get("tau", 0.25)),
            eps_floor=float(data.get("eps_floor", 0.15)),
            cooldown_turns=int(data.get("cooldown_turns", 2)),
            seed=int(data.get("seed", 0)),
        )
        engine.total_pulls = int(data.get("total_pulls", 0))
        if "shared_A" in data:
            engine.shared_A = np.asarray(data["shared_A"], dtype=float)
        if "shared_b" in data:
            engine.shared_b = np.asarray(data["shared_b"], dtype=float)
        for arm_id, raw_state in (data.get("arm_states") or {}).items():
            if arm_id in engine.arm_states:
                engine.arm_states[arm_id] = ArmState.from_dict(raw_state)
        if "rng_state" in data:
            engine._rng.bit_generator.state = data["rng_state"]
        return engine
