"""Explicit S=64 posterior belief tracker over optimal kasko offers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .offer_adapter import (
    CanonicalOffer,
    fold_tr,
    offer_feature_vector,
    parse_budget_tl,
    slot_compatibility,
)


@dataclass(frozen=True)
class OfferHypothesis:
    hyp_id: int
    archetype: str
    w_price: float
    w_imm: float
    w_ka: float
    w_service: float
    w_parts: float
    w_glass: float
    w_low_deductible: float
    budget_cap_tl: float | None


_BUDGET_GRID_BY_ARCHETYPE: dict[str, tuple[float | None, ...]] = {
    "price_sensitive": (22_000.0, 28_000.0, 35_000.0, None),
    "value_seeking": (28_000.0, 35_000.0, 45_000.0, None),
    "risk_averse": (35_000.0, 45_000.0, None, None),
}

_NON_INFORMATIVE = {
    "",
    "__refused__",
    "__ignored__",
    "emin degilim",
    "imm nedir?",
    "imm nedir",
    "bilmiyorum",
    "kararsizim",
    "paylasmak istemiyorum",
}


def _build_hypotheses(n_hypotheses: int, seed: int) -> list[OfferHypothesis]:
    rng = np.random.default_rng(seed)
    n_price = max(1, round(n_hypotheses * 22 / 64))
    n_value = max(1, round(n_hypotheses * 21 / 64))
    n_risk = max(1, n_hypotheses - n_price - n_value)
    counts = (
        [("price_sensitive", n_price)]
        + [("value_seeking", n_value)]
        + [("risk_averse", n_risk)]
    )

    hyps: list[OfferHypothesis] = []
    idx = 0
    for archetype, count in counts:
        grid = _BUDGET_GRID_BY_ARCHETYPE[archetype]
        for k in range(count):
            cap = grid[k % len(grid)]
            if archetype == "price_sensitive":
                w_price = float(rng.uniform(1.4, 2.5))
                w_imm = float(rng.uniform(0.05, 0.35))
                w_ka = float(rng.uniform(0.05, 0.45))
                w_service = float(rng.uniform(0.0, 0.25))
                w_parts = float(rng.uniform(0.0, 0.25))
                w_glass = float(rng.uniform(0.0, 0.20))
                w_low_ded = float(rng.uniform(0.0, 0.30))
            elif archetype == "value_seeking":
                w_price = float(rng.uniform(0.55, 1.25))
                w_imm = float(rng.uniform(0.35, 0.85))
                w_ka = float(rng.uniform(0.35, 0.85))
                w_service = float(rng.uniform(0.25, 0.70))
                w_parts = float(rng.uniform(0.25, 0.70))
                w_glass = float(rng.uniform(0.15, 0.50))
                w_low_ded = float(rng.uniform(0.20, 0.60))
            else:
                w_price = float(rng.uniform(0.05, 0.45))
                w_imm = float(rng.uniform(0.80, 1.45))
                w_ka = float(rng.uniform(0.55, 1.15))
                w_service = float(rng.uniform(0.60, 1.20))
                w_parts = float(rng.uniform(0.60, 1.20))
                w_glass = float(rng.uniform(0.45, 0.90))
                w_low_ded = float(rng.uniform(0.50, 1.00))

            hyps.append(
                OfferHypothesis(
                    hyp_id=idx,
                    archetype=archetype,
                    w_price=round(w_price, 4),
                    w_imm=round(w_imm, 4),
                    w_ka=round(w_ka, 4),
                    w_service=round(w_service, 4),
                    w_parts=round(w_parts, 4),
                    w_glass=round(w_glass, 4),
                    w_low_deductible=round(w_low_ded, 4),
                    budget_cap_tl=cap,
                )
            )
            idx += 1
    return hyps[:n_hypotheses]


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _entropy(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    if p.size <= 1:
        return 0.0
    return float(-np.sum(p * np.log(p)))


class OfferBeliefState:
    """Posterior distribution over S=64 customer preference hypotheses and optimal offers."""

    def __init__(
        self,
        offers: list[CanonicalOffer],
        *,
        n_hypotheses: int = 64,
        seed: int = 0,
        entropy_threshold: float = 0.70,
        top_prob_threshold: float = 0.55,
        choice_temperature: float = 4.5,
        ui_temperature: float = 0.25,
    ) -> None:
        self.offers = list(offers)
        self.entropy_threshold = float(entropy_threshold)
        self.top_prob_threshold = float(top_prob_threshold)
        self.choice_temperature = float(choice_temperature)
        self.ui_temperature = float(ui_temperature)
        self.hypotheses = _build_hypotheses(n_hypotheses, seed)
        self._offer_id_to_idx = {o.offer_id: i for i, o in enumerate(self.offers)}
        self.log_weights = np.zeros(len(self.hypotheses), dtype=float)
        self.answered_info_slots: set[str] = set()

        self._q_offer = self._build_hypothesis_offer_matrix()

    def _build_hypothesis_offer_matrix(self) -> np.ndarray:
        n_h = len(self.hypotheses)
        n_o = len(self.offers)
        if n_o == 0:
            return np.zeros((n_h, 0), dtype=float)
        if n_o == 1:
            return np.ones((n_h, 1), dtype=float)

        feats = [offer_feature_vector(o, self.offers) for o in self.offers]
        scores = np.zeros((n_h, n_o), dtype=float)
        for s_idx, h in enumerate(self.hypotheses):
            for j, (offer, f) in enumerate(zip(self.offers, feats, strict=True)):
                u = (
                    -h.w_price * f["price_norm"]
                    + h.w_imm * f["imm_norm"]
                    + h.w_ka * f["ka_norm"]
                    + h.w_service * f["auth_service"]
                    + h.w_parts * f["orig_parts"]
                    + h.w_glass * f["orig_glass"]
                    + h.w_low_deductible * f["low_deductible"]
                )
                if h.budget_cap_tl is not None and offer.net_amount > h.budget_cap_tl:
                    over = min(
                        (offer.net_amount - h.budget_cap_tl) / max(h.budget_cap_tl, 1.0),
                        1.0,
                    )
                    u -= 0.4 + 1.4 * over
                scores[s_idx, j] = u
        return _softmax(self.choice_temperature * scores, axis=1)

    @property
    def recommendation_ready(self) -> bool:
        if len(self.offers) <= 1:
            return True
        if self.max_offer_prob() >= self.top_prob_threshold:
            return True
        return len(self.offers) >= 3 and self.entropy() <= self.entropy_threshold

    def hypothesis_posterior(self) -> np.ndarray:
        return _softmax(self.log_weights)

    def offer_posterior(self) -> np.ndarray:
        if not self.offers:
            return np.array([], dtype=float)
        if len(self.offers) == 1:
            return np.array([1.0], dtype=float)
        p_hyp = self.hypothesis_posterior()
        p_offer = p_hyp @ self._q_offer
        total = float(np.sum(p_offer))
        return p_offer / total if total > 0 else np.full(len(self.offers), 1.0 / len(self.offers))

    def entropy(self) -> float:
        if len(self.offers) <= 1:
            return 0.0
        return _entropy(self.offer_posterior())

    def max_offer_prob(self) -> float:
        if not self.offers:
            return 0.0
        if len(self.offers) == 1:
            return 1.0
        return float(np.max(self.offer_posterior()))

    def top_offer(self) -> tuple[CanonicalOffer, float]:
        if not self.offers:
            raise ValueError("No offers in OfferBeliefState")
        if len(self.offers) == 1:
            return self.offers[0], 1.0
        probs = self.offer_posterior()
        best_idx = int(
            max(
                range(len(self.offers)),
                key=lambda i: (round(float(probs[i]), 9), -self.offers[i].net_amount),
            )
        )
        return self.offers[best_idx], float(probs[best_idx])

    def _trait_alignment(self, slot: str, answer_text: str) -> np.ndarray:
        folded = fold_tr(answer_text)
        n_h = len(self.hypotheses)
        align = np.zeros(n_h, dtype=float)

        if slot == "budget_ceiling":
            low, high, unlimited = parse_budget_tl(answer_text)
            for i, h in enumerate(self.hypotheses):
                if unlimited:
                    align[i] = 0.8 if h.budget_cap_tl is None else -0.4
                elif high is not None:
                    if h.budget_cap_tl is None:
                        align[i] = 0.3 if high >= 45_000 else -0.7
                    elif h.budget_cap_tl <= high * 1.15:
                        if low is not None and low > 0 and h.budget_cap_tl < low * 0.8:
                            align[i] = -0.2
                        else:
                            align[i] = 0.9
                    else:
                        align[i] = -0.8
            return align

        if slot == "needs_replacement_car":
            ka = np.array([h.w_ka for h in self.hypotheses])
            if "evet" in folded or "sart" in folded:
                return (ka - ka.mean()) / max(ka.std(), 1e-6)
            if "gerek yok" in folded or "hayir" in folded:
                return -(ka - ka.mean()) / max(ka.std(), 1e-6)
            return align

        if slot == "imm_preference":
            imm = np.array([h.w_imm for h in self.hypotheses])
            if "en yuksek" in folded or "yuksek" in folded or "evet" in folded:
                return (imm - imm.mean()) / max(imm.std(), 1e-6)
            return align

        if slot == "original_parts_importance":
            parts = np.array([h.w_parts for h in self.hypotheses])
            if "cok onemli" in folded:
                return (parts - parts.mean()) / max(parts.std(), 1e-6)
            if "onemli degil" in folded:
                return -(parts - parts.mean()) / max(parts.std(), 1e-6)
            return align

        if slot == "service_preference":
            svc = np.array([h.w_service for h in self.hypotheses])
            if "yetkili" in folded:
                return (svc - svc.mean()) / max(svc.std(), 1e-6)
            if "serbest" in folded or "ozel" in folded:
                return -(svc - svc.mean()) / max(svc.std(), 1e-6)
            return align

        if slot == "deductible_tolerance":
            ded = np.array([h.w_low_deductible for h in self.hypotheses])
            if "dusuk" in folded:
                return (ded - ded.mean()) / max(ded.std(), 1e-6)
            if "yuksek" in folded or "prim" in folded:
                return -(ded - ded.mean()) / max(ded.std(), 1e-6)
            return align

        return align

    def _answer_log_likelihood(
        self, slot: str, answer_text: str, *, scale: float = 4.2
    ) -> np.ndarray | None:
        folded = fold_tr(answer_text)
        if (
            len(self.offers) <= 1
            or slot == "damage_history"
            or folded in _NON_INFORMATIVE
            or "paylasmak istemiyorum" in folded
        ):
            return None

        compat = np.array(
            [slot_compatibility(slot, answer_text, o) for o in self.offers],
            dtype=float,
        )
        if float(np.max(compat) - np.min(compat)) < 1e-9:
            return None

        pref_compat = self._q_offer @ compat
        trait_align = self._trait_alignment(slot, answer_text)
        return scale * (0.72 * pref_compat + 0.28 * trait_align)

    def update_from_answer(self, slot: str, answer_text: str) -> None:
        log_lik = self._answer_log_likelihood(slot, answer_text)
        if log_lik is None:
            return
        self.log_weights = self.log_weights + log_lik
        self.log_weights -= np.max(self.log_weights)
        self.answered_info_slots.add(slot)

    def update_from_ui_events(self, events: list[dict[str, Any]]) -> None:
        if len(self.offers) <= 1 or not events:
            return

        w_price = np.array([h.w_price for h in self.hypotheses], dtype=float)
        w_price_z = (w_price - w_price.mean()) / max(w_price.std(), 1e-6)
        w_imm = np.array([h.w_imm for h in self.hypotheses], dtype=float)
        w_imm_z = (w_imm - w_imm.mean()) / max(w_imm.std(), 1e-6)
        w_cov = np.array(
            [h.w_imm + h.w_parts + h.w_service for h in self.hypotheses], dtype=float
        )
        w_cov_z = (w_cov - w_cov.mean()) / max(w_cov.std(), 1e-6)

        tau = self.ui_temperature
        for raw_evt in events:
            if not isinstance(raw_evt, dict):
                continue
            etype = fold_tr(raw_evt.get("event") or raw_evt.get("type") or "")
            detail = raw_evt.get("detail") or raw_evt.get("payload") or {}
            if not isinstance(detail, dict):
                detail = {}

            offer_id = raw_evt.get("offer_id") or detail.get("offer_id")
            sort_val = fold_tr(detail.get("sort") or raw_evt.get("sort") or "")
            field_name = fold_tr(detail.get("field") or "")
            field_val = detail.get("value")

            if etype in {"filter_change", "sort_change"}:
                if sort_val == "price_asc" or field_name == "price_max" or (
                    field_name == "sort" and fold_tr(field_val) == "price_asc"
                ):
                    self.log_weights += tau * w_price_z
                    if field_name == "price_max" and field_val is not None:
                        try:
                            cap = float(field_val)
                            within = np.array(
                                [1.0 if o.net_amount <= cap else -0.5 for o in self.offers]
                            )
                            self.log_weights += tau * (self._q_offer @ within)
                        except (TypeError, ValueError):
                            pass
                elif (
                    sort_val in {"imm_desc", "price_desc"}
                    or field_name == "imm_min"
                    or (field_name == "sort" and fold_tr(field_val) == "imm_desc")
                ):
                    self.log_weights += tau * w_imm_z
                elif field_name == "cam_type" and "orijinal" in fold_tr(field_val):
                    self.log_weights += tau * w_cov_z

            elif etype in {
                "offer_click",
                "coverage_expand",
                "expand_details",
                "compare_add",
                "compare_toggle",
            }:
                if offer_id is not None and str(offer_id) in self._offer_id_to_idx:
                    idx = self._offer_id_to_idx[str(offer_id)]
                    q_col = self._q_offer[:, idx]
                    q_z = (q_col - q_col.mean()) / max(q_col.std(), 1e-6)
                    weight = 1.4 if etype in {"expand_details", "coverage_expand", "compare_toggle", "compare_add"} else 1.0
                    self.log_weights += tau * weight * q_z

        self.log_weights -= np.max(self.log_weights)

    def eig(self, slot: str, options: tuple[str, ...]) -> float:
        """Expected entropy reduction (expected info gain) H(O*|H_t) - E_y[H(O*|H_t, y)] for asking `slot`."""
        if len(self.offers) <= 1 or slot == "damage_history" or not options:
            return 0.0

        raw_logs: list[np.ndarray] = []
        informative_count = 0
        for opt in options:
            ll = self._answer_log_likelihood(slot, opt, scale=3.0)
            if ll is None:
                raw_logs.append(np.zeros(len(self.hypotheses), dtype=float))
            else:
                raw_logs.append(ll)
                informative_count += 1

        if informative_count == 0:
            return 0.0

        # Proper conditional answer likelihood L(y | theta_s) normalized across options
        mat = np.stack(raw_logs, axis=1)  # (S, n_opts)
        cond_y_given_s = _softmax(mat, axis=1)

        p_hyp = self.hypothesis_posterior()  # (S,)
        h_cur = self.entropy()
        expected_h_after = 0.0

        for opt_idx in range(len(options)):
            likelihood_y = cond_y_given_s[:, opt_idx]
            joint = p_hyp * likelihood_y
            p_y = float(np.sum(joint))
            if p_y <= 1e-12:
                continue
            post_s = joint / p_y
            post_offer = post_s @ self._q_offer
            expected_h_after += p_y * _entropy(post_offer)

        return float(max(0.0, h_cur - expected_h_after))

    def snapshot_dict(self) -> dict[str, Any]:
        probs = self.offer_posterior()
        top, top_prob = self.top_offer()
        return {
            "offer_probs": {
                o.offer_id: round(float(p), 6)
                for o, p in zip(self.offers, probs, strict=True)
            },
            "entropy": round(self.entropy(), 6),
            "top_offer_id": top.offer_id,
            "top_offer_prob": round(float(top_prob), 6),
            "recommendation_ready": self.recommendation_ready,
            "answered_info_slots": sorted(self.answered_info_slots),
        }
