"""Non-circular hybrid customer brain: utility, hazard termination, and SPASM prompt."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from contextual_bandit_dataset.llm.llm_provider import LLMProvider
from contextual_bandit_dataset.simulation.answer_model import JARGON, SENSITIVITY, decide as answer_decide
from contextual_bandit_dataset.simulation.answer_check import leaks_truth
from contextual_bandit_dataset.simulation.dialogue import persona_card
from contextual_bandit_dataset.simulation.personas import Persona
from contextual_bandit_dataset.simulation.conversation import option_text

from .bandit_harness import resolve_arm
from .offer_adapter import CanonicalOffer, fold_tr, parse_budget_tl
from .semantic_env import CustomerAction, SemanticState


CUSTOMER_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "customer_turn",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "reply": {"type": "string"},
                "p_buy": {"type": "number"},
                "p_leave": {"type": "number"},
                "engagement": {"type": "number"},
            },
            "required": ["reply", "p_buy", "p_leave", "engagement"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class HazardStep:
    terminal_event: Literal["buy", "abandon", "continue"]
    p_buy: float
    p_abandon: float
    patience_after: float
    bought_offer_id: str | None = None


def _offer_from_summary(summary: dict[str, Any]) -> CanonicalOffer:
    from .offer_adapter import _parse_deductible, _parse_imm, _parse_ka_days

    imm_tl, imm_unlim = _parse_imm(str(summary.get("imm") or ""))
    return CanonicalOffer(
        offer_id=str(summary.get("offer_id") or ""),
        firm_name=str(summary.get("firm_name") or ""),
        product_name=str(summary.get("product_name") or ""),
        net_amount=float(summary.get("net_amount") or 0.0),
        total_premium=float(summary.get("net_amount") or 0.0),
        discount_amount=0.0,
        imm_limit_tl=imm_tl,
        imm_unlimited=imm_unlim,
        ka_days=_parse_ka_days(str(summary.get("ka") or "")),
        authorized_service="yetkili" in fold_tr(summary.get("service") or ""),
        original_parts=("orijinal" in fold_tr(summary.get("parts") or "") or "orjinal" in fold_tr(summary.get("parts") or "")),
        original_glass=("orijinal" in fold_tr(summary.get("glass") or "") or "orjinal" in fold_tr(summary.get("glass") or "")),
        deductible_pct=_parse_deductible(str(summary.get("deductible") or "")),
    )


def customer_utility(
    persona: Persona,
    offer: CanonicalOffer,
    catalog: list[CanonicalOffer],
) -> float:
    """Non-circular continuous utility U_true(o_i) from persona traits and offer attributes."""
    prices = [o.net_amount for o in catalog] or [offer.net_amount]
    min_p, max_p = min(prices), max(prices)
    price_rel = (offer.net_amount - min_p) / max(max_p - min_p, 1.0) if max_p > min_p else 0.0

    imm_norm = 1.0 if offer.imm_unlimited else min(offer.imm_limit_tl / 10_000_000.0, 0.9)
    ka_norm = min(offer.ka_days / 15.0, 1.0)
    orig_parts = 1.0 if offer.original_parts else 0.0
    auth_service = 1.0 if offer.authorized_service else 0.0
    orig_glass = 1.0 if offer.original_glass else 0.0
    low_ded = max(0.0, 1.0 - min(offer.deductible_pct, 10) / 10.0)

    t = persona.traits
    u = (
        -1.6 * float(t["price_focus"]) * price_rel
        + 0.8 * float(t["coverage_focus"]) * (0.40 * imm_norm + 0.35 * ka_norm + 0.25 * orig_parts)
        + 0.9 * float(t["risk_aversion"]) * (0.35 * auth_service + 0.35 * orig_glass + 0.30 * low_ded)
    )

    _, budget_high, unlimited = parse_budget_tl(persona.slot_truth.get("budget_ceiling", ""))
    if not unlimited and budget_high is not None and offer.net_amount > budget_high:
        over_ratio = min((offer.net_amount - budget_high) / max(budget_high, 1.0), 1.0)
        u -= 0.35 + 1.2 * over_ratio

    return float(u)


def compute_hazard_step(
    persona: Persona,
    state: SemanticState,
    catalog: list[CanonicalOffer],
    *,
    rng: np.random.Generator,
    patience_remaining: float,
    llm_p_buy: float,
    llm_p_leave: float,
    force_continue: bool = False,
) -> HazardStep:
    t = persona.traits
    drain = 0.05 + 0.05 * (1.0 - float(t["patience"]))

    if state.pending_proactive_question:
        arm = resolve_arm(state.pending_scenario_id or "")
        drain += 0.06
        if arm is not None and not arm.is_null:
            jargon = JARGON.get(arm.arm_id, 0.0)
            sens = SENSITIVITY.get(arm.arm_id, 0.0)
            drain += 0.16 * jargon * (1.0 - float(t["insurance_literacy"]))
            drain += 0.10 * sens * float(t["privacy_concern"])

    patience_after = max(0.0, round(float(patience_remaining) - drain, 6))

    kappa_list = 0.28
    kappa_leave = 0.24
    h_buy_base = min(0.85, kappa_list * max(0.0, min(1.0, float(llm_p_buy))))

    m_eff = 1.0
    if state.recommendation_ready and state.recommended_offer_id and catalog:
        rec = next((o for o in catalog if o.offer_id == state.recommended_offer_id), None)
        if rec is not None:
            utils = [customer_utility(persona, o, catalog) for o in catalog]
            u_min, u_max = min(utils), max(utils)
            u_rec = customer_utility(persona, rec, catalog)
            fit_norm = (u_rec - u_min) / max(u_max - u_min, 1e-6) if u_max > u_min else 0.5
            m_eff = 0.65 + 1.35 * fit_norm

    p_buy = float(np.clip(h_buy_base * m_eff, 0.0, 0.92))
    p_abandon = float(
        np.clip(
            kappa_leave * max(0.0, min(1.0, float(llm_p_leave)))
            + (0.18 if patience_after < 0.15 else 0.0),
            0.0,
            0.90,
        )
    )

    if patience_after <= 0.0 and not force_continue:
        return HazardStep(
            terminal_event="abandon",
            p_buy=0.0,
            p_abandon=1.0,
            patience_after=0.0,
            bought_offer_id=None,
        )

    if not force_continue:
        draw = float(rng.random())
        if draw < p_buy:
            if state.recommended_offer_id and m_eff >= 1.1:
                chosen_id = state.recommended_offer_id
            elif catalog:
                # Bounded-rational listing choice (softmax over observable price/coverage heuristic, not oracle argmax)
                prices = [o.net_amount for o in catalog]
                p_min, p_max = min(prices), max(prices)
                p_span = max(p_max - p_min, 1.0)
                scores = np.array(
                    [
                        0.55 * customer_utility(persona, o, catalog)
                        - 0.35 * float(persona.traits["price_focus"]) * ((o.net_amount - p_min) / p_span)
                        for o in catalog
                    ],
                    dtype=float,
                )
                logits = (scores - np.max(scores)) / 0.45
                probs = np.exp(logits)
                probs = probs / np.sum(probs)
                chosen_idx = int(rng.choice(len(catalog), p=probs))
                chosen_id = catalog[chosen_idx].offer_id
            else:
                chosen_id = state.offers[0]["offer_id"] if state.offers else None
            return HazardStep(
                terminal_event="buy",
                p_buy=p_buy,
                p_abandon=p_abandon,
                patience_after=patience_after,
                bought_offer_id=chosen_id,
            )
        if draw < p_buy + p_abandon:
            return HazardStep(
                terminal_event="abandon",
                p_buy=p_buy,
                p_abandon=p_abandon,
                patience_after=patience_after,
                bought_offer_id=None,
            )

    return HazardStep(
        terminal_event="continue",
        p_buy=p_buy,
        p_abandon=p_abandon,
        patience_after=patience_after,
        bought_offer_id=None,
    )


def build_customer_prompt(persona: Persona, state: SemanticState) -> str:
    """Build an egocentric SPASM customer prompt with zero bandit/utility leakage."""
    offer_lines = []
    for i, o in enumerate(state.offers, start=1):
        rec_tag = " [ÖNERİLEN]" if o.get("recommendation_tag") == "ONERILEN" else ""
        offer_lines.append(
            f"{i}) {o.get('firm_name')} - {o.get('product_name')}: "
            f"{int(round(float(o.get('net_amount') or 0))):,} TL{rec_tag}".replace(",", ".")
        )
    history_lines = [
        f"{'Asistan' if m.get('role') == 'assistant' else 'Sen'}: {m.get('content', '')}"
        for m in state.chat_history[-6:]
    ]
    pending_line = (
        f"\nAsistanın son sorusu: {state.pending_proactive_question}"
        if state.pending_proactive_question
        else ""
    )

    return (
        "Bir sigorta karşılaştırma sitesinde kasko tekliflerini inceleyen gerçek bir müşterisin.\n"
        "Türkçe, kısa ve günlük dilde yanıt ver. Yalnızca kendi gördüğün arayüz üzerinden hareket et.\n\n"
        f"# Sen kimsin\n{persona_card(persona)}\n\n"
        f"# Ekranda gördüğün teklifler (Sıralama: {state.sort_by})\n"
        + ("\n".join(offer_lines) or "(teklif yok)")
        + "\n\n# Sohbet\n"
        + ("\n".join(history_lines) or "(henüz mesaj yok)")
        + pending_line
        + "\n\nYanıtını JSON olarak döndür: "
        '{"reply": "...", "p_buy": 0.0-1.0, "p_leave": 0.0-1.0, "engagement": 0.0-1.0}.'
    )


def _fake_reply_for_slot(slot: str, answer_opt: str) -> str:
    templates = {
        "budget_ceiling": f"Bütçem {answer_opt} civarında.",
        "needs_replacement_car": f"İkame araç konusunda {answer_opt.lower()} diyebilirim.",
        "imm_preference": f"İMM limiti için {answer_opt.lower()}.",
        "original_parts_importance": f"Orijinal parça benim için {answer_opt.lower()}.",
        "service_preference": f"Servis olarak {answer_opt.lower()} tercih ederim.",
        "deductible_tolerance": f"Muafiyet konusunda {answer_opt.lower()}.",
        "usage_profile": f"Aracı genelde {answer_opt.lower()} kullanıyorum.",
        "has_second_car": f"İkinci araç durumu: {answer_opt.lower()}.",
        "damage_history": f"Hasar kaydı: {answer_opt.lower()}.",
    }
    return templates.get(slot, answer_opt)


def _fake_refusal(persona: Persona) -> str:
    if persona.traits["privacy_concern"] > 0.65:
        return "Bu bilgiyi paylaşmak istemiyorum, tekliflere bakmaya devam edeceğim."
    if persona.traits["insurance_literacy"] < 0.30:
        return "Tam anlamadım, geçelim lütfen."
    return "Şu an cevap vermek istemiyorum, sadece teklifleri inceliyorum."


class CustomerBrain:
    """Hybrid SPASM customer policy supporting --fake and Gemini Live modes."""

    def __init__(
        self,
        *,
        model_name: str,
        fake_mode: bool = True,
        base_url: str | None = None,
        api_key: str | None = None,
        seed: int | None = None,
        temperature: float = 0.7,
        llm_client: object | None = None,
    ) -> None:
        self.fake_mode = bool(fake_mode)
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        self.seed = seed
        self.temperature = float(temperature)
        self._llm = llm_client

    def _ensure_llm(self) -> Any:
        if self._llm is None:
            self._llm = LLMProvider(
                model_name=self.model_name,
                base_url=self.base_url,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=512 if "gemini-3" in self.model_name or self.base_url else 180,
                seed=self.seed,
                response_format=CUSTOMER_JSON_SCHEMA if self.base_url else None,
                disable_thinking="qwen3" in self.model_name.lower(),
            ).get_llm()
        return self._llm

    def _estimate_probs_and_reply(
        self,
        persona: Persona,
        state: SemanticState,
        catalog: list[CanonicalOffer],
        directive_hint: str,
    ) -> tuple[float, float, float, str | None, dict[str, Any]]:
        t = persona.traits
        base_buy = 0.14 + 0.14 * float(t["patience"]) + 0.10 * (1.0 - float(t["price_focus"]))
        if state.recommendation_ready and state.recommended_offer_id and catalog:
            rec = next((o for o in catalog if o.offer_id == state.recommended_offer_id), None)
            if rec is not None:
                utils = [customer_utility(persona, o, catalog) for o in catalog]
                if max(utils) > min(utils):
                    fit = (customer_utility(persona, rec, catalog) - min(utils)) / (max(utils) - min(utils))
                else:
                    fit = 0.5
                base_buy += 0.35 * fit

        base_leave = 0.12 + 0.18 * (1.0 - float(t["patience"])) + (0.08 if state.turn_idx >= 3 else 0.0)
        engagement = float(np.clip(0.35 + 0.4 * float(t["chattiness"]) + 0.25 * float(t["patience"]), 0.1, 0.95))

        if self.fake_mode and self._llm is None:
            return (
                float(np.clip(base_buy, 0.02, 0.90)),
                float(np.clip(base_leave, 0.02, 0.85)),
                engagement,
                None,
                {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "json_parse_error": False,
                    "json_parse_retries": 0,
                },
            )

        t0 = time.perf_counter()
        llm = self._ensure_llm()
        prompt_text = build_customer_prompt(persona, state) + f"\nTalimat: {directive_hint}"
        from .assistant_service import extract_text_content

        p_buy, p_leave, eng, reply_txt = base_buy, base_leave, engagement, None
        in_tok = 0
        out_tok = 0
        parse_failed = True
        retries = 0
        max_attempts = 2

        for attempt in range(max_attempts):
            if attempt == 0:
                messages = [("human", prompt_text)]
            else:
                retries += 1
                messages = [
                    (
                        "human",
                        prompt_text
                        + '\nÖNEMLİ: Yanıtın SADECE geçerli bir JSON nesnesi olsun: '
                        '{"reply": "...", "p_buy": 0.2, "p_leave": 0.1, "engagement": 0.5}',
                    )
                ]

            msg = llm.invoke(messages)
            content = extract_text_content(getattr(msg, "content", msg))
            meta = getattr(msg, "usage_metadata", None) or {}
            in_tok += int(meta.get("input_tokens", 0) or 0)
            out_tok += int(meta.get("output_tokens", 0) or 0)

            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.DOTALL)
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict) and "p_buy" in parsed and "p_leave" in parsed:
                    reply_txt = str(parsed.get("reply") or "").strip() or None
                    p_buy = float(np.clip(float(parsed["p_buy"]), 0.01, 0.95))
                    p_leave = float(np.clip(float(parsed["p_leave"]), 0.01, 0.95))
                    eng = float(np.clip(float(parsed.get("engagement", engagement)), 0.0, 1.0))
                    parse_failed = False
                    break
            except (ValueError, TypeError):
                pass

        return (
            p_buy,
            p_leave,
            eng,
            reply_txt,
            {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "json_parse_error": parse_failed,
                "json_parse_retries": retries,
            },
        )

    def step_policy(
        self,
        persona: Persona,
        state: SemanticState,
        rng: np.random.Generator,
        patience: float,
        *,
        catalog: list[CanonicalOffer] | None = None,
    ) -> tuple[CustomerAction, HazardStep, dict[str, Any]]:
        resolved_catalog = catalog or [_offer_from_summary(o) for o in state.offers]

        pending_arm = resolve_arm(state.pending_scenario_id or "") if state.pending_proactive_question else None
        will_answer = False
        truth_raw = ""
        truth_opt = ""
        ignore_via_browse = False

        if pending_arm is not None and not pending_arm.is_null:
            _, dec = answer_decide(persona, pending_arm.arm_id, int(rng.integers(0, 2**31)))
            will_answer = bool(dec)
            truth_raw = persona.slot_truth.get(pending_arm.profile_slot, "")
            truth_opt = option_text(pending_arm.arm_id, truth_raw)
            p_ignore = float(
                np.clip(
                    0.35 * (1.0 - float(persona.traits["chattiness"]))
                    + 0.15 * float(persona.traits["privacy_concern"])
                    + (0.12 if state.turn_idx > 0 else 0.0),
                    0.08,
                    0.50,
                )
            )
            if rng.random() < p_ignore:
                ignore_via_browse = True
                directive_hint = "Asistanın sorusuna cevap vermeden teklifleri incelemeye devam et."
            elif will_answer:
                directive_hint = f"Asistanın sorusuna doğru bilginle kısa cevap ver: {truth_opt}."
            else:
                directive_hint = "Asistanın sorusunu cevaplamayı kibarca veya kısaca reddet."
        else:
            directive_hint = "Teklifler hakkında kısa bir soru sor veya fiyat/teminatları incele."

        llm_p_buy, llm_p_leave, eng, llm_reply, usage_meta = self._estimate_probs_and_reply(
            persona, state, resolved_catalog, directive_hint
        )
        hazard = compute_hazard_step(
            persona,
            state,
            resolved_catalog,
            rng=rng,
            patience_remaining=patience,
            llm_p_buy=llm_p_buy,
            llm_p_leave=llm_p_leave,
        )

        meta = {
            "p_buy": hazard.p_buy,
            "p_abandon": hazard.p_abandon,
            "engagement": eng,
            "usage": usage_meta,
            "will_answer": will_answer,
            "ignore_via_browse": ignore_via_browse,
            "llm_p_buy": llm_p_buy,
            "llm_p_leave": llm_p_leave,
            "patience_before": patience,
            "patience_after": hazard.patience_after,
        }

        if hazard.terminal_event == "buy":
            target = hazard.bought_offer_id or (state.offers[0]["offer_id"] if state.offers else None)
            return CustomerAction(action_type="buy_offer", offer_id=target), hazard, meta
        if hazard.terminal_event == "abandon":
            return CustomerAction(action_type="abandon"), hazard, meta

        if pending_arm is not None and not pending_arm.is_null:
            if ignore_via_browse:
                if state.offers:
                    if persona.traits["price_focus"] >= 0.55 and state.sort_by != "price_asc":
                        return (
                            CustomerAction(
                                action_type="ignore_proactive_and_browse",
                                follow_up_ui_action="sort_offers",
                                sort_by="price_asc",
                            ),
                            hazard,
                            meta,
                        )
                    target_oid = (
                        state.offers[-1]["offer_id"]
                        if persona.traits["coverage_focus"] >= 0.55
                        else state.offers[0]["offer_id"]
                    )
                    follow = "expand_card" if state.expanded_offer_id != target_oid else "toggle_compare"
                    return (
                        CustomerAction(
                            action_type="ignore_proactive_and_browse",
                            follow_up_ui_action=follow,
                            offer_id=target_oid,
                        ),
                        hazard,
                        meta,
                    )
            if will_answer:
                reply = llm_reply or _fake_reply_for_slot(pending_arm.profile_slot, truth_opt)
                return (
                    CustomerAction(
                        action_type="chat_reply",
                        chat_text=reply,
                        answered_slot=pending_arm.profile_slot,
                        answer_value=truth_opt,
                        refused=False,
                    ),
                    hazard,
                    meta,
                )
            reply = llm_reply or _fake_refusal(persona)
            if reply and leaks_truth(slot=pending_arm.profile_slot, truth=truth_raw or truth_opt, reply=reply):
                reply = _fake_refusal(persona)
            return (
                CustomerAction(
                    action_type="chat_reply",
                    chat_text=reply,
                    refused=True,
                ),
                hazard,
                meta,
            )

        # No pending proactive question: choose trait-driven browse or FAQ chat turn
        if state.turn_idx == 0:
            if persona.traits["price_focus"] > 0.60 and state.sort_by == "default":
                return CustomerAction(action_type="sort_offers", sort_by="price_asc"), hazard, meta
            if persona.traits["coverage_focus"] > 0.60 and state.offers and not state.expanded_offer_id:
                return CustomerAction(action_type="expand_card", offer_id=state.offers[-1]["offer_id"]), hazard, meta
            if persona.traits["insurance_literacy"] < 0.35:
                return (
                    CustomerAction(action_type="chat_reply", chat_text="İMM ve muafiyet ne anlama geliyor?"),
                    hazard,
                    meta,
                )

        if state.turn_idx % 2 == 1 and state.offers and len(state.compared_ids) < 2 and persona.traits["coverage_focus"] > 0.45:
            next_oid = next((o["offer_id"] for o in state.offers if o["offer_id"] not in state.compared_ids), state.offers[0]["offer_id"])
            return CustomerAction(action_type="toggle_compare", offer_id=next_oid), hazard, meta

        opening_q = (
            "En uygun fiyatlı kasko hangisi?"
            if persona.traits["price_focus"] >= 0.55
            else "Teminatları güçlü olan teklif hakkında bilgi verir misiniz?"
        )
        return CustomerAction(action_type="chat_reply", chat_text=llm_reply or opening_q), hazard, meta
