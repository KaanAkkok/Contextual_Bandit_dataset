"""Standalone FastAPI harness server serving Vue 3 routes + Bandit/Belief/Assistant APIs."""

from __future__ import annotations

import argparse
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from contextual_bandit_dataset.simulation.answer_check import classify_answer
from contextual_bandit_dataset.simulation.bandit_core import NULL_ARM_ID
from contextual_bandit_dataset.simulation.personas import generate_personas
from contextual_bandit_dataset.simulation.quote_generator import generate_quotes

from .assistant_service import AssistantTurnResult, HarnessAssistantService
from .bandit_harness import HarnessBanditEngine, HarnessDecision, resolve_arm
from .belief_state import OfferBeliefState
from .offer_adapter import CanonicalOffer, adapt_catalog, fold_tr, to_vue_offer


@dataclass
class HarnessVisitState:
    visit_id: str
    customer_record: dict[str, Any]
    profile: dict[str, Any]
    raw_quotes: list[dict[str, Any]]
    canonical_offers: list[CanonicalOffer]
    vue_offers: list[dict[str, Any]]
    belief: OfferBeliefState
    behavior: dict[str, Any] = field(
        default_factory=lambda: {
            "dwell_seconds": 0.0,
            "offer_clicks": 0,
            "cheap_offer_clicks": 0,
            "cheap_offer_click_ratio": 0.0,
            "filter_changes": 0,
            "price_filter_uses": 0,
            "imm_filter_uses": 0,
            "coverage_dwell_seconds": 0.0,
            "compare_uses": 0,
            "chat_interactions": 0,
        }
    )
    session_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "stage": "listing",
            "questions_asked": 0,
            "questions_answered": 0,
            "profile_completeness": 0.45,
        }
    )
    answered_slots: set[str] = field(default_factory=set)
    asked_arm_ids: set[str] = field(default_factory=set)
    events: list[dict[str, Any]] = field(default_factory=list)
    chat_history: list[dict[str, Any]] = field(default_factory=list)
    pending_decision: HarnessDecision | None = None
    last_decision: HarnessDecision | None = None
    last_assistant_result: AssistantTurnResult | None = None
    last_chat_response: dict[str, Any] | None = None
    last_settle_results: list[dict[str, Any]] = field(default_factory=list)
    settled: bool = False
    outcome: str | None = None
    bought_offer_id: str | None = None
    exited: bool = False


class SeedSessionRequest(BaseModel):
    visit_id: str | None = None
    persona: dict[str, Any] = Field(default_factory=dict)
    quotes: list[dict[str, Any]] = Field(default_factory=list)
    seed: int = 0


class CustomerLookupReq(BaseModel):
    tc_no: str
    plate_no: str


class CustomerRegisterReq(BaseModel):
    tc_no: str
    plate_no: str
    first_name: str
    last_name: str
    email: str = "user@example.com"
    phone: str = "5550000000"
    vehicle_brand: str = "Fiat"
    vehicle_model: str = "Egea"
    vehicle_year: int = 2022


class CustomerSessionReq(BaseModel):
    customer_id: str


class SessionStartReq(BaseModel):
    session_id: str | None = None
    customer_id: str | None = None
    profile: dict[str, Any] = Field(default_factory=dict)


class TelemetryReq(BaseModel):
    session_id: str
    events: list[dict[str, Any]] = Field(default_factory=list)


class UiDirectiveReq(BaseModel):
    session_id: str | None = None
    profile: dict[str, Any] = Field(default_factory=dict)
    behavior: dict[str, Any] = Field(default_factory=dict)
    session: dict[str, Any] = Field(default_factory=dict)
    include_question: bool = False


class DecideReq(BaseModel):
    session_id: str
    profile: dict[str, Any] = Field(default_factory=dict)
    behavior: dict[str, Any] = Field(default_factory=dict)
    session: dict[str, Any] = Field(default_factory=dict)


class AnswerReq(BaseModel):
    session_id: str
    decision_id: str
    profile_slot: str | None = None
    answer: Any = None
    dismissed: bool = False


class RewardReq(BaseModel):
    decision_id: str
    answered: bool = True
    refused: bool = False
    ignored: bool = False
    entropy_after: float | None = None
    ui_engagement: float = 0.0


class SettleReq(BaseModel):
    session_id: str
    conversion: float = 0.0
    churn: float = 0.0
    outcome: str | None = None
    bought_offer_id: str | None = None
    final_reward_bonus: float = 0.0


class ChatReq(BaseModel):
    visit_id: str | None = None
    session_id: str | None = None
    customer_id: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    answered_slot: str | None = None
    answer_value: str | None = None
    refused: bool = False
    ignored: bool = False


class CompareReq(BaseModel):
    offers: list[dict[str, Any]] = Field(default_factory=list)
    explain: bool = True
    coverage_keys: list[str] = Field(default_factory=list)
    visit_id: str | None = None


def _default_quotes(seed: int = 0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import numpy as np

    rng = np.random.default_rng(seed)
    persona = generate_personas(1, seed=seed)[0]
    quotes = generate_quotes(rng, persona)
    return persona.as_dict(), quotes


def _build_visit_state(
    visit_id: str,
    persona_dict: dict[str, Any],
    raw_quotes: list[dict[str, Any]],
    *,
    seed: int = 0,
    customer_override: dict[str, Any] | None = None,
) -> HarnessVisitState:
    if not raw_quotes:
        fallback_persona, raw_quotes = _default_quotes(seed)
        if not persona_dict:
            persona_dict = fallback_persona

    canonical = adapt_catalog(raw_quotes)
    vue_offers = [to_vue_offer(c) for c in canonical]
    belief = OfferBeliefState(canonical, seed=seed)

    vehicle = persona_dict.get("vehicle") or {}
    sys_prof = dict(persona_dict.get("system_profile") or {})
    if "vehicle_age" not in sys_prof and vehicle.get("vehicle_age") is not None:
        sys_prof["vehicle_age"] = vehicle["vehicle_age"]

    customer_record = customer_override or {
        "id": visit_id,
        "first_name": persona_dict.get("first_name", "Müşteri"),
        "last_name": "SENTETIK",
        "tc_no": "12345678901",
        "plate_no": "34SYN01",
        "vehicles": [
            {
                "vehicle_brand": vehicle.get("brand", "Fiat"),
                "vehicle_model": vehicle.get("model", "Egea"),
                "vehicle_year": vehicle.get("model_year", 2022),
            }
        ],
    }

    return HarnessVisitState(
        visit_id=visit_id,
        customer_record=customer_record,
        profile=sys_prof,
        raw_quotes=list(raw_quotes),
        canonical_offers=canonical,
        vue_offers=vue_offers,
        belief=belief,
    )


def _apply_telemetry_events(visit: HarnessVisitState, events: list[dict[str, Any]], bandit: HarnessBanditEngine) -> None:
    prices = [o.net_amount for o in visit.canonical_offers] or [0.0]
    low_p, high_p = min(prices), max(prices)
    cheap_thresh = low_p + 0.4 * max(high_p - low_p, 1.0)

    belief_events: list[dict[str, Any]] = []
    for raw_evt in events:
        if not isinstance(raw_evt, dict):
            continue
        etype = fold_tr(raw_evt.get("type") or raw_evt.get("event") or "")
        payload = raw_evt.get("payload") or raw_evt.get("detail") or {}
        if not isinstance(payload, dict):
            payload = {}

        visit.events.append({"type": etype, "payload": payload})
        if etype == "offer_click":
            visit.behavior["offer_clicks"] += 1
            price = payload.get("price")
            if price is not None and float(price) <= cheap_thresh:
                visit.behavior["cheap_offer_clicks"] += 1
            clicks = max(visit.behavior["offer_clicks"], 1)
            visit.behavior["cheap_offer_click_ratio"] = round(
                visit.behavior["cheap_offer_clicks"] / clicks, 4
            )
        elif etype in {"coverage_expand", "expand_details"}:
            visit.behavior["coverage_dwell_seconds"] += float(payload.get("seconds") or 5.0)
        elif etype in {"filter_change", "sort_change"}:
            visit.behavior["filter_changes"] += 1
            field_name = fold_tr(payload.get("field") or "")
            sort_val = fold_tr(payload.get("sort") or payload.get("value") or "")
            if field_name == "price_max" or sort_val == "price_asc":
                visit.behavior["price_filter_uses"] += 1
            elif field_name == "imm_min" or sort_val == "imm_desc":
                visit.behavior["imm_filter_uses"] += 1
        elif etype in {"compare_open", "compare_add", "compare_toggle"}:
            visit.behavior["compare_uses"] += 1
        elif etype == "chat_message":
            visit.behavior["chat_interactions"] += 1
        elif etype == "dwell":
            visit.behavior["dwell_seconds"] = max(
                float(visit.behavior["dwell_seconds"]),
                float(payload.get("seconds") or 0.0),
            )
        elif etype == "purchase_click":
            visit.session_stats["stage"] = "checkout"
            if payload.get("offer_id"):
                visit.bought_offer_id = str(payload["offer_id"])
        elif etype == "session_exit":
            visit.exited = True
        elif etype == "proactive_ignored":
            if visit.pending_decision is not None:
                bandit.record_turn_outcome(
                    visit.pending_decision.decision_id,
                    answered=False,
                    refused=False,
                    ignored=True,
                    entropy_after=visit.belief.entropy(),
                    ui_engagement=0.2,
                )
                visit.pending_decision = None

        if payload.get("stage"):
            visit.session_stats["stage"] = str(payload["stage"])
        belief_events.append(raw_evt)

    visit.belief.update_from_ui_events(belief_events)


def create_harness_app(
    *,
    bandit_engine: HarnessBanditEngine | None = None,
    assistant_service: HarnessAssistantService | None = None,
    max_proactive_turns: int = 3,
) -> FastAPI:
    app = FastAPI(title="Contextual Bandit Harness Server", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    engine = bandit_engine or HarnessBanditEngine(seed=0)
    assistant = assistant_service or HarnessAssistantService(fake_mode=True, model_name="")
    visits: dict[str, HarnessVisitState] = {}
    tc_plate_index: dict[tuple[str, str], str] = {}

    app.state.bandit_engine = engine
    app.state.assistant_service = assistant
    app.state.visits = visits
    app.state.max_proactive_turns = int(max_proactive_turns)

    def _get_or_create_visit(visit_id: str | None) -> HarnessVisitState:
        vid = str(visit_id or "default-visit")
        if vid not in visits:
            persona_dict, quotes = _default_quotes(seed=0)
            visits[vid] = _build_visit_state(vid, persona_dict, quotes, seed=0)
        return visits[vid]

    def _is_recommendation_ready(visit: HarnessVisitState) -> tuple[bool, bool]:
        raw_ready = visit.belief.recommendation_ready or (
            visit.last_decision is not None
            and visit.last_decision.phase == "recommend_offer"
        )
        if not raw_ready:
            return False, False
        suppressed = bool(
            (visit.last_decision is not None and visit.last_decision.recommendation_suppressed)
            or engine.is_recommendation_suppressed(visit.visit_id)
        )
        return (not suppressed), suppressed

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def health_ready() -> dict[str, str]:
        return {"status": "ready"}

    @app.post("/harness/session/seed")
    def seed_session(body: SeedSessionRequest) -> dict[str, Any]:
        vid = body.visit_id or uuid.uuid4().hex
        existing_customer = visits[vid].customer_record if vid in visits else None
        visit = _build_visit_state(
            vid,
            body.persona,
            body.quotes,
            seed=body.seed,
            customer_override=existing_customer,
        )
        visits[vid] = visit
        return {
            "visit_id": vid,
            "offer_count": len(visit.canonical_offers),
            "belief": visit.belief.snapshot_dict(),
        }

    @app.get("/harness/state/{visit_id}")
    def harness_state(visit_id: str) -> dict[str, Any]:
        if visit_id not in visits:
            raise HTTPException(status_code=404, detail=f"Unknown visit_id: {visit_id}")
        v = visits[visit_id]
        top, top_prob = v.belief.top_offer()
        ready, suppressed = _is_recommendation_ready(v)
        return {
            "visit_id": v.visit_id,
            "recommendation_ready": ready,
            "recommendation_suppressed": suppressed,
            "recommended_offer_id": top.offer_id if ready else None,
            "entropy": round(v.belief.entropy(), 6),
            "top_offer_prob": round(top_prob, 6),
            "belief": v.belief.snapshot_dict(),
            "behavior": dict(v.behavior),
            "session_stats": dict(v.session_stats),
            "answered_slots": sorted(v.answered_slots),
            "pending_decision": (
                {
                    "decision_id": v.pending_decision.decision_id,
                    "arm_id": v.pending_decision.arm_id,
                    "question": v.pending_decision.question,
                    "options": list(v.pending_decision.options),
                }
                if v.pending_decision
                else None
            ),
            "settled": v.settled,
            "outcome": v.outcome,
            "bought_offer_id": v.bought_offer_id,
            "last_chat_response": v.last_chat_response,
            "settle_results": list(v.last_settle_results),
        }

    @app.post("/customers", status_code=201)
    def register_customer(body: CustomerRegisterReq) -> dict[str, Any]:
        cid = uuid.uuid4().hex
        customer = {
            "id": cid,
            "tc_no": body.tc_no,
            "plate_no": body.plate_no,
            "first_name": body.first_name,
            "last_name": body.last_name,
            "email": body.email,
            "phone": body.phone,
            "vehicles": [
                {
                    "vehicle_brand": body.vehicle_brand,
                    "vehicle_model": body.vehicle_model,
                    "vehicle_year": body.vehicle_year,
                }
            ],
        }
        persona_dict, quotes = _default_quotes(seed=abs(hash(cid)) % 100_000)
        visit = _build_visit_state(
            cid,
            persona_dict,
            quotes,
            seed=0,
            customer_override=customer,
        )
        visits[cid] = visit
        tc_plate_index[(body.tc_no.strip(), body.plate_no.strip().upper())] = cid
        return {"customer": customer, "chat_history": list(visit.chat_history)}

    @app.post("/customers/lookup")
    def lookup_customer(body: CustomerLookupReq) -> dict[str, Any]:
        cid = tc_plate_index.get((body.tc_no.strip(), body.plate_no.strip().upper()))
        if not cid or cid not in visits:
            return {"found": False, "customer": None, "chat_history": []}
        return {
            "found": True,
            "customer": visits[cid].customer_record,
            "chat_history": list(visits[cid].chat_history),
        }

    @app.get("/customers/{customer_id}")
    def get_customer(customer_id: str) -> dict[str, Any]:
        if customer_id not in visits:
            raise HTTPException(status_code=404, detail="Customer not found")
        return visits[customer_id].customer_record

    @app.get("/customers/{customer_id}/chat-history")
    def get_chat_history(customer_id: str) -> list[dict[str, Any]]:
        if customer_id not in visits:
            raise HTTPException(status_code=404, detail="Customer not found")
        return list(visits[customer_id].chat_history)

    @app.get("/customers/{customer_id}/conversations")
    def get_conversations(customer_id: str) -> list[dict[str, Any]]:
        if customer_id not in visits:
            raise HTTPException(status_code=404, detail="Customer not found")
        return []

    @app.post("/auth/customer-session")
    def customer_session(body: CustomerSessionReq) -> dict[str, Any]:
        if body.customer_id not in visits:
            raise HTTPException(status_code=404, detail="Customer not found")
        return {
            "access_token": f"harness-token-{body.customer_id}",
            "token_type": "Bearer",
            "expires_in": 3600,
        }

    @app.get("/offers/sample")
    @app.get("/offers")
    def list_offers(
        visit_id: str | None = Query(default=None),
        session_id: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        vid = visit_id or session_id
        visit = _get_or_create_visit(vid)
        ready, _ = _is_recommendation_ready(visit)
        top, _ = visit.belief.top_offer()
        return [
            to_vue_offer(
                c,
                recommended_offer_id=top.offer_id,
                recommendation_ready=ready,
            )
            for c in visit.canonical_offers
        ]

    @app.get("/offers/meta")
    def offers_meta(visit_id: str | None = Query(default=None)) -> dict[str, Any]:
        visit = _get_or_create_visit(visit_id)
        prices = [o.net_amount for o in visit.canonical_offers] or [0.0]
        return {
            "offer_count": len(visit.canonical_offers),
            "price_min": min(prices),
            "price_max": max(prices),
        }

    @app.post("/compare")
    def compare_offers_local(body: CompareReq) -> dict[str, Any]:
        titles = {
            "KSK-IMM": ("İMM Tutarı", "Zorunlu trafik sigortasını aşan karşı taraf zararlarını karşılar."),
            "KSK-ORJINAL-CAM": ("Cam Değişimi", "Hasar durumunda orijinal veya muadil cam değişim koşulu."),
            "KSK-CAM": ("Cam Değişimi", "Hasar durumunda orijinal veya muadil cam değişim koşulu."),
            "KSK-KA": ("İkame Araç", "Aracınız servisteyken sağlanan geçici araç süresi."),
            "KSK-MNHSR": ("Mini Onarım", "Küçük ölçekli göçük ve boya hasarlarının ücretsiz onarımı."),
            "KSK-MANEVI-TAZMINAT": ("Manevi Tazminat", "Kaza sonrası manevi tazminat taleplerine karşı koruma."),
            "KSK-SERVISSECIMI": ("Servis Seçimi", "Yetkili veya anlaşmalı özel servis kullanım kapsamı."),
            "KSK-YDK-PRC-UYG": ("Parça Türü", "Onarımda orijinal veya eşdeğer parça kullanımı."),
            "KSK-YEDEK-PARCA": ("Parça Türü", "Onarımda orijinal veya eşdeğer parça kullanımı."),
        }
        keys = body.coverage_keys or ["KSK-IMM", "KSK-ORJINAL-CAM", "KSK-KA", "KSK-SERVISSECIMI"]
        insights = []
        for k in keys:
            title, desc = titles.get(k, (k, "Poliçe teminat detayı."))
            cells = []
            for offer in body.offers:
                oid = str(offer.get("OfferId") or offer.get("offerId") or "")
                covs = offer.get("CoverageList") or offer.get("coverageList") or []
                val = next(
                    (
                        c.get("CoverageValue") or c.get("coverageValue")
                        for c in covs
                        if (c.get("CoverageName") or c.get("coverageName")) == k
                    ),
                    "Belirtilmemiş",
                )
                cells.append({"offer_id": oid, "description": f"Teminat değeri: {val}."})
            insights.append(
                {
                    "coverage_key": k,
                    "title": title,
                    "description": desc,
                    "cells": cells,
                }
            )
        return {"explanation": "Teminatlar yerel olarak özetlendi.", "coverage_insights": insights}

    @app.post("/bandit/session")
    def bandit_session(body: SessionStartReq) -> dict[str, Any]:
        vid = body.session_id or body.customer_id or uuid.uuid4().hex
        visit = _get_or_create_visit(vid)
        if body.profile:
            visit.profile.update(body.profile)
        prices = [o.net_amount for o in visit.canonical_offers] or [0.0]
        return {
            "session": {
                "session_id": visit.visit_id,
                "profile": dict(visit.profile),
                "behavior": dict(visit.behavior),
                "session": dict(visit.session_stats),
                "answered_slots": {s: True for s in visit.answered_slots},
            },
            "catalog": {"price_min": min(prices), "price_max": max(prices)},
        }

    @app.post("/bandit/telemetry")
    def bandit_telemetry(body: TelemetryReq) -> dict[str, Any]:
        visit = _get_or_create_visit(body.session_id)
        _apply_telemetry_events(visit, body.events, engine)
        return {
            "session": {
                "session_id": visit.visit_id,
                "behavior": dict(visit.behavior),
                "session": dict(visit.session_stats),
            },
            "belief": visit.belief.snapshot_dict(),
        }

    @app.post("/ui/directive")
    def ui_directive(body: UiDirectiveReq) -> dict[str, Any]:
        visit = _get_or_create_visit(body.session_id)
        if body.profile:
            visit.profile.update(body.profile)
        if body.behavior:
            visit.behavior.update(body.behavior)
        if body.session:
            visit.session_stats.update(body.session)

        ready, _ = _is_recommendation_ready(visit)
        top, top_prob = visit.belief.top_offer()
        rec_id = top.offer_id if ready else None
        return {
            "session_id": visit.visit_id,
            "harness_fixed_ui": True,
            "apply_offer_reordering": False,
            "show_recommendation_badge": ready,
            "recommendation_ready": ready,
            "recommended_offer_id": rec_id,
            "top_offer_prob": round(top_prob, 6),
            "entropy": round(visit.belief.entropy(), 6),
            "proactive_channel": "chat",
            "proactive_question": None,
            "offer_order": [],
            "badges": (
                {"ONERILEN": {"offer_id": rec_id, "label": "ÖNERİLEN"}}
                if ready and rec_id
                else {}
            ),
            "highlighted_coverages": [],
            "offer_scores": {},
            "proactive_message": "",
            "suggested_filters": [],
            "layout": {"sort_by": "default", "explanation_depth": "standard"},
        }

    @app.post("/bandit/decide")
    def bandit_decide(body: DecideReq) -> dict[str, Any]:
        visit = _get_or_create_visit(body.session_id)
        if body.profile:
            visit.profile.update(body.profile)
        if body.behavior:
            visit.behavior.update(body.behavior)
        if body.session:
            visit.session_stats.update(body.session)
        decision = engine.decide(
            visit.visit_id,
            visit.belief,
            profile=visit.profile,
            behavior=visit.behavior,
            session_state=visit.session_stats,
            answered_slots=visit.answered_slots,
            max_proactive_turns=app.state.max_proactive_turns,
        )
        visit.last_decision = decision
        if decision.phase == "ask_or_null" and decision.arm_id != NULL_ARM_ID:
            visit.pending_decision = decision
            visit.asked_arm_ids.add(decision.arm_id)
            visit.session_stats["questions_asked"] += 1
        return {
            "decision_id": decision.decision_id,
            "phase": decision.phase,
            "arm_id": decision.arm_id,
            "should_ask": decision.phase == "ask_or_null" and decision.arm_id != NULL_ARM_ID,
            "question": (
                {
                    "arm_id": decision.arm_id,
                    "text": decision.question,
                    "options": list(decision.options),
                }
                if decision.question
                else None
            ),
            "recommended_offer_id": decision.recommended_offer_id,
            "propensity": decision.propensity,
            "all_propensities": decision.all_propensities,
            "evpi": decision.evpi,
            "eig_by_arm": decision.eig_by_arm,
            "p_null_level": decision.p_null_level,
            "recommendation_suppressed": decision.recommendation_suppressed,
            "decision_entropy_before": round(decision.entropy_before, 6),
            "context_vector": decision.context_vector,
        }

    @app.post("/bandit/answer")
    def bandit_answer(body: AnswerReq) -> dict[str, Any]:
        visit = _get_or_create_visit(body.session_id)
        arm = resolve_arm(body.profile_slot or "")
        slot = arm.profile_slot if arm and arm.profile_slot else (body.profile_slot or "")
        ans_str = "" if body.answer is None else str(body.answer).strip()
        answered = (not body.dismissed) and ans_str not in {"", "__REFUSED__", "__IGNORED__"}

        if answered and slot:
            visit.belief.update_from_answer(slot, ans_str)
            visit.answered_slots.add(slot)
            visit.profile[slot] = ans_str
            visit.session_stats["questions_answered"] = len(visit.answered_slots)

        engine.record_turn_outcome(
            body.decision_id,
            answered=answered,
            refused=bool(body.dismissed),
            ignored=False,
            entropy_after=visit.belief.entropy(),
        )
        if visit.pending_decision and visit.pending_decision.decision_id == body.decision_id:
            visit.pending_decision = None
        return {
            "status": "ok",
            "answered": answered,
            "belief": visit.belief.snapshot_dict(),
        }

    @app.post("/bandit/reward")
    def bandit_reward(body: RewardReq) -> dict[str, Any]:
        engine.record_turn_outcome(
            body.decision_id,
            answered=body.answered,
            refused=body.refused,
            ignored=body.ignored,
            entropy_after=body.entropy_after if body.entropy_after is not None else 0.0,
            ui_engagement=body.ui_engagement,
        )
        return {"status": "ok"}

    @app.post("/bandit/session/settle")
    def bandit_settle(body: SettleReq) -> dict[str, Any]:
        visit = _get_or_create_visit(body.session_id)
        if visit.settled:
            return {"settled": 0, "results": [], "already_settled": True}
        outcome: Literal["buy", "abandon", "max_turns"]
        if body.outcome == "buy":
            outcome = "buy"
        elif body.outcome == "abandon":
            outcome = "abandon"
        elif body.outcome == "max_turns":
            outcome = "max_turns"
        elif body.conversion > 0 or visit.bought_offer_id is not None:
            outcome = "buy"
        elif body.churn > 0 or visit.exited:
            outcome = "abandon"
        else:
            outcome = "max_turns"
        results = engine.settle_session(
            visit.visit_id,
            outcome=outcome,
            final_reward_bonus=body.final_reward_bonus,
        )
        visit.last_settle_results = results
        visit.settled = True
        visit.outcome = outcome
        if body.bought_offer_id:
            visit.bought_offer_id = body.bought_offer_id
        return {"settled": len(results), "results": results, "outcome": outcome}

    @app.get("/bandit/arms")
    def bandit_arms() -> dict[str, Any]:
        from contextual_bandit_dataset.simulation.bandit_core import QUESTION_POOL

        return {
            "arms": [
                {
                    "arm_id": arm.arm_id,
                    "question": arm.question,
                    "profile_slot": arm.profile_slot,
                    "semantic_group": arm.semantic_group,
                    "options": list(arm.options),
                    "is_null_arm": arm.is_null,
                }
                for arm in QUESTION_POOL
            ]
        }

    @app.post("/chat")
    def chat_endpoint(body: ChatReq) -> dict[str, Any]:
        vid = body.visit_id or body.customer_id or body.session_id or "default-visit"
        visit = _get_or_create_visit(vid)
        customer_msg = ""
        if body.messages:
            customer_msg = str(body.messages[-1].get("content") or "").strip()

        extracted_slots: dict[str, str] = {}
        pending = visit.pending_decision
        if pending is not None:
            if body.ignored:
                engine.record_turn_outcome(
                    pending.decision_id,
                    answered=False,
                    refused=False,
                    ignored=True,
                    entropy_after=visit.belief.entropy(),
                )
            elif body.refused:
                engine.record_turn_outcome(
                    pending.decision_id,
                    answered=False,
                    refused=True,
                    ignored=False,
                    entropy_after=visit.belief.entropy(),
                )
            else:
                arm = resolve_arm(body.answered_slot or pending.arm_id)
                slot = arm.profile_slot if arm and arm.profile_slot else (body.answered_slot or "")
                ans_val = (body.answer_value or "").strip()
                if not ans_val and slot:
                    classified = classify_answer(slot, customer_msg)
                    ans_val = classified or (customer_msg if body.answered_slot else "")
                answered = bool(slot and ans_val and ans_val not in {"__REFUSED__", "__IGNORED__"})
                if answered:
                    visit.belief.update_from_answer(slot, ans_val)
                    visit.answered_slots.add(slot)
                    visit.profile[slot] = ans_val
                    visit.session_stats["questions_answered"] = len(visit.answered_slots)
                    extracted_slots[slot] = ans_val
                engine.record_turn_outcome(
                    pending.decision_id,
                    answered=answered,
                    refused=False,
                    ignored=False,
                    entropy_after=visit.belief.entropy(),
                    ui_engagement=0.2 if customer_msg else 0.0,
                )
            visit.pending_decision = None
        elif body.answered_slot and body.answer_value and not body.refused and not body.ignored:
            arm = resolve_arm(body.answered_slot)
            slot = arm.profile_slot if arm and arm.profile_slot else body.answered_slot
            if slot:
                visit.belief.update_from_answer(slot, body.answer_value)
                visit.answered_slots.add(slot)
                visit.profile[slot] = body.answer_value
                visit.session_stats["questions_answered"] = len(visit.answered_slots)
                extracted_slots[slot] = body.answer_value

        if customer_msg:
            visit.behavior["chat_interactions"] += 1
            visit.chat_history.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "user",
                    "content": customer_msg,
                }
            )

        decision = engine.decide(
            visit.visit_id,
            visit.belief,
            profile=visit.profile,
            behavior=visit.behavior,
            session_state=visit.session_stats,
            answered_slots=visit.answered_slots,
            max_proactive_turns=app.state.max_proactive_turns,
        )
        visit.last_decision = decision

        turn_res = assistant.generate_turn(
            customer_message=customer_msg,
            chat_history=visit.chat_history,
            offers=visit.canonical_offers,
            decision=decision,
            belief=visit.belief,
            customer_name=str(visit.customer_record.get("first_name") or "Müşteri"),
        )
        visit.last_assistant_result = turn_res

        if decision.phase == "ask_or_null" and decision.arm_id != NULL_ARM_ID:
            visit.pending_decision = decision
            visit.asked_arm_ids.add(decision.arm_id)
            visit.session_stats["questions_asked"] += 1

        msg_id = uuid.uuid4().hex
        visit.chat_history.append(
            {
                "id": msg_id,
                "role": "assistant",
                "content": turn_res.reply,
                "proactive_question": turn_res.proactive_question,
                "proactive_scenario_id": turn_res.proactive_scenario_id,
                "proactive_options": turn_res.proactive_options,
            }
        )

        probs = visit.belief.offer_posterior()
        offer_belief_probs = {
            o.offer_id: round(float(p), 6)
            for o, p in zip(visit.canonical_offers, probs, strict=True)
        }
        response_payload = {
            "message": turn_res.reply,
            "conversation_id": visit.visit_id,
            "message_id": msg_id,
            "citations": [],
            "memory_citations": [],
            "mentioned_offers": [turn_res.recommended_offer_id]
            if turn_res.recommended_offer_id
            else [],
            "filter_action": None,
            "favorite_action": None,
            "navigate_action": None,
            "proactive_question": turn_res.proactive_question,
            "proactive_scenario_id": turn_res.proactive_scenario_id,
            "proactive_options": turn_res.proactive_options,
            "recommendation_ready": turn_res.recommendation_ready,
            "recommended_offer_id": turn_res.recommended_offer_id,
            "entropy": round(visit.belief.entropy(), 6),
            "top_offer_prob": round(visit.belief.max_offer_prob(), 6),
            "offer_belief_probs": offer_belief_probs,
            "decision_id": decision.decision_id,
            "phase": decision.phase,
            "arm_id": decision.arm_id,
            "propensity": decision.propensity,
            "all_propensities": decision.all_propensities,
            "evpi": decision.evpi,
            "eig_by_arm": decision.eig_by_arm,
            "p_null_level": decision.p_null_level,
            "recommendation_suppressed": decision.recommendation_suppressed,
            "decision_entropy_before": round(decision.entropy_before, 6),
            "context_vector": decision.context_vector,
            "extracted_slots": extracted_slots,
            "guardrail_triggered": turn_res.guardrail_triggered,
            "guardrail_reasons": turn_res.guardrail_reasons,
            "usage": turn_res.usage,
        }
        visit.last_chat_response = response_payload
        return response_payload

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run standalone Bandit Harness FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--fake", action="store_true", default=True)
    mode_group.add_argument("--live", action="store_true")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    args = parser.parse_args()

    fake_mode = not args.live
    app = create_harness_app(
        assistant_service=HarnessAssistantService(
            fake_mode=fake_mode,
            model_name=args.model,
        )
    )
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
