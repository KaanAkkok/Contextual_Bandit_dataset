"""Mode A headless Semantic UI driver over the FastAPI harness server."""

from __future__ import annotations

import uuid
from typing import Any, Literal

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from contextual_bandit_dataset.simulation.personas import Persona

from .offer_adapter import fold_tr
from .server import create_harness_app


class SemanticState(BaseModel):
    session_id: str
    turn_idx: int
    active_route: Literal["/", "/comparison"] = "/"
    sort_by: str = "default"
    expanded_offer_id: str | None = None
    compared_ids: list[str] = Field(default_factory=list)
    offers: list[dict[str, Any]] = Field(default_factory=list)
    chat_history: list[dict[str, Any]] = Field(default_factory=list)
    pending_proactive_question: str | None = None
    pending_scenario_id: str | None = None
    pending_options: list[str] = Field(default_factory=list)
    recommendation_ready: bool = False
    recommended_offer_id: str | None = None
    top_offer_prob: float = 0.0
    entropy: float = 0.0
    terminal: bool = False
    outcome: Literal["buy", "abandon", "max_turns"] | None = None
    bought_offer_id: str | None = None


class CustomerAction(BaseModel):
    action_type: Literal[
        "sort_offers",
        "expand_card",
        "toggle_compare",
        "open_compare",
        "chat_reply",
        "ignore_proactive_and_browse",
        "buy_offer",
        "abandon",
    ]
    offer_id: str | None = None
    sort_by: str | None = None
    chat_text: str | None = None
    answered_slot: str | None = None
    answer_value: str | None = None
    refused: bool = False
    follow_up_ui_action: str | None = None


def _summarize_vue_offer(raw_vue: dict[str, Any]) -> dict[str, Any]:
    cov_map = {
        str(c.get("CoverageName") or ""): str(c.get("CoverageValue") or "")
        for c in (raw_vue.get("CoverageList") or [])
    }
    info = raw_vue.get("ProductInfo") or {}
    return {
        "offer_id": str(raw_vue.get("OfferId") or ""),
        "firm_name": str(info.get("FirmName") or ""),
        "product_name": str(info.get("ProductName") or ""),
        "net_amount": float(raw_vue.get("NetAmount") or 0.0),
        "recommendation_tag": raw_vue.get("RecommendationTag"),
        "imm": cov_map.get("KSK-IMM", ""),
        "ka": cov_map.get("KSK-KA", ""),
        "service": cov_map.get("KSK-SERVISSECIMI", ""),
        "parts": cov_map.get("KSK-YDK-PRC-UYG") or cov_map.get("KSK-YEDEK-PARCA", ""),
        "glass": cov_map.get("KSK-ORJINAL-CAM") or cov_map.get("KSK-CAM", ""),
        "deductible": cov_map.get("KSK-MUAFIYET", ""),
    }


def _imm_sort_key(text: str) -> float:
    f = fold_tr(text)
    if "sinirsiz" in f or "limitsiz" in f:
        return 1e12
    digits = "".join(ch for ch in f if ch.isdigit())
    return float(digits) if digits else 0.0


def _sort_offer_summaries(offers: list[dict[str, Any]], sort_by: str) -> list[dict[str, Any]]:
    if sort_by == "price_asc":
        return sorted(offers, key=lambda o: o["net_amount"])
    if sort_by == "price_desc":
        return sorted(offers, key=lambda o: -o["net_amount"])
    if sort_by == "imm_desc":
        return sorted(offers, key=lambda o: (-_imm_sort_key(o["imm"]), o["net_amount"]))
    return list(offers)


class SemanticUIEnv:
    """In-process or HTTP Mode A driver conforming to the SemanticState/CustomerAction SDO."""

    def __init__(self, app: FastAPI | None = None, base_url: str | None = None) -> None:
        if base_url:
            self._client: Any = httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)
            self._owns_client = True
        else:
            self._app = app or create_harness_app()
            self._client = TestClient(self._app)
            self._owns_client = False

        self.session_id: str = ""
        self.turn_idx: int = 0
        self.active_route: Literal["/", "/comparison"] = "/"
        self.sort_by: str = "default"
        self.expanded_offer_id: str | None = None
        self.compared_ids: list[str] = []
        self.chat_history: list[dict[str, Any]] = []
        self.pending_proactive_question: str | None = None
        self.pending_scenario_id: str | None = None
        self.pending_options: list[str] = []
        self.terminal: bool = False
        self.outcome: Literal["buy", "abandon", "max_turns"] | None = None
        self.bought_offer_id: str | None = None
        self.last_chat_response: dict[str, Any] | None = None

    def close(self) -> None:
        self._client.close()

    def reset(
        self,
        persona: Persona,
        quotes: list[dict[str, Any]],
        *,
        seed: int = 0,
        session_id: str | None = None,
    ) -> SemanticState:
        self.session_id = session_id or f"{persona.persona_id}-{uuid.uuid4().hex[:8]}"
        self.turn_idx = 0
        self.active_route = "/"
        self.sort_by = "default"
        self.expanded_offer_id = None
        self.compared_ids = []
        self.chat_history = []
        self.pending_proactive_question = None
        self.pending_scenario_id = None
        self.pending_options = []
        self.terminal = False
        self.outcome = None
        self.bought_offer_id = None
        self.last_chat_response = None

        res = self._client.post(
            "/harness/session/seed",
            json={
                "visit_id": self.session_id,
                "persona": persona.as_dict(),
                "quotes": quotes,
                "seed": seed,
            },
        )
        res.raise_for_status()
        self._client.post(
            "/bandit/session",
            json={"session_id": self.session_id, "profile": persona.system_profile},
        ).raise_for_status()
        self._client.post(
            "/ui/directive",
            json={"session_id": self.session_id, "include_question": False},
        ).raise_for_status()
        return self.observe()

    def inspect_backend_state(self) -> dict[str, Any]:
        res = self._client.get(f"/harness/state/{self.session_id}")
        res.raise_for_status()
        return res.json()

    def observe(self) -> SemanticState:
        offers_res = self._client.get(f"/offers/sample?visit_id={self.session_id}")
        offers_res.raise_for_status()
        summaries = [_summarize_vue_offer(o) for o in offers_res.json()]
        ordered = _sort_offer_summaries(summaries, self.sort_by)

        state_json = self.inspect_backend_state()
        return SemanticState(
            session_id=self.session_id,
            turn_idx=self.turn_idx,
            active_route=self.active_route,
            sort_by=self.sort_by,
            expanded_offer_id=self.expanded_offer_id,
            compared_ids=list(self.compared_ids),
            offers=ordered,
            chat_history=list(self.chat_history),
            pending_proactive_question=self.pending_proactive_question,
            pending_scenario_id=self.pending_scenario_id,
            pending_options=list(self.pending_options),
            recommendation_ready=bool(state_json["recommendation_ready"]),
            recommended_offer_id=state_json["recommended_offer_id"],
            top_offer_prob=float(state_json["top_offer_prob"]),
            entropy=float(state_json["entropy"]),
            terminal=self.terminal,
            outcome=self.outcome,
            bought_offer_id=self.bought_offer_id,
        )

    def _dispatch_ui_action(
        self,
        action_name: str,
        *,
        offer_id: str | None = None,
        sort_by: str | None = None,
        extra_events: list[dict[str, Any]] | None = None,
    ) -> None:
        events: list[dict[str, Any]] = list(extra_events or [])
        if action_name == "sort_offers":
            chosen_sort = sort_by or "price_asc"
            self.sort_by = chosen_sort
            events.append(
                {
                    "type": "filter_change",
                    "payload": {"field": "sort", "sort": chosen_sort, "value": chosen_sort},
                }
            )
        elif action_name == "expand_card":
            self.expanded_offer_id = offer_id
            events.append(
                {
                    "type": "coverage_expand",
                    "payload": {"offer_id": offer_id, "seconds": 5.0},
                }
            )
        elif action_name == "toggle_compare":
            if offer_id:
                if offer_id in self.compared_ids:
                    self.compared_ids.remove(offer_id)
                else:
                    self.compared_ids.append(offer_id)
                events.append(
                    {
                        "type": "compare_toggle",
                        "payload": {"offer_id": offer_id},
                    }
                )
        elif action_name == "open_compare":
            self.active_route = "/comparison"
            events.append({"type": "compare_open", "payload": {"stage": "comparing"}})

        if events:
            self._client.post(
                "/bandit/telemetry",
                json={"session_id": self.session_id, "events": events},
            ).raise_for_status()

    def step(self, action: CustomerAction) -> SemanticState:
        if self.terminal:
            return self.observe()

        atype = action.action_type
        self.last_chat_response = None

        if atype in {"sort_offers", "expand_card", "toggle_compare", "open_compare"}:
            self._dispatch_ui_action(
                atype, offer_id=action.offer_id, sort_by=action.sort_by
            )
        elif atype == "ignore_proactive_and_browse":
            follow_up = action.follow_up_ui_action or "sort_offers"
            self._dispatch_ui_action(
                follow_up,
                offer_id=action.offer_id,
                sort_by=action.sort_by,
                extra_events=[{"type": "proactive_ignored", "payload": {}}],
            )
            self.pending_proactive_question = None
            self.pending_scenario_id = None
            self.pending_options = []
        elif atype == "chat_reply":
            msg_text = action.chat_text or action.answer_value or ""
            if msg_text:
                self.chat_history.append({"role": "user", "content": msg_text})
            res = self._client.post(
                "/chat",
                json={
                    "visit_id": self.session_id,
                    "messages": [{"role": "user", "content": msg_text}],
                    "answered_slot": action.answered_slot,
                    "answer_value": action.answer_value,
                    "refused": action.refused,
                    "ignored": False,
                },
            )
            res.raise_for_status()
            data = res.json()
            self.last_chat_response = data
            self.chat_history.append(
                {
                    "role": "assistant",
                    "content": data["message"],
                    "proactive_question": data.get("proactive_question"),
                    "proactive_scenario_id": data.get("proactive_scenario_id"),
                    "proactive_options": data.get("proactive_options") or [],
                }
            )
            self.pending_proactive_question = data.get("proactive_question")
            self.pending_scenario_id = data.get("proactive_scenario_id")
            self.pending_options = list(data.get("proactive_options") or [])
        elif atype == "buy_offer":
            target_id = action.offer_id
            if not target_id:
                st = self.inspect_backend_state()
                target_id = st.get("recommended_offer_id")
            self._client.post(
                "/bandit/telemetry",
                json={
                    "session_id": self.session_id,
                    "events": [
                        {
                            "type": "purchase_click",
                            "payload": {"offer_id": target_id, "stage": "checkout"},
                        }
                    ],
                },
            ).raise_for_status()
            self._client.post(
                "/bandit/session/settle",
                json={
                    "session_id": self.session_id,
                    "conversion": 1.0,
                    "outcome": "buy",
                    "bought_offer_id": target_id,
                },
            ).raise_for_status()
            self.terminal = True
            self.outcome = "buy"
            self.bought_offer_id = target_id
        elif atype == "abandon":
            self._client.post(
                "/bandit/telemetry",
                json={
                    "session_id": self.session_id,
                    "events": [{"type": "session_exit", "payload": {}}],
                },
            ).raise_for_status()
            self._client.post(
                "/bandit/session/settle",
                json={
                    "session_id": self.session_id,
                    "churn": 1.0,
                    "outcome": "abandon",
                },
            ).raise_for_status()
            self.terminal = True
            self.outcome = "abandon"

        self.turn_idx += 1
        return self.observe()
