"""Guardrail-constrained LangChain + Gemini assistant naturalizer."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contextual_bandit_dataset.llm.llm_provider import LLMProvider
from contextual_bandit_dataset.simulation.bandit_core import NULL_ARM_ID

from .bandit_harness import HarnessDecision, resolve_arm
from .belief_state import OfferBeliefState
from .offer_adapter import CanonicalOffer, fold_tr
from .prompts import (
    ASSISTANT_CHAT_PROMPT,
    PRESERVE_TERMS_BY_ARM,
    format_offers_context,
)

_PREMATURE_REC_RE = re.compile(
    r"(oneririm|oneriyorum|tavsiye ed|en iyi teklif|en uygun(?! fiyat)|size en uygun|en dogru secenek|kesinlikle .* (?:teklif|sec))",
    re.IGNORECASE,
)

ASSISTANT_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "assistant_turn",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "message": {"type": "string"},
            },
            "required": ["message"],
            "additionalProperties": False,
        },
    },
}


@dataclass
class AssistantTurnResult:
    reply: str
    proactive_question: str | None
    proactive_scenario_id: str | None
    proactive_options: list[str]
    recommended_offer_id: str | None
    recommendation_ready: bool
    guardrail_triggered: bool
    guardrail_reasons: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def extract_text_content(raw_content: Any) -> str:
    """Normalize str or LangChain Gemini list-of-blocks content into plain text."""
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    return str(raw_content or "").strip()


def _extract_message_text(raw_content: Any) -> str:
    text = extract_text_content(raw_content)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "message" in parsed:
                return str(parsed["message"]).strip()
        except json.JSONDecodeError:
            pass
    match = re.search(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if match:
        return match.group(1).replace('\\"', '"').strip()
    # Handle truncated JSON like '{"message": "Ekranınız...' if max_output_tokens ever hits
    trunc = re.match(r'^\{\s*"message"\s*:\s*"(.*)$', text, flags=re.DOTALL)
    if trunc:
        return trunc.group(1).replace('\\"', '"').strip(' "}').strip()
    if text.startswith("{"):
        stripped = re.sub(r'^\{\s*(?:"message"\s*:?\s*)?"?', "", text).strip(' "}').strip()
        if stripped:
            return stripped
    return text


def _faq_answer(customer_message: str, offers: list[CanonicalOffer]) -> str:
    folded = fold_tr(customer_message)
    if "imm" in folded:
        return (
            "İMM (İhtiyari Mali Mesuliyet), kazada karşı tarafın aracına veya malına verilen "
            "zararın zorunlu trafik sigortası limitini aşan kısmını poliçedeki limite kadar karşılar."
        )
    if "muafiyet" in folded:
        return (
            "Muafiyet, hasar anında sizin ödediğiniz paydır; örneğin %5 muafiyetli pakette "
            "hasarın %5'i sigortalıya aittir, muafiyetsiz pakette kesinti yapılmaz."
        )
    if "ikame" in folded:
        return "İkame araç teminatı, aracınız servisteyken poliçede yazan gün sayısı kadar geçici araç sağlar."
    if "parca" in folded or "cam" in folded:
        return "Orijinal parça ve cam üreticinin kendi parçalarını, eşdeğer/muadil seçenekler ise yan sanayi alternatiflerini ifade eder."
    if "servis" in folded:
        return "Yetkili servis markanın kendi servislerini, anlaşmalı özel servis ise sigorta şirketinin çalıştığı özel servisleri kapsar."
    if any(k in folded for k in ("ucuz", "fiyat", "en dusuk", "kac tl")) and offers:
        cheapest = min(offers, key=lambda o: o.net_amount)
        price = f"{int(round(cheapest.net_amount)):,}".replace(",", ".")
        return (
            f"Listelenen teklifler arasında en düşük primli seçenek {cheapest.firm_name} "
            f"({cheapest.product_name}) olup {price} TL tutarındadır."
        )
    if "merhaba" in folded or "selam" in folded or not folded:
        return "Merhaba, kasko tekliflerini incelerken merak ettiğiniz her noktada yardımcı olabilirim."
    return "Anladım, ekrandaki tekliflerin fiyat ve teminat detaylarını incelemeye devam edebilirsiniz."


def enforce_assistant_guardrails(
    raw_text: str,
    *,
    offers: list[CanonicalOffer],
    decision: HarnessDecision,
    belief: OfferBeliefState,
    target_question: str | None,
    preserve_terms: tuple[str, ...],
) -> tuple[str, bool, list[str]]:
    reasons: list[str] = []
    sentences = _split_sentences(raw_text)
    offer_tokens = {fold_tr(o.offer_id) for o in offers} | {fold_tr(o.firm_name) for o in offers}

    effective_ready = (not decision.recommendation_suppressed) and (
        belief.recommendation_ready or decision.phase == "recommend_offer"
    )
    if not effective_ready:
        filtered: list[str] = []
        for s in sentences:
            sf = fold_tr(s)
            mentions_offer = any(tok and tok in sf for tok in offer_tokens)
            is_rec = bool(_PREMATURE_REC_RE.search(sf))
            if is_rec or (mentions_offer and any(w in sf for w in ("oner", "uygun", "en iyi", "tavsiye", "secin", "alin"))):
                if "stripped_premature_recommendation" not in reasons:
                    reasons.append("stripped_premature_recommendation")
                continue
            filtered.append(s)
        sentences = filtered

    if decision.phase == "ask_or_null" and decision.arm_id != NULL_ARM_ID and target_question:
        q_sentences = [s for s in sentences if "?" in s]
        non_q = [s for s in sentences if "?" not in s]
        if len(q_sentences) > 1:
            reasons.append("stripped_extra_questions")
        elif len(q_sentences) == 0:
            reasons.append("appended_missing_target_question")

        kept_q: str | None = None
        if len(q_sentences) == 1:
            qf = fold_tr(q_sentences[0])
            if not preserve_terms or any(fold_tr(term) in qf for term in preserve_terms):
                kept_q = q_sentences[0]
            else:
                reasons.append("replaced_off_topic_question")
        elif len(q_sentences) > 1:
            for cand in q_sentences:
                cf = fold_tr(cand)
                if preserve_terms and any(fold_tr(term) in cf for term in preserve_terms):
                    kept_q = cand
                    break

        final_q = kept_q or target_question
        if final_q.count("?") > 1:
            first_q = final_q.split("?", 1)[0].strip() + "?"
            final_q = first_q
        sentences = [*non_q[:1], final_q]
    else:
        non_q = [s for s in sentences if "?" not in s]
        if len(non_q) < len(sentences):
            reasons.append("stripped_unauthorized_question")
        sentences = non_q

    reply = " ".join(sentences).strip()
    if decision.phase == "recommend_offer":
        rec_id = decision.recommended_offer_id
        rec_offer = next((o for o in offers if o.offer_id == rec_id), None)
        if rec_offer is None and offers:
            rec_offer, _ = belief.top_offer()
        if rec_offer is not None:
            rf = fold_tr(reply)
            if fold_tr(rec_offer.offer_id) not in rf and fold_tr(rec_offer.firm_name) not in rf:
                price = f"{int(round(rec_offer.net_amount)):,}".replace(",", ".")
                imm = "Sınırsız" if rec_offer.imm_unlimited else f"{int(rec_offer.imm_limit_tl):,}".replace(",", ".") + " TL"
                parts = "Orijinal parça" if rec_offer.original_parts else "Eşdeğer parça"
                rec_sentence = (
                    f"Belirttiğiniz tercihlere göre sizin için öne çıkan teklif {rec_offer.firm_name} "
                    f"({rec_offer.product_name}, {rec_offer.offer_id}) — {price} TL, İMM: {imm}, "
                    f"İkame: {rec_offer.ka_days} gün, {parts}."
                )
                reply = f"{reply} {rec_sentence}".strip() if reply else rec_sentence
    elif not reply:
        reply = (
            target_question
            if (decision.phase == "ask_or_null" and decision.arm_id != NULL_ARM_ID and target_question)
            else "Teklifleri incelemeye devam edebilirsiniz; sorunuz olursa buradayım."
        )

    return reply, bool(reasons), reasons


class HarnessAssistantService:
    """Constraint-enforced conversational layer over HarnessBanditEngine + OfferBeliefState."""

    def __init__(
        self,
        *,
        model_name: str,
        fake_mode: bool = True,
        base_url: str | None = None,
        api_key: str | None = None,
        seed: int | None = None,
        temperature: float = 0.35,
        max_output_tokens: int = 240,
        llm_client: object | None = None,
    ) -> None:
        self.fake_mode = bool(fake_mode)
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        self.seed = seed
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self._llm = llm_client

    def _ensure_llm(self) -> Any:
        if self._llm is None:
            self._llm = LLMProvider(
                model_name=self.model_name,
                base_url=self.base_url,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=self.max_output_tokens,
                seed=self.seed,
                response_format=ASSISTANT_JSON_SCHEMA if self.base_url else None,
                disable_thinking="qwen3" in self.model_name.lower(),
            ).get_llm()
        return self._llm

    def generate_turn(
        self,
        *,
        customer_message: str,
        chat_history: list[dict[str, Any]],
        offers: list[CanonicalOffer],
        decision: HarnessDecision,
        belief: OfferBeliefState,
        customer_name: str = "Müşteri",
    ) -> AssistantTurnResult:
        t0 = time.perf_counter()
        resolved_arm = resolve_arm(decision.arm_id)
        is_ask = decision.phase == "ask_or_null" and decision.arm_id != NULL_ARM_ID
        target_question = (
            decision.question
            or (resolved_arm.question if resolved_arm and not resolved_arm.is_null else None)
        ) if is_ask else None
        target_options = (
            list(decision.options)
            if decision.options
            else (list(resolved_arm.options) if resolved_arm and not resolved_arm.is_null else [])
        ) if is_ask else []
        preserve_terms = PRESERVE_TERMS_BY_ARM.get(
            resolved_arm.arm_id if resolved_arm else decision.arm_id,
            (),
        )

        # Zero-cost short-circuit when q_null is chosen (or rec suppressed) and the customer has no chat message
        if (
            not is_ask
            and decision.phase in {"ask_or_null", "recommend_suppressed"}
            and not (customer_message or "").strip()
        ):
            return AssistantTurnResult(
                reply="Teklifleri dilediğiniz gibi inceleyebilirsiniz; sorunuz olursa buradayım.",
                proactive_question=None,
                proactive_scenario_id=None,
                proactive_options=[],
                recommended_offer_id=None,
                recommendation_ready=False,
                guardrail_triggered=False,
                guardrail_reasons=[],
                usage={
                    "model": "skipped_q_null",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        input_tokens = 0
        output_tokens = 0
        raw_reply = ""

        if self.fake_mode and self._llm is None:
            if decision.phase == "recommend_offer":
                rec_id = decision.recommended_offer_id
                rec_offer = next((o for o in offers if o.offer_id == rec_id), None)
                if rec_offer is None and offers:
                    rec_offer, _ = belief.top_offer()
                if rec_offer is not None:
                    price = f"{int(round(rec_offer.net_amount)):,}".replace(",", ".")
                    imm = (
                        "Sınırsız"
                        if rec_offer.imm_unlimited
                        else f"{int(rec_offer.imm_limit_tl):,}".replace(",", ".") + " TL"
                    )
                    svc = "Yetkili servis" if rec_offer.authorized_service else "Anlaşmalı özel servis"
                    parts = "Orijinal parça" if rec_offer.original_parts else "Eşdeğer parça"
                    raw_reply = (
                        f"Paylaştığınız bilgilere göre size en uygun teklif {rec_offer.firm_name} "
                        f"({rec_offer.product_name}, {rec_offer.offer_id}): {price} TL, "
                        f"İMM {imm}, ikame araç {rec_offer.ka_days} gün, {svc}, {parts}."
                    )
                else:
                    raw_reply = "Tercihlerinize en uygun teklifi ekranda işaretledim."
            else:
                base_answer = _faq_answer(customer_message, offers)
                raw_reply = f"{base_answer} {target_question}".strip() if target_question else base_answer
        else:
            llm = self._ensure_llm()
            history_lines = [
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in chat_history[-6:]
            ]
            effective_ready = (not decision.recommendation_suppressed) and (
                belief.recommendation_ready or decision.phase == "recommend_offer"
            )
            messages = ASSISTANT_CHAT_PROMPT.format_messages(
                customer_name=customer_name,
                offers_context=format_offers_context(offers),
                history_text="\n".join(history_lines) or "(yok)",
                customer_message=customer_message or "(kullanıcı sayfada geziniyor)",
                recommendation_ready=str(bool(effective_ready)),
                recommended_offer_id=decision.recommended_offer_id or "None",
                target_question=target_question or "None",
                preserve_terms=", ".join(preserve_terms) or "None",
            )
            ai_msg = llm.invoke(messages)
            raw_reply = _extract_message_text(getattr(ai_msg, "content", ai_msg))
            meta = getattr(ai_msg, "usage_metadata", None) or {}
            input_tokens = int(meta.get("input_tokens", 0) or 0)
            output_tokens = int(meta.get("output_tokens", 0) or 0)

        reply, guardrail_triggered, guardrail_reasons = enforce_assistant_guardrails(
            raw_reply,
            offers=offers,
            decision=decision,
            belief=belief,
            target_question=target_question,
            preserve_terms=preserve_terms,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        is_ready = bool(
            (not decision.recommendation_suppressed)
            and (belief.recommendation_ready or decision.phase == "recommend_offer")
        )

        return AssistantTurnResult(
            reply=reply,
            proactive_question=target_question if is_ask else None,
            proactive_scenario_id=decision.arm_id if is_ask else None,
            proactive_options=target_options if is_ask else [],
            recommended_offer_id=decision.recommended_offer_id if is_ready else None,
            recommendation_ready=is_ready,
            guardrail_triggered=guardrail_triggered,
            guardrail_reasons=guardrail_reasons,
            usage={
                "model": "fake" if (self.fake_mode and self._llm is None) else self.model_name,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
            },
        )
