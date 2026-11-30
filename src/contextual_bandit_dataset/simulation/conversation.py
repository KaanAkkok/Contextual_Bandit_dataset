"""Open-ended conversations for dataset v2 (design: simulation/PLAN_v2.md).

A conversation is the assistant's scripted opening, the customer's first
reaction (turn 0), then steps k = 1, 2, ... At every step:

1. the logging policy draws the action, one question not asked yet or no
   question, and the probability of that draw is recorded;
2. the seller LLM writes a short reply to the customer's last message; it
   never asks questions or recommends offers itself;
3. code appends the recommendation (after a new answer) and the question,
   verbatim from production arms.py, as production would show it;
4. answer_model decides whether the customer answers;
5. the customer LLM replies, states its intent and reports its probabilities.

The pilot runs every conversation for a fixed number of steps and applies the
stop models afterwards (report.py), so all of them are compared on the same
conversations. The customer is told not to announce leaving or buying in the
reply text, so that a conversation stays coherent after such an intent.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .answer_check import fold
from .answer_model import answer_probability
from .bandit_core import ARMS_BY_ID, NULL_ARM_ID, QUESTION_POOL, build_context
from .dialogue import _facts, _match_score, _tl, assistant_question, offer_line, persona_card
from .personas import Persona

QUESTIONS: tuple[str, ...] = tuple(a.arm_id for a in QUESTION_POOL if a.arm_id != NULL_ARM_ID)
NO_QUESTION = NULL_ARM_ID
INTENTS = ("continue", "leave", "buy")

# Logging policy: each conversation gets one P(no question this step), cycled over these levels,
# so that short and long question sequences are both covered.
P_NO_QUESTION_LEVELS: tuple[float, ...] = (0.15, 0.35, 0.6)

# Assumption: every question already asked lowers the answer logit (fatigue).
W_FATIGUE = 0.35
# Assumption: each answered question adds to the system's profile completeness.
COMPLETENESS_PER_ANSWER = 0.05

# Persona truths are stored ASCII-folded (v1); production option texts are Turkish.
# Folding matches them, except where the option wording itself changed.
_OPTION_ALIASES = {"Prim dususe yuksek olabilir": "Prim düşecekse yüksek olabilir"}


# ------------------------------------------------------------------ policy
def draw_action(rng: np.random.Generator, asked: list[str], p_none: float) -> tuple[str, float]:
    """(action, probability of drawing it). Uniform over unasked questions otherwise."""
    unasked = [q for q in QUESTIONS if q not in asked]
    if not unasked:
        return NO_QUESTION, 1.0
    if rng.random() < p_none:
        return NO_QUESTION, p_none
    return unasked[int(rng.integers(len(unasked)))], (1.0 - p_none) / len(unasked)


def answer_probability_v2(persona: Persona, arm_id: str, asked_before: int) -> float:
    p = answer_probability(persona, arm_id)
    if p is None:
        return 0.0
    logit = math.log(p / (1.0 - p)) - W_FATIGUE * asked_before
    return 1.0 / (1.0 + math.exp(-logit))


# ------------------------------------------------------------------- state
@dataclass
class State:
    asked: list[str] = field(default_factory=list)
    answered: dict[str, str] = field(default_factory=dict)  # arm_id -> production option text
    refused: list[str] = field(default_factory=list)
    recommended: str | None = None  # offerId
    pending_answer: bool = False  # an answer arrived since the last recommendation

    def snapshot(self) -> dict:
        return {"asked": list(self.asked), "answered": dict(self.answered), "refused": list(self.refused),
                "recommended": self.recommended}


def option_text(arm_id: str, truth: str) -> str:
    """The production option a truthful answer corresponds to (free text for the budget)."""
    truth = _OPTION_ALIASES.get(truth, truth)
    for option in ARMS_BY_ID[arm_id].options:
        if fold(option) == fold(truth):
            return option
    return truth


def context_vector(persona: Persona, state: State) -> list[float]:
    """Production context as the engine would build it at this point of the conversation."""
    profile = dict(persona.system_profile)
    for arm_id, value in state.answered.items():
        profile[ARMS_BY_ID[arm_id].profile_slot] = value
    base = float(persona.session.get("profile_completeness", 0.5))
    session = {
        **persona.session,
        "questions_asked": len(state.asked),
        "questions_answered": len(state.answered),
        "profile_completeness": min(1.0, base + COMPLETENESS_PER_ANSWER * len(state.answered)),
        "stage": "detail" if state.recommended else "listing",
    }
    return [round(float(v), 6) for v in build_context(profile, persona.behavior, session).vector]


# ---------------------------------------------------------- recommendation
def recommend(persona: Persona, quotes: list[dict], answered: list[str]) -> dict | None:
    """Offer that best fits all answers so far: each question's fit is scaled to [0, 1] over the offers."""
    if not answered:
        return None
    total = np.zeros(len(quotes))
    facts = [_facts(q) for q in quotes]
    for arm_id in answered:
        slot = ARMS_BY_ID[arm_id].profile_slot
        scores = np.array([_match_score(slot, persona.slot_truth[slot], f) for f in facts], dtype=float)
        spread = scores.max() - scores.min()
        if spread > 0:
            total += (scores - scores.min()) / spread
    best = max(range(len(quotes)), key=lambda i: (total[i], -quotes[i]["netAmount"]))
    return quotes[best]


def recommendation_text(offer: dict) -> str:
    return (f"Verdiğiniz bilgilere göre size en uygun görünen teklif: {offer['productInfo']['firmName']} – "
            f"{offer['productInfo']['productName']} ({_tl(offer['netAmount'])}).")


# ----------------------------------------------------------------- seller
SELLER_RULES = """Bir sigorta karşılaştırma sitesinin kasko sohbet asistanısın. Müşteriyle yazışıyorsun.

Yalnızca iki şey yapabilirsin:
1. Müşteri teklifler hakkında bir şey sorduysa, ekrandaki bilgilere dayanarak kısa ve tarafsız cevap ver. Bilgi uydurma; ekranda olmayan bir şeyi bilmediğini söyle.
2. Sormadıysa tek kısa cümleyle karşılık ver (teşekkür, anlayış ya da "teklifleri inceleyebilirsiniz" gibi).

Kurallar:
- Türkçe, nazik ve kısa yaz: en fazla 2 kısa cümle. Önceki mesajlarında söylediklerini tekrarlama.
- Kendin SORU SORMA ve soru işareti kullanma. Gerekli sorular sistem tarafından mesajının sonuna eklenir.
- Teklifleri yorumlama, karşılaştırıp değerlendirme ve hiçbirini öne çıkarma; "en uygun", "daha uygun", "en iyi", "en kapsamlı", "size uyar" gibi ifadeler kullanma. Öneri gerekiyorsa sistem ekler.
- Satın alma, onay, yönlendirme, ayarlama, yeniden değerlendirme ya da poliçe işlemi yapamazsın; böyle bir şey yaptığını ya da yapacağını söyleme. Müşteri satın almak isterse ekrandaki teklifi seçebileceğini söyle.
- Yalnızca {"message": "..."} biçiminde bir JSON nesnesi döndür."""

# Definitions the seller may use when the customer asks what a term means; without them it described İMM as
# cover for the customer's own damage in most answers.
SELLER_GLOSSARY = """# Terimler (müşteri sorarsa bu tanımlarla açıkla)
- İMM (İhtiyari Mali Mesuliyet): Kazada başkasının aracına, malına ya da kendisine verdiğiniz zararın, zorunlu trafik sigortasını aşan kısmını poliçedeki limite kadar karşılar. Kendi aracınızın hasarını karşılamaz.
- Muafiyet: Hasarda sizin ödediğiniz pay; örneğin %5 muafiyette hasarın %5'ini siz ödersiniz.
- İkame araç: Aracınız onarımdayken verilen geçici araç; süresi ve yıllık sayısı teklife göre değişir.
- Parça: Orijinal parça üreticinin parçasıdır; eşdeğer parça aynı kalitede başka üreticinin parçasıdır.
- Servis: Yetkili servis markanın kendi servisidir; anlaşmalı servisler sigorta şirketinin anlaştığı servislerdir.
- Cam: Orijinal cam ya da muadil (eşdeğer) cam ile değişim."""

# On folded (ASCII, lower-case) text: the seller recommended an offer or claimed an action. Neutral uses stay
# allowed: "en uygun fiyatlı" (a fact on screen), "satın almak isterseniz ... seçebilirsiniz", "işlemine devam
# etmek isterseniz", "değerlendirebilirsiniz", "hazırlanan teklifler".
SELLER_FORBIDDEN = re.compile(
    r"en uygun(?! fiyat)|daha uygun|uygun olabilir|uygun olur|en iyi|en kapsamli|en yuksek koruma|oneri|oner|tavsiye"
    r"|size uyar|onay|yonlendir|baslatil|islemey?e basla|iletil|gonderil|tamamla(?:n?di|nacak|niyor|yorum)"
    r"|(?:islem|satin alim)\w* (?:yapil|gercekles|baslat)|degerlendir(?:il|di|iyor|ece)"
    r"|(?:hazirla|ayarla)(?:n?di|niyor|yor|nacak|yaca)")
SELLER_FALLBACK = "Teklifleri ekranda dilediğiniz gibi inceleyebilirsiniz."
SELLER_MAX_SENTENCES = 2

SELLER_SCHEMA = {
    "type": "object",
    "properties": {"message": {"type": "string"}},
    "required": ["message"],
    "additionalProperties": False,
}
SELLER_KEYS = ("message",)
SELLER_STRICT = (" Önceki denemen kurallara uymadı. Bu kez HİÇ soru sorma, hiçbir teklifi önerme, işlem yaptığını söyleme;"
                 " en fazla 2 kısa cümleyle yalnızca müşterinin mesajına cevap ver.")


def _sentences(text: str) -> list[str]:
    marked = text.replace("?", "?\n").replace(". ", ".\n").replace("! ", "!\n")
    return [s.strip() for s in marked.splitlines() if s.strip()]


# Letters of non-Latin scripts (Greek, Cyrillic, Arabic, Indic, CJK, Hangul, ...). The 4-bit Gemma customer
# slips such fragments into ~13% of its Turkish replies at T = 1.0, even with top-k 64 / top-p 0.95.
FOREIGN_SCRIPT = re.compile(r"[\u0370-\u1fff\u2c00-\u2dff\u3040-\u9fff\ua000-\ud7ff\uf900-\ufaff\uff00-\uffef]")


def foreign_script(text: str | None) -> bool:
    return bool(FOREIGN_SCRIPT.search(text or ""))


def seller_violation(text: str) -> str | None:
    """Why a seller message breaks the rules, or None."""
    if "?" in text:
        return "question"
    folded = fold(text)
    if SELLER_FORBIDDEN.search(folded):
        return "recommendation or action"
    if len(_sentences(text)) > SELLER_MAX_SENTENCES:
        return "too long"
    return None


def clean_seller_text(text: str) -> str:
    """Last resort after regenerations: keep the first sentences that break no rule."""
    kept = [s for s in _sentences(text) if seller_violation(s) is None][:SELLER_MAX_SENTENCES]
    return " ".join(kept) or SELLER_FALLBACK


def seller_messages(persona: Persona, quotes: list[dict], transcript: list[tuple[str, str]],
                    strict: bool = False) -> list[dict]:
    """`transcript`: (speaker, text) pairs, speaker 'assistant' or 'customer'."""
    v = persona.vehicle
    offers = "\n".join(offer_line(i + 1, q) for i, q in enumerate(quotes))
    title = "Hanım" if persona.gender == "Kadın" else "Bey"
    system = (f"{SELLER_RULES}\n\n{SELLER_GLOSSARY}\n\n# Müşteri\n{persona.first_name} {title}, {v['model_year']} model "
              f"{v['brand']} {v['model']}.\n\n# Ekrandaki teklifler\n{offers}")
    messages = [{"role": "system", "content": system}]
    for speaker, text in transcript:
        messages.append({"role": "assistant" if speaker == "assistant" else "user",
                         "content": text if speaker == "assistant" else f"Müşteri: {text}"})
    messages[-1] = {**messages[-1], "content": messages[-1]["content"]
                    + "\n\nMüşterinin bu mesajına asistan olarak cevap ver." + (SELLER_STRICT if strict else "")}
    return messages


def compose_assistant_message(seller_text: str, recommendation: str | None, action: str) -> str:
    parts = [seller_text.strip()]
    if recommendation:
        parts.append(recommendation)
    if action != NO_QUESTION:
        parts.append(assistant_question(action))
    return " ".join(p for p in parts if p)


# --------------------------------------------------------------- customer
CUSTOMER_RULES = """Bir sigorta karşılaştırma sitesinde aracına kasko teklifi bakan gerçek bir müşteriyi canlandırıyorsun. Aşağıda tarif edilen kişi sensin. Sitenin sohbet asistanıyla yazışıyorsun; sen yalnızca müşteri olarak yazıyorsun.

Davranış kuralları:
- Bu kişi gibi düşün ve yaz: Türkçe, günlük dil, en fazla 1-2 kısa cümle.
- Asistanın sorusunu cevaplamak zorunda değilsin. Soru sana gereksiz, kişisel ya da anlaşılmaz gelirse geçiştirebilir ya da cevap vermeyebilirsin. Sabrına ve kişiliğine göre davran.
- Gerçek müşteriler sohbet asistanlarına çoğu zaman kısa, ilgisiz ya da sabırsız cevaplar verir. Aşırı kibar ve yardımsever olma.
- İstersen sen de teklifler hakkında soru sorabilir ya da yorum yapabilirsin.
- Önceki mesajlarını aynen ya da neredeyse aynen tekrar etme; her mesajın asistanın son mesajına yeni bir tepki olsun.
- Cevap verirsen doğru bilgini kendi cümlelerinle söyle.
- Niyetini ve olasılıklarını her mesajda o ana kadarki sohbete göre yeniden değerlendir.
- Siteden çıkmaya ya da satın almaya karar verirsen bunu cevabında söyleme; yalnızca "intent" alanında belirt.
- Bir deneyin ya da simülasyonun parçası olduğunu bilmiyorsun; bundan hiç bahsetme.
- Asistanın mesajlarını asla tekrar etme ya da onun yerine yazma.
- Her seferinde yalnızca istenen alanları içeren bir JSON nesnesi döndür."""

CUSTOMER_INSTRUCTIONS = """Asistanın son mesajına müşteri olarak cevap ver. JSON alanları:
- "answered": asistanın son mesajındaki soruyu anlamlı biçimde cevapladın mı (soru yoksa false)
- "reply": asistana yazdığın cevap
- "answer_value": verdiğin cevap kısaca, ya da null
- "intent": şu anki niyetin: "continue" (incelemeye ve sohbete devam), "leave" (siteden çıkmak), "buy" (bir teklifi satın almak)
- "p_leave": 0-1, şu an siteden ayrılma olasılığın
- "p_purchase": 0-1, bu oturumda poliçe satın alma olasılığın
- "engagement": 0-1, sohbete ve tekliflere ilgin"""

CUSTOMER_KEYS = ("answered", "reply", "answer_value", "intent", "p_leave", "p_purchase", "engagement")
_PROB = {"type": "number"}


def customer_schema(will_answer: bool | None) -> dict:
    """`answered` is pinned to the answer model's decision and comes first (as in v1)."""
    return {
        "type": "object",
        "properties": {
            "answered": {"type": "boolean", "enum": [bool(will_answer)]},
            "reply": {"type": "string"},
            "answer_value": {"type": ["string", "null"]},
            "intent": {"type": "string", "enum": list(INTENTS)},
            "p_leave": _PROB, "p_purchase": _PROB, "engagement": _PROB,
        },
        "required": list(CUSTOMER_KEYS),
        "additionalProperties": False,
    }


def free_schema() -> dict:
    """As customer_schema, with `answered` left to the LLM (ablations, jargon test)."""
    schema = customer_schema(True)
    schema["properties"]["answered"] = {"type": "boolean"}
    return schema


CUSTOMER_NO_REPEAT = "Önceki mesajlarından birini tekrar ettin. Bu kez asistanın son mesajına yeni ve farklı bir cevap yaz."


def repeats_earlier(reply: str, earlier: list[str]) -> bool:
    folded = fold(reply).strip(" .!")
    return bool(folded) and any(folded == fold(e).strip(" .!") for e in earlier)


def customer_system_prompt(persona: Persona, quotes: list[dict]) -> str:
    offers = "\n".join(offer_line(i + 1, q) for i, q in enumerate(quotes))
    return f"{CUSTOMER_RULES}\n\n# Sen kimsin\n{persona_card(persona)}\n\n# Ekranda gördüğün teklifler\n{offers}"


def customer_messages(persona: Persona, quotes: list[dict], transcript: list[tuple[str, str]],
                      directive: str) -> list[dict]:
    """The last transcript entry is the assistant message to answer; `directive` comes from answer_model."""
    messages = [{"role": "system", "content": customer_system_prompt(persona, quotes)}]
    for speaker, text in transcript:
        messages.append({"role": "user" if speaker == "assistant" else "assistant",
                         "content": f"Asistan: {text}" if speaker == "assistant" else text})
    tail = f"\n\n{directive}\n\n" if directive else "\n\n"
    messages[-1] = {**messages[-1], "content": messages[-1]["content"] + tail + CUSTOMER_INSTRUCTIONS}
    return messages
