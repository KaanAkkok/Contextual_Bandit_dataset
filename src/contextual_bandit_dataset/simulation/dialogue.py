"""Scripted assistant turns and the simulated-customer prompt.

For each persona the conversation is identical up to the decision point:
the assistant lists the offers. It then branches into one version per bandit
arm (ask q1 ... q9, or ask nothing for q_null). After the customer replies,
the assistant follows up: if the question was answered, it recommends the
offer that best matches the answer. That is the mechanism through which a
well-chosen question can raise the chance of a purchase.

Whether the customer answers is decided by answer_model.py, not the LLM; the
turn-1 prompt tells the LLM which way to play it. Two LLM calls per branch:
the customer first replies to the question; the
follow-up is then chosen in code from that reply and sent as a real chat turn.
(A single call that asked the model to react to both possible follow-ups made
it echo the assistant's text.) Prompts are ordered so that everything shared
by a persona's branches (rules, persona card, offers, assistant opening) comes
first, which servers with prefix caching compute only once.
"""

from __future__ import annotations

import re

from .bandit_core import NULL_ARM_ID, QUESTION_POOL
from .personas import Persona
from .quote_generator import key_coverages

# Merged per-branch record produced from the two turns
OUTPUT_KEYS = (
    "reply_1", "answered", "answer_value", "reply_2",
    "leaves_session", "p_answer", "p_leave", "p_purchase", "engagement",
)
TURN1_KEYS = ("reply", "answered", "answer_value", "leaves_session", "p_leave", "p_purchase", "engagement")
TURN2_KEYS = ("reply", "leaves_session", "p_leave", "p_purchase", "engagement")

NULL_ARM_MESSAGE = (
    "Teklifleri dilediğiniz gibi inceleyebilirsiniz; aklınıza takılan bir şey olursa buradayım."
)
NOT_ANSWERED_FOLLOWUP = (
    "Anladım, sorun değil. Dilerseniz teklifleri karşılaştırmanıza yardımcı olabilirim."
)


def _tl(amount: float) -> str:
    return f"{amount:,.0f} TL".replace(",", ".")


# ---------------------------------------------------------------- offer facts
def _ka_days(value: str) -> int:
    match = re.search(r"(\d+)\s*gün", value)
    return int(match.group(1)) if match else 0


def _imm_level(value: str) -> float:
    if "Sınırsız" in value:
        return 1e9
    digits = re.sub(r"[^\d]", "", value)
    return float(digits) if digits else 0.0


def _deductible_pct(value: str) -> int:
    match = re.search(r"%(\d+)", value)
    return int(match.group(1)) if match else 0


def _facts(quote: dict) -> dict:
    cov = key_coverages(quote)
    return {
        "ka_days": _ka_days(cov.get("KSK-KA", "")),
        "imm": _imm_level(cov.get("KSK-IMM", "")),
        "original_parts": "Orijinal" in cov.get("KSK-YDK-PRC-UYG", ""),
        "deductible": _deductible_pct(cov.get("KSK-MUAFIYET", "")),
        "authorized_service": "Yetkili" in cov.get("KSK-SERVISSECIMI", ""),
        "price": quote["netAmount"],
    }


def _budget_tl(truth: str) -> float | None:
    digits = re.sub(r"[^\d]", "", truth)
    return float(digits) if digits else None


def _match_score(slot: str, truth: str, facts: dict) -> float:
    """How well an offer fits the customer's (truthful) answer to one question.

    Zero means the answer carries no information for ranking; the assistant then
    falls back to the cheapest offer. `damage_history` is deliberately always
    zero: it affects the premium, not which offer fits.
    """
    if slot == "usage_profile":
        return float(facts["ka_days"] > 0) if truth == "Uzun yol" else 0.0
    if slot == "has_second_car":
        has_ka = float(facts["ka_days"] > 0)
        return -has_ka if truth.startswith("Evet") else has_ka
    if slot == "original_parts_importance":
        return float(facts["original_parts"]) if truth == "Cok onemli" else 0.0
    if slot == "needs_replacement_car":
        if truth == "Evet, sart":
            return facts["ka_days"]
        if truth == "Birkac gun yeterli":
            return min(facts["ka_days"], 7)
        return -facts["ka_days"]
    if slot == "deductible_tolerance":
        if truth == "Dusuk olsun":
            return -facts["deductible"]
        if truth == "Orta":
            return -float(facts["deductible"] > 2)
        return 0.0
    if slot == "service_preference":
        return float(facts["authorized_service"]) if truth == "Yetkili servis" else 0.0
    if slot == "budget_ceiling":
        budget = _budget_tl(truth)
        if budget is None:
            return facts["imm"] / 1e9 + facts["ka_days"] / 15 + facts["original_parts"]
        return 1.0 if facts["price"] <= budget else -1.0
    if slot == "imm_preference":
        return facts["imm"] if truth == "Evet, en yuksek" else 0.0
    return 0.0


def recommend_offer(persona: Persona, quotes: list[dict], arm_id: str) -> dict | None:
    """Offer the assistant recommends after a truthful answer to `arm_id`."""
    if arm_id == NULL_ARM_ID:
        return None
    arm = next(a for a in QUESTION_POOL if a.arm_id == arm_id)
    truth = persona.slot_truth[arm.profile_slot]
    return max(quotes, key=lambda q: (_match_score(arm.profile_slot, truth, _facts(q)), -q["netAmount"]))


# ------------------------------------------------------------ assistant turns
def offer_line(rank: int, quote: dict) -> str:
    cov = key_coverages(quote)
    return (
        f"{rank}) {quote['productInfo']['firmName']} – {quote['productInfo']['productName']}: "
        f"{_tl(quote['netAmount'])} | İMM: {cov['KSK-IMM']} | İkame araç: {cov['KSK-KA']} | "
        f"Servis: {cov['KSK-SERVISSECIMI']} | Parça: {cov['KSK-YDK-PRC-UYG']} | "
        f"Muafiyet: {cov['KSK-MUAFIYET']} | Cam: {cov['KSK-ORJINAL-CAM']}"
    )


def assistant_opening(persona: Persona, quotes: list[dict]) -> str:
    cheapest = quotes[0]
    richest = max(quotes, key=lambda q: (_facts(q)["imm"], _facts(q)["ka_days"], q["netAmount"]))
    return (
        f"Merhaba {persona.first_name} {'Hanım' if persona.gender == 'Kadın' else 'Bey'}, "
        f"{persona.vehicle['brand']} {persona.vehicle['model']} "
        f"aracınız için {len(quotes)} kasko teklifi listeledim. En uygun fiyatlı teklif "
        f"{cheapest['productInfo']['firmName']} – {cheapest['productInfo']['productName']} "
        f"({_tl(cheapest['netAmount'])}). En kapsamlı teklif {richest['productInfo']['firmName']} – "
        f"{richest['productInfo']['productName']} ({_tl(richest['netAmount'])})."
    )


def assistant_question(arm_id: str) -> str:
    if arm_id == NULL_ARM_ID:
        return NULL_ARM_MESSAGE
    arm = next(a for a in QUESTION_POOL if a.arm_id == arm_id)
    options = " / ".join(arm.options)
    return f"Size en uygun teklifi bulabilmem için sorabilir miyim: {arm.question} ({options})"


def assistant_followup(persona: Persona, quotes: list[dict], arm_id: str) -> str | None:
    offer = recommend_offer(persona, quotes, arm_id)
    if offer is None:
        return None
    return (
        "Teşekkürler! Bu bilgiye göre teklifleri yeniden sıraladım. Size en uygun görünen: "
        f"{offer['productInfo']['firmName']} – {offer['productInfo']['productName']} "
        f"({_tl(offer['netAmount'])})."
    )


# ------------------------------------------------------------ customer prompt
def _level(value: float, low: str, mid: str, high: str) -> str:
    return high if value >= 0.65 else low if value < 0.35 else mid


TRUTH_PHRASES = {
    "Sehir ici": "çoğunlukla şehir içinde", "Uzun yol": "çoğunlukla uzun yolda", "Ikisi de": "hem şehir içi hem uzun yol",
    "Evet, var": "evde bir araç daha var", "Hayir, tek aracim": "evde başka araç yok",
    "Cok onemli": "senin için çok önemli", "Fiyata gore degisir": "fiyatına göre değişir", "Onemli degil": "pek önemli değil",
    "Evet": "daha önce hasar kaydın oldu", "Hayir": "hiç hasar kaydın olmadı", "Emin degilim": "olup olmadığını tam hatırlamıyorsun",
    "Evet, sart": "araç serviste kalırsa ikame araç şart", "Birkac gun yeterli": "birkaç günlük ikame araç yeter",
    "Gerek yok": "ikame araca ihtiyacın yok",
    "Dusuk olsun": "muafiyetin düşük olmasını istersin", "Orta": "orta düzey bir muafiyet olabilir",
    "Prim dususe yuksek olabilir": "prim düşecekse yüksek muafiyete razısın",
    "Yetkili servis": "yetkili servisi tercih edersin", "Serbest servis": "serbest/özel servis de olur",
    "Fark etmez": "servis fark etmez", "Butce onemli degil": "belirli bir bütçe sınırın yok",
    "Evet, en yuksek": "İMM limitinin en yüksek olmasını istersin", "Orta seviye yeterli": "orta seviye İMM yeter",
    "IMM nedir?": "İMM'nin ne olduğunu bilmiyorsun",
}
PERSONAL_TOPICS = "hasar geçmişi, bütçe, ikinci araç gibi kişisel konular"


def chatbot_attitude(persona: Persona) -> str:
    """How willing this person is to answer a website chatbot's questions."""
    t = persona.traits
    willingness = 0.45 * t["patience"] + 0.30 * t["chattiness"] + 0.25 * (1 - t["privacy_concern"])
    if willingness < 0.40:
        text = ("Sitelerdeki sohbet botlarının sorularını çoğu zaman cevapsız bırakır, 'gerek yok' deyip geçer "
                "ya da kendi bildiğini yaparsın.")
    elif willingness < 0.60:
        text = ("Sohbet botlarının sorularına bazen cevap verir, bazen geçiştirirsin; ancak sorunun sana gerçekten "
                "faydası olacağına inanırsan cevaplarsın.")
    else:
        text = "Mantıklı gelen sorulara genelde cevap verirsin."
    if t["privacy_concern"] >= 0.5:
        text += f" {PERSONAL_TOPICS.capitalize()} yabancı bir siteyle paylaşmak istemezsin."
    return text


def persona_card(persona: Persona) -> str:
    t = persona.traits
    v = persona.vehicle
    traits = [
        _level(t["price_focus"], "Fiyat ikinci planda; iyi korunmak senin için daha önemli.",
               "Fiyat önemli ama teminatlara da bakıyorsun.",
               "Fiyat senin için en belirleyici kriter; makul en ucuz teklifi istiyorsun."),
        _level(t["coverage_focus"], "Teminat ayrıntılarıyla pek ilgilenmiyorsun.",
               "Temel teminatların yeterli olmasını istiyorsun.",
               "Geniş teminat ve iyi servis senin için çok önemli."),
        _level(t["risk_aversion"], "Risk almaktan çekinmezsin.", "Riske karşı dengeli bir tutumun var.",
               "Riskten kaçınırsın; başına bir şey gelirse cebinden para çıkmasını istemezsin."),
        _level(t["insurance_literacy"], "Sigorta terimlerini (İMM, muafiyet, ikame araç) pek bilmiyorsun.",
               "Sigorta terimlerini kabaca biliyorsun.", "Sigorta konusunda bilgilisin."),
        _level(t["patience"], "Sabırsızsın; gereksiz sorulardan ve uzayan sohbetlerden hoşlanmazsın, kolayca siteden çıkarsın.",
               "Orta düzeyde sabırlısın.", "Sabırlısın; sorulara vakit ayırırsın."),
        _level(t["privacy_concern"], "Bilgi paylaşmakta rahatsın.", "Bazı kişisel bilgileri paylaşmakta tereddüt edersin.",
               "Kişisel bilgi paylaşmaktan çekinirsin."),
        _level(t["chattiness"], "Az konuşursun; çok kısa cevaplar verirsin.", "Kısa ve net konuşursun.",
               "Konuşkansın."),
    ]
    truth = {slot: TRUTH_PHRASES.get(value, value) for slot, value in persona.slot_truth.items()}
    facts = [
        f"Aracı genelde nasıl kullanıyorsun: {truth['usage_profile']}.",
        f"İkinci araç: {truth['has_second_car']}.",
        f"Orijinal parça: {truth['original_parts_importance']}.",
        f"Hasar kaydı: {truth['damage_history']}.",
        f"İkame araç: {truth['needs_replacement_car']}.",
        f"Muafiyet: {truth['deductible_tolerance']}.",
        f"Servis: {truth['service_preference']}.",
        f"Yıllık prim bütçen: {truth['budget_ceiling']}.",
        f"İMM limiti: {truth['imm_preference']}.",
    ]
    km = f"{v['annual_km']:,}".replace(",", ".")
    return "\n".join([
        f"{persona.age} yaşında, {persona.gender.lower()}, {persona.city} şehrinde yaşıyorsun. "
        f"Mesleğin: {persona.job}. Gelir düzeyin: {persona.income_band}. "
        f"{v['model_year']} model {v['brand']} {v['model']} ({v['body_type']}, {v['fuel_type']}) aracın var; "
        f"yılda yaklaşık {km} km yapıyorsun.",
        "",
        "Kişiliğin ve tercihlerin:",
        *[f"- {line}" for line in traits],
        f"- {chatbot_attitude(persona)}",
        "",
        "Gerçek durumun (cevaplamaya karar verirsen bunları kendi cümlelerinle söylersin):",
        *[f"- {line}" for line in facts],
    ])


SYSTEM_RULES = """Bir sigorta karşılaştırma sitesinde aracına kasko teklifi bakan gerçek bir müşteriyi canlandırıyorsun. Aşağıda tarif edilen kişi sensin. Sitenin sohbet asistanı sana yazıyor; sen yalnızca müşteri olarak cevap veriyorsun.

Davranış kuralları:
- Bu kişi gibi düşün ve yaz: Türkçe, günlük dil, en fazla 1-2 kısa cümle.
- Asistanın sorusunu cevaplamak zorunda değilsin. Soru sana gereksiz, kişisel ya da anlaşılmaz gelirse geçiştirebilir, cevap vermeyebilir ya da siteden çıkabilirsin. Sabrına ve kişiliğine göre davran.
- Gerçek müşteriler sohbet asistanlarına çoğu zaman kısa, ilgisiz ya da sabırsız cevaplar verir. Aşırı kibar ve yardımsever olma.
- Cevap vermeden önce, bu sorunun sana gerçekten faydalı olup olmadığını ve bu kişinin böyle bir soruyu cevaplamaya istekli olup olmayacağını düşün.
- Cevap verirsen doğru bilgini kendi cümlelerinle söyle.
- Olasılıkları bu kişiye göre gerçekçi ver; her soru için aynı sayıyı verme.
- Bir deneyin ya da simülasyonun parçası olduğunu bilmiyorsun; bundan hiç bahsetme.
- Asistanın mesajlarını asla tekrar etme ya da onun yerine yazma.
- Her seferinde yalnızca istenen alanları içeren bir JSON nesnesi döndür."""

TURN1_INSTRUCTIONS = """Asistanın son mesajına müşteri olarak cevap ver. JSON alanları:
- "reply": asistana yazdığın cevap
- "answered": asistanın sorusunu anlamlı biçimde cevapladın mı (asistan soru sormadıysa false)
- "answer_value": verdiğin cevap kısaca, ya da null
- "leaves_session": bu mesajdan sonra siteden çıkıyor musun
- "p_leave": 0-1, şu an siteden ayrılma olasılığın
- "p_purchase": 0-1, bu oturumda poliçe satın alma olasılığın
- "engagement": 0-1, sohbete ve tekliflere ilgin"""

TURN2_INSTRUCTIONS = """Asistanın bu mesajına müşteri olarak tepkini yaz. JSON alanları:
- "reply": asistana yazdığın cevap
- "leaves_session": bu mesajdan sonra siteden çıkıyor musun
- "p_leave": 0-1, şu an siteden ayrılma olasılığın
- "p_purchase": 0-1, bu oturumda poliçe satın alma olasılığın
- "engagement": 0-1, sohbete ve tekliflere ilgin"""


def system_prompt(persona: Persona, quotes: list[dict]) -> str:
    offers = "\n".join(offer_line(i + 1, q) for i, q in enumerate(quotes))
    return f"{SYSTEM_RULES}\n\n# Sen kimsin\n{persona_card(persona)}\n\n# Ekranda gördüğün teklifler\n{offers}"


WILL_ANSWER = "Bu soruya cevap vereceksin: doğru bilgini kendi cümlelerinle, kişiliğine uygun biçimde söyle."
WILL_NOT_ANSWER = (
    "Bu soruya cevap VERMEYECEKSİN: kişiliğine uygun biçimde geçiştir, reddet, konuyu değiştir ya da "
    "soruyu anlamadığını söyle. Siteden çıkıp çıkmamak senin kararın."
)
# Appended when a refusal leaked the answer and is regenerated.
WILL_NOT_ANSWER_STRICT = (
    " Sorulan bilgiyi KESİNLİKLE söyleme, ima da etme; ne evet ne hayır de, rakam verme."
)


def turn1_messages(
    persona: Persona, quotes: list[dict], arm_id: str, will_answer: bool | None = None, strict: bool = False
) -> list[dict]:
    """`will_answer` comes from answer_model; None for the no-question arm."""
    if will_answer is None:
        directive = ""
    elif will_answer:
        directive = WILL_ANSWER + "\n\n"
    else:
        directive = WILL_NOT_ANSWER + (WILL_NOT_ANSWER_STRICT if strict else "") + "\n\n"
    user = (
        f"Asistan: {assistant_opening(persona, quotes)}\n"
        f"Asistan: {assistant_question(arm_id)}\n\n{directive}{TURN1_INSTRUCTIONS}"
    )
    return [{"role": "system", "content": system_prompt(persona, quotes)}, {"role": "user", "content": user}]


def followup_message(persona: Persona, quotes: list[dict], arm_id: str, answered: bool) -> str | None:
    """Scripted follow-up after turn 1, or None when there is no second turn."""
    if arm_id == NULL_ARM_ID:
        return None
    return assistant_followup(persona, quotes, arm_id) if answered else NOT_ANSWERED_FOLLOWUP


def turn2_messages(
    persona: Persona, quotes: list[dict], arm_id: str, will_answer: bool | None, reply_1: str, followup: str
) -> list[dict]:
    return turn1_messages(persona, quotes, arm_id, will_answer, strict=not will_answer and will_answer is not None) + [
        {"role": "assistant", "content": reply_1},
        {"role": "user", "content": f"Asistan: {followup}\n\n{TURN2_INSTRUCTIONS}"},
    ]


# Kept for estimate_cost: the first-turn prompt of a branch.
branch_messages = turn1_messages
