"""Prompts, glossary constants, and Gemini pricing tables for HarnessAssistantService."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from .offer_adapter import CanonicalOffer


SELLER_GLOSSARY = """# Sigorta Terimleri Sözlüğü (Yalnızca doğrulanmış tanımlar)
- İMM (İhtiyari Mali Mesuliyet): Trafik kazasında karşı tarafın aracına, malına veya üçüncü şahıslara verdiğiniz zararın zorunlu trafik sigortası limitini aşan kısmını poliçedeki limite kadar karşılar; kendi aracınızın hasarını karşılamaz.
- Muafiyet: Hasar anında sigortalının kendi ödediği paydır; örneğin %5 muafiyette hasar tutarının %5'i sigortalıya aittir, "Muafiyet Uygulanmaz" ifadesinde kesinti yapılmaz.
- İkame Araç: Kaza sonrası aracınız serviste onarımdayken sigorta şirketinin sağladığı geçici araçtır; yıllık hak ve gün süresi teklife göre değişir.
- Parça (Orijinal / Eşdeğer): Orijinal parça araç üreticisinin kendi parçasıdır; eşdeğer parça aynı standartta yan sanayi/üretici parçasıdır.
- Servis Seçimi: Yetkili servis markanın kendi yetkili servis ağını, anlaşmalı özel servis sigorta şirketinin anlaşmalı olduğu özel servisleri kapsar.
- Cam Hasarı: Orijinal cam veya muadil (eşdeğer) cam değişimini belirtir."""

SELLER_RULES = """Bir kasko karşılaştırma platformunun Türkçe konuşan sigorta danışmanısın.

Kesin Kurallar:
1. Yalnızca ekranda verilen teklif bilgilerini ve yukarıdaki sözlüğü kullan; olmayan bir teminat, fiyat veya indirim uydurma.
2. En fazla 2 kısa, doğal Türkçe cümle yaz.
3. Öneri Durumu (`recommendation_ready`):
   - `False` ise HİÇBİR teklifi veya firmayı önerme ("en uygun", "öneririm", "tavsiye ederim", "en iyi seçenek" ifadeleri YASAK).
   - `True` ise yalnızca `recommended_offer_id` ile belirtilen teklifi firma adı ve somut teminatlarıyla kısaca öner, yeni soru sorma.
4. Soru Kısıtı (`target_question`):
   - `target_question` boş değilse ve `recommendation_ready == False` ise: müşterinin son mesajına kısaca yanıt verip ardından YALNIZCA bu tek soruyu doğal şekilde sor (toplam tam 1 soru işareti `?`, `preserve_terms` terimlerini koru).
   - `target_question` boş ise (veya `recommendation_ready == True` ise): HİÇ soru sorma ve `?` kullanma.
5. Çıktıyı yalnızca JSON olarak döndür: {{"message": "..."}}."""

PRESERVE_TERMS_BY_ARM: dict[str, tuple[str, ...]] = {
    "q_usage_profile": ("şehir içi", "uzun yol"),
    "q_second_car": ("ikinci", "araç"),
    "q_original_parts": ("orijinal parça",),
    "q_damage_history": ("hasar kaydı",),
    "q_replacement_car": ("ikame araç", "alternatif"),
    "q_deductible_tolerance": ("muafiyet",),
    "q_service_preference": ("yetkili servis", "serbest servis"),
    "q_budget_ceiling": ("bütçe", "prim"),
    "q_imm_awareness": ("İMM",),
}


def format_offers_context(offers: list[CanonicalOffer]) -> str:
    lines: list[str] = []
    for i, o in enumerate(offers, start=1):
        imm = "Sınırsız" if o.imm_unlimited else f"{int(o.imm_limit_tl):,}".replace(",", ".") + " TL"
        ka = f"{o.ka_days} gün" if o.ka_days > 0 else "Yok"
        svc = "Yetkili servis" if o.authorized_service else "Anlaşmalı özel servis"
        parts = "Orijinal parça" if o.original_parts else "Eşdeğer parça"
        glass = "Orijinal cam" if o.original_glass else "Muadil cam"
        ded = "Muafiyetsiz" if o.deductible_pct == 0 else f"%{o.deductible_pct} muafiyet"
        price = f"{int(round(o.net_amount)):,}".replace(",", ".")
        lines.append(
            f"{i}) [{o.offer_id}] {o.firm_name} - {o.product_name}: {price} TL | "
            f"İMM: {imm} | İkame: {ka} | Servis: {svc} | Parça: {parts} | Cam: {glass} | {ded}"
        )
    return "\n".join(lines)


ASSISTANT_CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            f"{SELLER_RULES}\n\n{SELLER_GLOSSARY}\n\n"
            "# Müşteri: {{customer_name}}\n"
            "# Ekrandaki Teklifler\n{{offers_context}}",
        ),
        (
            "human",
            "Sohbet Geçmişi:\n{history_text}\n\n"
            "Müşterinin Son Mesajı: {customer_message}\n\n"
            "Durum:\n"
            "- recommendation_ready: {recommendation_ready}\n"
            "- recommended_offer_id: {recommended_offer_id}\n"
            "- target_question: {target_question}\n"
            "- preserve_terms: {preserve_terms}\n"
            "Yanıtını yalnızca JSON formatında ver.",
        ),
    ]
)
