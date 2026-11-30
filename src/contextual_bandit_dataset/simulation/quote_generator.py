"""Synthetic kasko offers for a persona, in the data/quote_schema.json format.

Each offer copies the template's coverage list and varies the six coverages
the bandit questions are about (IMM, replacement car, service network, parts,
deductible, glass), so that the customer's answer to a question changes which
offer fits them best.

Insurer names are generic ("Sigorta A" ...) on purpose: the premiums are
synthetic and must not be attributed to real companies.
"""

from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from contextual_bandit_dataset.core.settings import settings

from .personas import Persona

TEMPLATE_PATH = settings.QUOTE_SCHEMA_PATH
_COVERAGE_ALIASES: dict[str, str] = {
    "KSK-YEDEK-PARCA": "KSK-YDK-PRC-UYG",
    "KSK-CAM": "KSK-ORJINAL-CAM",
}
QUOTE_DATE = date(2026, 10, 14)
FIRMS = tuple(f"Sigorta {letter}" for letter in "ABCDEFGH")
BASE_RATE = 0.030  # annual premium / vehicle value for the standard tier

# tier -> (premium multiplier, coverage overrides)
TIERS: dict[str, tuple[float, dict[str, str]]] = {
    "Ekonomik Kasko": (0.78, {
        "KSK-IMM": "500.000 TL",
        "KSK-KA": "Yok",
        "KSK-SERVISSECIMI": "Anlaşmalı Özel Servisler",
        "KSK-YDK-PRC-UYG": "Eşdeğer Parça",
        "KSK-MUAFIYET": "%5 Muafiyet",
        "KSK-ORJINAL-CAM": "Muadil Cam (Anlaşmalı Servis)",
    }),
    "Standart Kasko": (1.00, {
        "KSK-IMM": "1.000.000 TL",
        "KSK-KA": "Yılda 2 kez 7 gün",
        "KSK-SERVISSECIMI": "Anlaşmalı Servisler",
        "KSK-YDK-PRC-UYG": "Eşdeğer Parça",
        "KSK-MUAFIYET": "%2 Muafiyet",
        "KSK-ORJINAL-CAM": "Muadil Cam (Anlaşmalı Servis)",
    }),
    "Genişletilmiş Kasko": (1.22, {
        "KSK-IMM": "5.000.000 TL",
        "KSK-KA": "Yılda 2 kez 15 gün",
        "KSK-SERVISSECIMI": "Tüm Yetkili ve Özel Servisler",
        "KSK-YDK-PRC-UYG": "Orijinal Parça",
        "KSK-MUAFIYET": "Muafiyet Uygulanmaz",
        "KSK-ORJINAL-CAM": "Orijinal Cam (Yetkili Servis)",
    }),
    "Premium Kasko": (1.45, {
        "KSK-IMM": "Sınırsız",
        "KSK-KA": "Yılda 2 kez 15 gün (aynı sınıf)",
        "KSK-SERVISSECIMI": "Tüm Yetkili Servisler",
        "KSK-YDK-PRC-UYG": "Orijinal Parça",
        "KSK-MUAFIYET": "Muafiyet Uygulanmaz",
        "KSK-ORJINAL-CAM": "Orijinal Cam (Yetkili Servis)",
    }),
}
# A firm sometimes deviates on one coverage, creating price/coverage trade-offs.
ALTERNATIVE_VALUES: dict[str, tuple[str, ...]] = {
    "KSK-KA": ("Yok", "Yılda 2 kez 7 gün", "Yılda 2 kez 15 gün"),
    "KSK-YDK-PRC-UYG": ("Eşdeğer Parça", "Orijinal Parça"),
    "KSK-MUAFIYET": ("Muafiyet Uygulanmaz", "%2 Muafiyet", "%5 Muafiyet"),
    "KSK-SERVISSECIMI": ("Anlaşmalı Servisler", "Tüm Yetkili ve Özel Servisler"),
}
METROPOLITAN = {"istanbul", "ankara", "izmir"}


def _normalize_template(raw: dict) -> dict:
    """Normalize either a single camelCase offer template or a PascalCase catalog (`offers` list)."""
    if "productInfo" in raw and "coverageList" in raw:
        return raw

    sample = raw["offers"][0] if isinstance(raw.get("offers"), list) and raw["offers"] else raw
    prod = sample.get("productInfo") or sample.get("ProductInfo") or {}
    covs_raw = sample.get("coverageList") or sample.get("CoverageList") or []

    cov_list: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for c in covs_raw:
        if not isinstance(c, dict):
            continue
        raw_name = str(c.get("coverageName") or c.get("CoverageName") or "").strip()
        if not raw_name:
            continue
        name = _COVERAGE_ALIASES.get(raw_name, raw_name)
        val = str(c.get("coverageValue") or c.get("CoverageValue") or "").strip()
        group = str(c.get("coverageGroup") or c.get("CoverageGroup") or "").strip()
        entry: dict[str, str] = {"coverageName": name, "coverageValue": val}
        if group:
            entry["coverageGroup"] = group
        cov_list.append(entry)
        seen_names.add(name)

    for required_name in next(iter(TIERS.values()))[1]:
        if required_name not in seen_names:
            cov_list.append({"coverageName": required_name, "coverageValue": ""})

    return {
        "offerId": str(sample.get("offerId") or sample.get("OfferId") or ""),
        "totalPremium": float(sample.get("totalPremium") or sample.get("TotalAmount") or 0.0),
        "discountAmount": float(sample.get("discountAmount") or sample.get("DiscountAmount") or 0.0),
        "netAmount": float(sample.get("netAmount") or sample.get("NetAmount") or 0.0),
        "installmentOptions": [],
        "productInfo": {
            "productId": prod.get("productId", prod.get("ProductId")),
            "firmId": prod.get("firmId", prod.get("FirmId")),
            "firmName": str(prod.get("firmName") or prod.get("FirmName") or ""),
            "productName": str(prod.get("productName") or prod.get("ProductName") or ""),
            "productLogo": prod.get("productLogo", prod.get("ProductLogo")),
        },
        "coverageList": cov_list,
    }


def _load_template() -> dict:
    path = Path(settings.QUOTE_SCHEMA_PATH)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _normalize_template(raw)


def _premium(rng: np.random.Generator, persona: Persona, multiplier: float) -> float:
    vehicle = persona.vehicle
    premium = vehicle["vehicle_value"] * BASE_RATE * multiplier
    premium *= 1.0 + 0.01 * vehicle["vehicle_age"]
    premium *= 1.15 if persona.system_profile["city"] in METROPOLITAN else 1.0
    premium *= 1.25 if persona.slot_truth["damage_history"] == "Evet" else 1.0
    premium *= float(rng.lognormal(0.0, 0.08))  # firm-level pricing noise
    return round(premium, 2)


def generate_quotes(rng: np.random.Generator, persona: Persona) -> list[dict]:
    template = _load_template()
    count = int(rng.integers(4, 7))
    firms = rng.choice(FIRMS, size=count, replace=False)
    tier_names = list(TIERS)
    quotes = []
    for firm in firms:
        tier = tier_names[int(rng.choice(len(tier_names), p=[0.25, 0.35, 0.25, 0.15]))]
        multiplier, overrides = TIERS[tier]
        overrides = dict(overrides)
        if rng.random() < 0.35:
            key = list(ALTERNATIVE_VALUES)[int(rng.integers(len(ALTERNATIVE_VALUES)))]
            overrides[key] = ALTERNATIVE_VALUES[key][int(rng.integers(len(ALTERNATIVE_VALUES[key])))]

        total = _premium(rng, persona, multiplier)
        discount = round(total * float(rng.uniform(0.0, 0.05)), 2)
        net = round(total - discount, 2)

        quote = copy.deepcopy(template)
        quote["totalPremium"] = total
        quote["discountAmount"] = discount
        quote["netAmount"] = net
        quote["installmentOptions"] = [
            {"installmentCount": 1, "installmentAmount": 0.0},
            {"installmentCount": 12, "installmentAmount": round(net * 1.03 / 12, 2)},
        ]
        quote["productInfo"].update({
            "productName": tier,
            "firmName": str(firm),
            "saleClosed": False,
            "expireDate": (QUOTE_DATE + timedelta(days=30)).isoformat() + "T00:00:00+03:00",
        })
        for coverage in quote["coverageList"]:
            if coverage["coverageName"] in overrides:
                coverage["coverageValue"] = overrides[coverage["coverageName"]]
        quotes.append(quote)
    quotes.sort(key=lambda q: q["netAmount"])
    for index, quote in enumerate(quotes):
        quote["offerId"] = f"{persona.persona_id}-O{index + 1}"
    return quotes


def key_coverages(quote: dict) -> dict[str, str]:
    """The six question-relevant coverages of an offer, by coverage name."""
    wanted = set(next(iter(TIERS.values()))[1])
    return {c["coverageName"]: c["coverageValue"] for c in quote["coverageList"] if c["coverageName"] in wanted}
