"""Synthetic customer personas for the chat simulation.

A persona has two layers:

* **Hidden ground truth** (`traits`, `slot_truth`): what the customer really
  is and would truthfully answer to each bandit question. Only the simulated
  customer sees this.
* **Observed by the system** (`system_profile`, `behavior`, `session`): what
  the production bandit would see before choosing a question. This is what
  goes into `build_context()`.

Archetypes are mixture components, not fixed profiles: traits are drawn from
Beta distributions around archetype centres, so personas overlap and no two
share the same context vector. All weights and centres are modelling
assumptions, documented in simulation/README.md.

No real customer data is used. Identity fields are explicit synthetic
placeholders.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

SIMULATION_YEAR = 2026

ARCHETYPE_WEIGHTS: dict[str, float] = {
    "price_sensitive": 0.45,
    "value_seeking": 0.35,
    "risk_averse": 0.20,
}

TRAIT_CENTERS: dict[str, dict[str, float]] = {
    "price_sensitive": {"price_focus": 0.80, "coverage_focus": 0.30, "risk_aversion": 0.35},
    "value_seeking": {"price_focus": 0.50, "coverage_focus": 0.60, "risk_aversion": 0.50},
    "risk_averse": {"price_focus": 0.25, "coverage_focus": 0.80, "risk_aversion": 0.80},
}
# Traits independent of archetype: (mean, concentration)
SHARED_TRAITS: dict[str, tuple[float, float]] = {
    "insurance_literacy": (0.50, 4.0),
    "patience": (0.55, 4.0),
    "privacy_concern": (0.35, 4.0),
    "chattiness": (0.45, 4.0),
}
TRAIT_CONCENTRATION = 8.0

# (display name, slug used in the system profile, weight). Slugs are ASCII
# lower-case because context.py compares lower-cased city names to ASCII keys.
CITIES: tuple[tuple[str, str, float], ...] = (
    ("İstanbul", "istanbul", 0.30),
    ("Ankara", "ankara", 0.12),
    ("İzmir", "izmir", 0.08),
    ("Bursa", "bursa", 0.05),
    ("Antalya", "antalya", 0.05),
    ("Kocaeli", "kocaeli", 0.04),
    ("Konya", "konya", 0.03),
    ("Adana", "adana", 0.03),
    ("Gaziantep", "gaziantep", 0.02),
    ("Kayseri", "kayseri", 0.03),
    ("Eskişehir", "eskisehir", 0.03),
    ("Samsun", "samsun", 0.03),
    ("Trabzon", "trabzon", 0.03),
    ("Denizli", "denizli", 0.03),
    ("Manisa", "manisa", 0.03),
    ("Sakarya", "sakarya", 0.03),
    ("Tekirdağ", "tekirdag", 0.03),
    ("Malatya", "malatya", 0.02),
    ("Erzurum", "erzurum", 0.02),
)

# (brand, model, body type, approximate 2026 new-vehicle value in TL)
VEHICLES: tuple[tuple[str, str, str, int], ...] = (
    ("Fiat", "Egea", "sedan", 1_050_000),
    ("Renault", "Clio", "hatchback", 1_100_000),
    ("Opel", "Corsa", "hatchback", 1_150_000),
    ("Toyota", "Corolla", "sedan", 1_550_000),
    ("Honda", "Civic", "sedan", 1_750_000),
    ("Dacia", "Duster", "suv", 1_350_000),
    ("Hyundai", "Tucson", "suv", 2_200_000),
    ("Peugeot", "3008", "suv", 2_100_000),
    ("Volkswagen", "Passat", "sedan", 2_400_000),
    ("BMW", "3 Serisi", "sedan", 3_400_000),
    ("Togg", "T10X", "suv", 2_200_000),
    ("Ford", "Transit Custom", "ticari", 1_900_000),
)

FIRST_NAMES = {
    "Kadın": ("Ayşe", "Elif", "Zeynep", "Fatma", "Merve", "Selin", "Esra", "Derya", "Gül", "Seda"),
    "Erkek": ("Mehmet", "Ahmet", "Mustafa", "Emre", "Burak", "Can", "Murat", "Hakan", "Serkan", "Okan"),
}
JOBS_BY_AGE = (
    (19, 24, ("öğrenci", "satış danışmanı", "kurye")),
    (25, 59, (
        "öğretmen", "mühendis", "esnaf", "memur", "muhasebeci", "hemşire",
        "satış temsilcisi", "yazılımcı", "şoför", "doktor", "avukat", "serbest meslek",
    )),
    (60, 80, ("emekli",)),
)


@dataclass
class Persona:
    persona_id: str
    archetype: str
    traits: dict[str, float]
    first_name: str
    gender: str
    age: int
    city: str
    job: str
    income_band: str
    vehicle: dict
    slot_truth: dict[str, str]
    system_profile: dict
    behavior: dict
    session: dict
    known_slots: list[str] = field(default_factory=list)
    profile_record: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def _beta(rng: np.random.Generator, mean: float, concentration: float) -> float:
    mean = min(max(mean, 0.02), 0.98)
    return float(rng.beta(mean * concentration, (1.0 - mean) * concentration))


def _pick(rng: np.random.Generator, options, weights=None):
    index = int(rng.choice(len(options), p=weights))
    return options[index]


def _job(rng: np.random.Generator, age: int) -> str:
    for low, high, jobs in JOBS_BY_AGE:
        if low <= age <= high:
            return _pick(rng, jobs)
    return "serbest meslek"


def _income_band(rng: np.random.Generator, job: str, price_focus: float) -> str:
    if job in ("öğrenci", "kurye"):
        weights = [0.7, 0.25, 0.05]
    elif job in ("doktor", "avukat", "yazılımcı", "mühendis"):
        weights = [0.05, 0.45, 0.50]
    else:
        weights = [0.35, 0.45, 0.20]
    shift = 0.25 * (price_focus - 0.5)
    weights = np.clip(np.array(weights) + [shift, 0.0, -shift], 0.01, None)
    return _pick(rng, ("düşük", "orta", "yüksek"), weights / weights.sum())


def _vehicle(rng: np.random.Generator, traits: dict[str, float], income: str) -> dict:
    mean_age = 3.0 + 9.0 * traits["price_focus"] - 3.0 * traits["risk_aversion"]
    vehicle_age = int(np.clip(rng.poisson(max(mean_age, 0.5)), 0, 20))

    affordable = [v for v in VEHICLES if income == "yüksek" or v[3] < 2_500_000]
    brand, model, body, new_value = _pick(rng, affordable)
    if brand == "Togg" and vehicle_age > 3:
        vehicle_age = int(rng.integers(0, 4))

    if brand == "Togg":
        fuel = "elektrik"
    elif body == "ticari":
        fuel = "dizel"
    elif brand in ("Toyota", "Honda", "Hyundai"):
        fuel = _pick(rng, ("benzin", "dizel", "hibrit"), [0.45, 0.20, 0.35])
    else:
        fuel = _pick(rng, ("benzin", "dizel", "lpg"), [0.55, 0.35, 0.10])
    value = new_value * (0.88**vehicle_age) * float(rng.lognormal(0.0, 0.08))
    base_km = 30_000 if body == "ticari" else 14_000
    annual_km = int(np.clip(rng.lognormal(np.log(base_km), 0.45), 2_000, 90_000) // 500 * 500)

    return {
        "brand": brand,
        "model": model,
        "model_year": SIMULATION_YEAR - vehicle_age,
        "vehicle_age": vehicle_age,
        "body_type": body,
        "fuel_type": fuel,
        "vehicle_value": int(round(value, -3)),
        "annual_km": annual_km,
    }


def _slot_truth(
    rng: np.random.Generator, traits: dict[str, float], age: int, income: str, vehicle: dict
) -> dict[str, str]:
    """What the customer would truthfully answer to each bandit question.

    Values use the answer options from backend/src/bandit/arms.py. For
    `budget_ceiling`, arms.py uses 2026 kasko brackets ("25.000 TL altı",
    "25.000-45.000 TL", "Bütçe önemli değil"), while truth keeps a concrete TL
    figure ("Yaklaşık X.000 TL" or "Butce onemli degil").
    """
    price, coverage, risk = traits["price_focus"], traits["coverage_focus"], traits["risk_aversion"]
    literacy = traits["insurance_literacy"]
    km, v_age = vehicle["annual_km"], vehicle["vehicle_age"]

    if km >= 25_000:
        usage = "Uzun yol"
    elif km <= 9_000:
        usage = "Sehir ici"
    else:
        usage = _pick(rng, ("Sehir ici", "Ikisi de", "Uzun yol"), [0.35, 0.50, 0.15])

    p_second_car = 0.10 + 0.25 * (income == "yüksek") + 0.10 * (35 <= age <= 60)
    has_second_car = rng.random() < p_second_car

    parts_score = coverage - 0.6 * price + 0.2 * (v_age < 5)
    if parts_score > 0.45:
        parts = "Cok onemli"
    elif parts_score < 0.05:
        parts = "Onemli degil"
    else:
        parts = "Fiyata gore degisir"

    p_damage = 0.18 + 0.15 * (age < 28) + 0.05 * (km > 25_000)
    if literacy < 0.25 and rng.random() < 0.15:
        damage = "Emin degilim"
    else:
        damage = "Evet" if rng.random() < p_damage else "Hayir"

    need = 0.5 * (risk + coverage) + 0.2 * (usage == "Uzun yol")
    if has_second_car:
        need -= 0.4
    replacement = "Evet, sart" if need > 0.6 else "Birkac gun yeterli" if need > 0.35 else "Gerek yok"

    tolerance = price - risk
    deductible = (
        "Prim dususe yuksek olabilir" if tolerance > 0.3 else "Dusuk olsun" if tolerance < -0.2 else "Orta"
    )

    service_score = coverage + 0.3 * (v_age < 5) - 0.4 * price
    service = (
        "Yetkili servis" if service_score > 0.5 else "Serbest servis" if service_score < 0.1 else "Fark etmez"
    )

    if price > 0.55:
        budget_tl = vehicle["vehicle_value"] * float(rng.uniform(0.018, 0.026))
        budget = f"Yaklaşık {int(round(budget_tl, -3)):,} TL".replace(",", ".")
    else:
        budget = "Butce onemli degil"

    if literacy < 0.25:
        imm = "IMM nedir?"
    elif risk > 0.6:
        imm = "Evet, en yuksek"
    else:
        imm = "Orta seviye yeterli"

    return {
        "usage_profile": usage,
        "has_second_car": "Evet, var" if has_second_car else "Hayir, tek aracim",
        "original_parts_importance": parts,
        "damage_history": damage,
        "needs_replacement_car": replacement,
        "deductible_tolerance": deductible,
        "service_preference": service,
        "budget_ceiling": budget,
        "imm_preference": imm,
    }


def _behavior(rng: np.random.Generator, traits: dict[str, float]) -> dict:
    """Browsing signals before the decision point (observed by the system)."""
    price, coverage = traits["price_focus"], traits["coverage_focus"]
    literacy, patience = traits["insurance_literacy"], traits["patience"]
    return {
        "dwell_seconds": round(float(rng.gamma(4.0, (40 + 120 * patience) / 4.0)), 1),
        "offer_clicks": int(rng.poisson(1.5 + 3.0 * coverage + 1.5 * literacy)),
        "filter_changes": int(rng.poisson(0.5 + 2.5 * price)),
        "price_filter_uses": int(rng.poisson(0.3 + 2.5 * price)),
        "imm_filter_uses": int(rng.poisson(0.2 + 2.0 * traits["risk_aversion"] * literacy)),
        "cheap_offer_click_ratio": round(_beta(rng, 0.15 + 0.7 * price, 6.0), 3),
        "coverage_dwell_seconds": round(float(rng.gamma(3.0, (15 + 100 * coverage) / 3.0)), 1),
        "compare_uses": int(rng.poisson(0.3 + 3.0 * coverage * literacy)),
        "chat_interactions": int(rng.poisson(0.3 * traits["chattiness"])),
    }


def _stated_preference(rng: np.random.Generator, archetype: str) -> str:
    """Preference the customer may have stated at registration (noisy)."""
    if rng.random() > 0.6:
        return ""
    own = {"price_sensitive": "fiyat", "value_seeking": "denge", "risk_averse": "kapsam"}[archetype]
    if rng.random() < 0.75:
        return own
    return _pick(rng, [p for p in ("fiyat", "denge", "kapsam") if p != own])


def _profile_record(persona_id: str, first_name: str, gender: str, age: int, city: str,
                    job: str, vehicle: dict, is_renewal: bool) -> dict:
    """Same key structure as data/profile_schema.json, with synthetic values only."""
    return {
        "customerId": f"SYN-{persona_id}",
        "customerInfo": {
            "name": first_name,
            "surname": "SENTETIK",
            "identityNo": f"SYN-{persona_id}",
            "birthDate": f"{SIMULATION_YEAR - age}-01-01",
            "gender": gender,
            "job": job,
            "phone": None,
            "city": city,
            "district": None,
        },
        "assetInfo": {
            "plate": None,
            "brand": vehicle["brand"],
            "model": vehicle["model"],
            "modelYear": vehicle["model_year"],
            "vehicleType": vehicle["body_type"],
            "usageType": "ticari" if vehicle["body_type"] == "ticari" else "hususi",
            "fuelType": vehicle["fuel_type"],
            "vehicleValue": vehicle["vehicle_value"],
            "chassisNo": None,
            "engineNo": None,
            "seatCount": 5,
        },
        "offerRequestInfo": {
            "isRenewal": is_renewal,
            "hasPreviousPolicy": is_renewal,
            "previousPolicyEndDate": None,
            "previousPolicyFirm": None,
            "policyStartDate": f"{SIMULATION_YEAR}-11-01",
            "policyEndDate": f"{SIMULATION_YEAR + 1}-11-01",
        },
        "previousOfferInfo": [],
    }


def generate_persona(rng: np.random.Generator, index: int) -> Persona:
    persona_id = f"P{index:04d}"
    archetype = _pick(rng, list(ARCHETYPE_WEIGHTS), list(ARCHETYPE_WEIGHTS.values()))

    traits = {
        name: round(_beta(rng, center, TRAIT_CONCENTRATION), 3)
        for name, center in TRAIT_CENTERS[archetype].items()
    }
    traits.update(
        {name: round(_beta(rng, mean, conc), 3) for name, (mean, conc) in SHARED_TRAITS.items()}
    )

    gender = _pick(rng, ("Kadın", "Erkek"), [0.3, 0.7])
    age = int(np.clip(rng.normal(42, 12), 19, 78))
    city_name, city_slug, _ = _pick(rng, CITIES, [c[2] for c in CITIES] / np.sum([c[2] for c in CITIES]))
    job = _job(rng, age)
    income = _income_band(rng, job, traits["price_focus"])
    vehicle = _vehicle(rng, traits, income)
    slot_truth = _slot_truth(rng, traits, age, income, vehicle)
    is_renewal = bool(rng.random() < 0.55)

    behavior = _behavior(rng, traits)
    system_profile = {
        "preference": _stated_preference(rng, archetype),
        "vehicle_age": vehicle["vehicle_age"],
        "annual_km": vehicle["annual_km"] if rng.random() < 0.4 else None,
        "city": city_slug,
        "body_type": vehicle["body_type"],
    }
    known = [k for k in ("preference", "annual_km") if system_profile.get(k)]
    session = {
        "stage": "listing",
        "questions_asked": 0,
        "questions_answered": 0,
        "profile_completeness": round(0.45 + 0.10 * len(known) + float(rng.uniform(-0.05, 0.05)), 3),
    }

    first_name = _pick(rng, FIRST_NAMES[gender])
    return Persona(
        persona_id=persona_id,
        archetype=archetype,
        traits=traits,
        first_name=first_name,
        gender=gender,
        age=age,
        city=city_name,
        job=job,
        income_band=income,
        vehicle=vehicle,
        slot_truth=slot_truth,
        system_profile=system_profile,
        behavior=behavior,
        session=session,
        known_slots=[],
        profile_record=_profile_record(
            persona_id, first_name, gender, age, city_name, job, vehicle, is_renewal
        ),
    )


def generate_personas(n: int, seed: int) -> list[Persona]:
    rng = np.random.default_rng(seed)
    return [generate_persona(rng, i + 1) for i in range(n)]
