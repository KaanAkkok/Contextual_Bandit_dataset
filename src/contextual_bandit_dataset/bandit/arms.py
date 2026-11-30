from dataclasses import dataclass, field

NULL_ARM_ID = "q_null"


@dataclass(frozen=True)
class Arm:
    arm_id: str
    question: str
    profile_slot: str
    semantic_group: str
    expert_prior: dict[str, float] = field(default_factory=dict)
    options: tuple[str, ...] = ()

    @property
    def is_null(self) -> bool:
        return self.arm_id == NULL_ARM_ID


QUESTION_POOL: tuple[Arm, ...] = (
    Arm(
        arm_id="q_usage_profile",
        question="Aracınızı günlük şehir içi için mi yoksa uzun yol için mi kullanıyorsunuz?",
        profile_slot="usage_profile",
        semantic_group="Mağduriyet Azaltma",
        expert_prior={
            "price_sensitive": 0.35,
            "value_seeking": 0.55,
            "risk_averse": 0.45,
        },
        options=("Şehir içi", "Uzun yol", "İkisi de"),
    ),
    Arm(
        arm_id="q_second_car",
        question="Evde ikinci bir araç var mı?",
        profile_slot="has_second_car",
        semantic_group="Mağduriyet Azaltma",
        expert_prior={
            "price_sensitive": 0.70,
            "value_seeking": 0.40,
            "risk_averse": 0.25,
        },
        options=("Evet, var", "Hayır, tek aracım"),
    ),
    Arm(
        arm_id="q_original_parts",
        question="Onarımda orijinal parça kullanılması sizin için ne kadar önemli?",
        profile_slot="original_parts_importance",
        semantic_group="Onarım Kalitesi",
        expert_prior={
            "price_sensitive": 0.30,
            "value_seeking": 0.60,
            "risk_averse": 0.75,
        },
        options=("Çok önemli", "Fiyata göre değişir", "Önemli değil"),
    ),
    Arm(
        arm_id="q_damage_history",
        question="Aracınız için daha önce hasar kaydı açıldı mı?",
        profile_slot="damage_history",
        semantic_group="Cebinden Ödeme Riski",
        expert_prior={
            "price_sensitive": 0.45,
            "value_seeking": 0.45,
            "risk_averse": 0.60,
        },
        options=("Evet", "Hayır", "Emin değilim"),
    ),
    Arm(
        arm_id="q_replacement_car",
        question="Aracınız servisteyken alternatif bir araca ihtiyaç duyar mısınız?",
        profile_slot="needs_replacement_car",
        semantic_group="Mağduriyet Azaltma",
        expert_prior={
            "price_sensitive": 0.50,
            "value_seeking": 0.55,
            "risk_averse": 0.65,
        },
        options=("Evet, şart", "Birkaç gün yeterli", "Gerek yok"),
    ),
    Arm(
        arm_id="q_deductible_tolerance",
        question="Hasar anında cebinizden ödeyebileceğiniz bir muafiyet tutarı var mı?",
        profile_slot="deductible_tolerance",
        semantic_group="Cebinden Ödeme Riski",
        expert_prior={
            "price_sensitive": 0.65,
            "value_seeking": 0.45,
            "risk_averse": 0.30,
        },
        options=("Düşük olsun", "Orta", "Prim düşecekse yüksek olabilir"),
    ),
    Arm(
        arm_id="q_service_preference",
        question="Onarım için yetkili servis mi yoksa serbest servis mi tercih edersiniz?",
        profile_slot="service_preference",
        semantic_group="Avantajlı Servis Paketi",
        expert_prior={
            "price_sensitive": 0.40,
            "value_seeking": 0.55,
            "risk_averse": 0.70,
        },
        options=("Yetkili servis", "Serbest servis", "Fark etmez"),
    ),
    Arm(
        arm_id="q_budget_ceiling",
        question="Yıllık prim için düşündüğünüz bir üst bütçe var mı?",
        profile_slot="budget_ceiling",
        semantic_group="Finansal Koruma",
        expert_prior={
            "price_sensitive": 0.80,
            "value_seeking": 0.45,
            "risk_averse": 0.20,
        },
        options=("25.000 TL altı", "25.000-45.000 TL", "Bütçe önemli değil"),
    ),
    Arm(
        arm_id="q_imm_awareness",
        question="İMM (İhtiyari Mali Mesuliyet) limitinizin yüksek olmasını ister misiniz?",
        profile_slot="imm_preference",
        semantic_group="Finansal Koruma",
        expert_prior={
            "price_sensitive": 0.25,
            "value_seeking": 0.50,
            "risk_averse": 0.80,
        },
        options=("Evet, en yüksek", "Orta seviye yeterli", "İMM nedir?"),
    ),
    Arm(
        arm_id=NULL_ARM_ID,
        question="",
        profile_slot="",
        semantic_group="",
        expert_prior={
            "price_sensitive": 0.30,
            "value_seeking": 0.30,
            "risk_averse": 0.30,
        },
    ),
)

ARMS_BY_ID: dict[str, Arm] = {arm.arm_id: arm for arm in QUESTION_POOL}
ARM_IDS: tuple[str, ...] = tuple(arm.arm_id for arm in QUESTION_POOL)
ASKABLE_ARM_IDS: tuple[str, ...] = tuple(
    arm.arm_id for arm in QUESTION_POOL if not arm.is_null
)


def get_arm(arm_id: str) -> Arm | None:
    return ARMS_BY_ID.get(arm_id)


def eligible_arm_ids(answered_slots: set[str]) -> list[str]:
    eligible = [
        arm.arm_id
        for arm in QUESTION_POOL
        if not arm.is_null and arm.profile_slot not in answered_slots
    ]
    eligible.append(NULL_ARM_ID)
    return eligible
