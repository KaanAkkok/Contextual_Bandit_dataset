# LangChain + Playwright + Offer-Belief Bandit Harness Kılavuzu

> **Son güncelleme:** 2026-11-18  
> **Kapsam:** `simulation/harness/` modülü — kasko karşılaştırma platformu için proaktif soru soran, müşteri davranışlarından teklif inancı güncelleyen ve doğru anda teklif öneren **Contextual Bandit (Bağlamsal Haydut)** simülasyon ve veri üretim sistemi.

---

## İçindekiler

1. [Bu Proje Nedir? (Hiç Bilmeyenler İçin Özet)](#1-bu-proje-nedir-hiç-bilmeyenler-için-özet)
2. [Temel Kavramlar (Sade Anlatım)](#2-temel-kavramlar-sade-anlatım)
3. [Kullanılan Teknolojiler ve Neden Seçildikleri](#3-kullanılan-teknolojiler-ve-neden-seçildikleri)
4. [Sistem Nasıl Çalışır? (Adım Adım Mimari ve Yöntem)](#4-sistem-nasıl-çalışır-adım-adım-mimari-ve-yöntem)
5. [Hızlı Başlangıç — 30 Saniyede İlk Çalıştırma (Tutorial)](#5-hızlı-başlangıç--30-saniyede-ilk-çalıştırma-tutorial)
6. [Adım Adım Kullanım Rehberi (How-To)](#6-adım-adım-kullanım-rehberi-how-to)
7. [Teknik Referans (Reference)](#7-teknik-referans-reference)
8. [Doğrulanmış Pilot Sonuçlarımız](#8-doğrulanmış-pilot-sonuçlarımız)

---

## 1. Bu Proje Nedir? (Hiç Bilmeyenler İçin Özet)

Bir kasko sigortası karşılaştırma sitesine girdiğinizi düşünün. Ekranda 6 farklı sigorta teklifi var (kimisi ucuz ama yan sanayi parçalı, kimisi pahalı ama yetkili servisli ve sınırsız İMM'li).

Klasik bir sohbet botu ya herkese aynı 5 soruyu sırayla sorup müşteriyi sıkar ya da hiç soru sormadan en ucuz teklifi önerir. Bizim kurduğumuz sistem ise **öğrenen akıllı bir satış danışmanıdır**:

1. **Müşteriyi gözlemler:** Müşteri fiyata göre mi sıraladı, hangi teklifin detayını açtı, hangi iki teklifi karşılaştırmaya ekledi?
2. **Ne zaman susup ne zaman soru soracağına karar verir:** Müşteri zaten kendi kendine inceliyorsa rahatsız etmez (`q_null` — sessiz kal). Bilgi eksiği varsa, o müşterinin profiline en uygun **tek bir proaktif soru** sorar.
3. **Teklif inancını günceller (`OfferBeliefState`):** Müşterinin her tıklaması ve her cevabı, *"Bu müşteri aslında hangi teklifi istiyor?"* sorusunun olasılık dağılımını daraltır.
4. **Doğru anda öneri yapar:** Belirsizlik yeterince düştüğünde, müşteriye tam onun ihtiyacına uyan teklifi somut teminatlarıyla önerir.

Bu harness'in (simülasyon düzeneğinin) amacı, **gerçek kullanıcı trafiği beklemeden** sentetik ama gerçekçi müşteri profilleriyle binlerce oturum üretmek, hangi soru politikasının hangi müşteride işe yaradığını **bilimsel olarak ölçmek** ve en iyi bandit algoritmasını eğitmektir.

---

## 2. Temel Kavramlar (Sade Anlatım)

| Kavram | Günlük Dilde Anlamı |
| :--- | :--- |
| **Persona (Sentetik Müşteri)** | Gerçek bir müşteriyi taklit eden profil. Örneğin: *fiyat odaklı (`price_sensitive`)*, *fayda/fiyat dengesi arayan (`value_seeking`)* veya *riskten kaçınan (`risk_averse`)*. Sabır, sigorta okuryazarlığı, gizlilik hassasiyeti ve konuşkanlık gibi gizli özelliklere sahiptir. |
| **Kol (Arm / Action)** | Asistanın her turda seçebileceği seçeneklerden biri. Sistemde **9 proaktif soru** ve **1 sessiz kalma (`q_null`)** olmak üzere toplam **10 kol** vardır. |
| **Bağlam Vektörü (`context_vector`)** | Bandit algoritmasının karar verirken baktığı **35 sayılık özet tablo** (müşterinin demografisi, arayüzdeki tıklama/sıralama davranışları, kalan belirsizlik, bilgi değeri vb.). |
| **OfferBeliefState (Teklif İnancı)** | Asistanın *"Müşteri şu an 6 tekliften hangisine ne kadar yakın?"* tahmini. Başta dağılım yaygındır (yüksek belirsizlik / yüksek entropi); tıklamalar ve yanıtlarla tek bir teklif üzerinde yoğunlaşır. |
| **Entropi & Bilgi Kazancı (`info_gain`)** | Entropi belirsizliği ölçer. Bir sorudan sonra belirsizlik ne kadar düştüyse `info_gain` o kadar yüksektir. |
| **EVPI (Beklenen Bilgi Değeri)** | *"Şu an bu soruyu sormak, doğru teklifi bulma ihtimalimizi ne kadar artırır?"* sorusunun matematiksel tahmini. |
| **Propensity (`all_propensities`)** | Bandit'in o turda her bir kolu seçme olasılığı. Bu olasılıklar kaydedildiği için, elimizdeki veriyle **başka algoritmaları** sonradan ücretsiz test edebiliriz (**Off-Policy Evaluation**). |
| **IPS / DR (Off-Policy Evaluation)** | Yeni bir algoritmayı canlı API çalıştırmadan, geçmişte toplanmış `turns.jsonl` verisi üzerinden *"Bu algoritma kullansaydı ne kadar başarılı olurdu?"* diye ölçen istatistiksel yöntemler (Inverse Propensity Scoring & Doubly Robust). |
| **Guardrail (Güvenlik Kalkanı)** | LLM asistanının kuralları çiğnemesini (örneğin henüz emin olmadan erken teklif önermesini veya tek seferde 2 soru sormasını) anında yakalayıp düzelten kod katmanı. |

---

## 3. Kullanılan Teknolojiler ve Neden Seçildikleri

| Teknoloji | Projede Nerede Kullanılıyor? | Neden Seçildi? |
| :--- | :--- | :--- |
| **Python 3.12 + NumPy** | Bandit motoru, inanç güncellemesi, ANOVA/OPE analizi | Hızlı matris işlemleri (`DelayedHybridLinUCB`) ve bilimsel hesaplama standardı. |
| **LangChain + Google Gemini (`gemini-3.8-flash` / `gemini-3.5-flash-lite`)** | `HarnessAssistantService` ve `CustomerBrain` | Doğal Türkçe diyalog üretimi, yapılandırılmış JSON yanıtlar ve token/maliyet takibi. |
| **FastAPI** | `server.py` (katalog, telemetri, bandit karar endpoint'leri) | Hem bellek içi (`TestClient`) hızlı testlerde hem gerçek HTTP sunucusu olarak aynı backend mantığını çalıştırmak için. |
| **Vue 3 + Pinia + Vite** | `frontend/` (kullanıcı arayüzü, sohbet çekmecesi, karşılaştırma) | Gerçek müşterinin gördüğü web uygulamasının ta kendisi. |
| **Playwright (Chromium)** | `PlaywrightUIEnv` (`mode_b`) | Gerçek tarayıcı açıp `[data-semantic-id]` elemanlarına tıklayarak frontend–backend uyumunu ve görsel yerleşimi doğrulamak için. |
| **JSONL (`turns.jsonl`, `sessions.jsonl`)** | `JsonlTrajectoryLogger` | Satır satır ekleme (`append`) sayesinde büyük veri setlerinde bellek şişmez ve kesinti sonrası `--resume` ile devam edilebilir. |

---

## 4. Sistem Nasıl Çalışır? (Adım Adım Mimari ve Yöntem)

### 4.1 Genel Veri Akışı

```mermaid
flowchart LR
    CB["CustomerBrain (Müşteri LLM + Sabır/Tehlike Modeli)"] -->|CustomerAction| ENV["Ortam: SemanticUIEnv (mode_a) veya PlaywrightUIEnv (mode_b)"]
    ENV -->|UI Telemetrisi + Mesaj| SRV["FastAPI Sunucusu"]
    SRV -->|Güncelle| BEL["OfferBeliefState (S=64 Posterior + EVPI)"]
    BEL -->|35 Boyutlu Bağlam| ENG["HarnessBanditEngine (DelayedHybridLinUCB)"]
    ENG -->|Karar: ask_or_null veya recommend_offer| AST["HarnessAssistantService (Asistan LLM + Guardrails)"]
    AST -->|Türkçe Yanıt / Soru / Öneri| ENV
    ENV -->|Kayıt| LOG["JsonlTrajectoryLogger (turns.jsonl + sessions.jsonl)"]
```

### 4.2 Adım Adım Bir Oturumun Yaşam Döngüsü

1. **Başlangıç (`reset`):**
   * Sentetik bir persona (`Persona`) ve o persona için 6 adet kasko teklifi (`generate_quotes`) üretilir.
   * Tüm teklifler [`offer_adapter.py`](offer_adapter.py) ile ortak `CanonicalOffer` yapısına çevrilir.
   * `OfferBeliefState` üzerinde $S=64$ boyutlu teklif vektörüyle başlangıç inanç dağılımı kurulur.

2. **Müşteri Eylemi (`CustomerBrain`):**
   * [`customer_brain.py`](customer_brain.py) iki katmanlı çalışır:
     * **Tehlike ve Sabır Modeli (`compute_hazard_step`):** Müşterinin gerçek faydası (`customer_utility`), kalan sabrı (`patience`) ve mevcut teklif eşleşmesine göre her turda satın alma (`buy`), terk etme (`abandon`) veya devam etme (`continue`) olasılığı hesaplanır.
     * **SPASM Prompt (Sıfır Sızıntı):** Müşteri LLM'ine yalnızca kendi gizli kişiliği ve ekranda gördüğü teklifler verilir; bandit'in amacı veya puanları asla sızdırılmaz. Müşteri sayfayı sıralayabilir (`sort_offers`), kart açabilir (`expand_card`), karşılaştırabilir (`toggle_compare`), sohbete yazabilir (`chat_reply`), proaktif soruyu yanıtlayabilir (`answer_proactive`) veya yok sayabilir (`ignore_proactive_and_browse`).

3. **İnanç Güncellemesi (`OfferBeliefState`):**
   * Müşteri sohbet yerine arayüzde gezinirse (ör. en ucuz teklifi açarsa), $\tau_{\text{UI}} = 0.25$ sıcaklığıyla **tavlanmış (tempered)** bir güncelleme yapılır; yani tıklama davranışı da sessizce inancı etkiler.
   * Müşteri bir proaktif soruyu yanıtladığında, ilgili slot uyumluluğuna göre teklif olasılıkları güncellenir ve bilgi kazancı (`info_gain`) hesaplanır.

4. **İki Fazlı Bandit Kararı (`HarnessBanditEngine`):**
   * **Faz 1 — `ask_or_null`:** 35 boyutlu `context_vector` üzerinden `DelayedHybridLinUCB` + Softmax-UCB ($\epsilon_{\text{floor}} = 0.05$) ile 10 koldan biri seçilir.
     * Müşteri bir soruyu **açıkça reddederse (`refused`)**, o kol oturum boyunca kalıcı olarak maskelenir.
     * Müşteri soruyu **yok sayarsa (`ignored`)**, o kola **`cooldown_turns = 2`** (2 tur bekletme) uygulanır.
   * **Faz 2 — `recommend_offer`:** En yüksek teklif olasılığı $\ge 0.55$ veya katalog entropisi $\le 0.70$ olduğunda (ya da proaktif soru limiti dolduğunda) bandit öneri fazına geçer ve en olası teklifi (`belief.top_offer()`) önerir.

5. **Asistan Yanıtı ve Guardrail (`HarnessAssistantService`):**
   * `q_null` seçildiyse ve müşteri sohbet mesajı yazmadıysa asistan LLM çağrılmaz (**\$0 maliyet**).
   * Diğer durumlarda Gemini LLM, [`prompts.py`](prompts.py) içindeki doğrulanmış sigorta sözlüğünü (`SELLER_GLOSSARY`) kullanarak en fazla 2 cümlelik Türkçe yanıt üretir.
   * `enforce_assistant_guardrails`: Öneri fazına geçmeden önce *"öneririm"*, *"en uygun"* gibi ifadeleri temizler; soru fazında tam 1 `?` olmasını ve kolun anahtar terimlerinin (`PRESERVE_TERMS_BY_ARM`) korunmasını garanti eder.

6. **Gecikmeli Ödül ve Öğrenme (`settle_session`):**
   * Anlık tur ödülü (`instant_reward`): yanıt (`+0.20`), bilgi kazancı (`+0.25 * info_gain`), UI etkileşimi (`+0.05 * ui_engagement`), ret (`-0.12`), yok sayma (`-0.08`), soru maliyeti (`-0.03`). (`q_null` için yalnızca `0.05 * ui_engagement`.)
   * Oturum sonunda terminal ödül (`buy`: **`+1.0`**, `abandon`: **`-0.35`**, `max_turns`: **`0.0`**) $\gamma = 0.85$ indirim faktörüyle geriye doğru tüm karar turlarına dağıtılır (**return-to-go**) ve bandit ağırlıkları güncellenir.

---

## 5. Hızlı Başlangıç — 30 Saniyede İlk Çalıştırma (Tutorial)

API anahtarı veya ücret harcamadan sistemi `--fake` modda 30 saniyede test edebilirsiniz:

```powershell
# 1. Tüm birim testlerini çalıştırın (30 test)
.\.venv\Scripts\python.exe -m pytest simulation\harness\tests -v

# 2. Ücretsiz (--fake) modda 10 oturumluk hızlı deneme yapın
.\.venv\Scripts\python.exe -m simulation.harness.run_experiment `
  --mode mode_a `
  --fake `
  --n-personas 10 `
  --out simulation/results/tutorial_fake_run

# 3. Özet raporu (report.json) üretin
.\.venv\Scripts\python.exe -m simulation.harness.analyze_harness --dir simulation/results/tutorial_fake_run
```

Başarılı olduğunda `simulation/results/tutorial_fake_run/` klasöründe `turns.jsonl`, `sessions.jsonl`, `bandit_state.json`, `manifest.json` ve `report.json` dosyalarının oluştuğunu göreceksiniz.

---

## 6. Adım Adım Kullanım Rehberi (How-To)

### 6.1 API Anahtarını Ayarlama
Projenin ana dizinindeki `.env` (veya `backend/.env`) dosyasına kendi Gemini anahtarınızı ekleyin (`_load_env_keys()` otomatik okur):

```env
GEMINI_API_KEY=AIzaSy...
```

### 6.2 Tarayıcıyı Ekranda Canlı İzleme (`--headed`)
`mode_b` varsayılan olarak tarayıcıyı arka planda (`headless=True`) açar. Chromium penceresinin açılıp tıklamaları ve sohbeti canlı yapmasını izlemek için `--headed` ekleyin:

```powershell
.\.venv\Scripts\python.exe -m simulation.harness.run_experiment `
  --mode mode_b `
  --live `
  --headed `
  --model gemini-3.8-flash `
  --n-personas 2 `
  --max-turns 6 `
  --out simulation/results/mode_b_headed_demo
```

### 6.3 Önerilen Veri Seti Üretim Sırası (`gemini-3.8-flash`)

1. **Counterfactual Veri Seti (`snapshot_branch` — 100 persona × 10 kol × 3 tekrar = 3.000 dal):**
   ```powershell
   .\.venv\Scripts\python.exe -m simulation.harness.run_experiment `
     --mode snapshot_branch --live --model gemini-3.8-flash `
     --n-personas 100 --repeats 3 --seed 100 `
     --out simulation/results/dataset_snapshot_100
   ```
2. **Gerçek Tarayıcı Doğrulama (`mode_b` — 50 oturum):**
   ```powershell
   .\.venv\Scripts\python.exe -m simulation.harness.run_experiment `
     --mode mode_b --live --model gemini-3.8-flash `
     --n-personas 50 --max-turns 8 --max-proactive-turns 3 --seed 200 `
     --out simulation/results/dataset_mode_b_50
   ```
3. **Ana Kapalı Döngü Veri Seti (`mode_a` — 2.000 oturum):**
   ```powershell
   .\.venv\Scripts\python.exe -m simulation.harness.run_experiment `
     --mode mode_a --live --model gemini-3.8-flash `
     --n-personas 2000 --max-turns 8 --max-proactive-turns 3 --seed 42 `
     --out simulation/results/dataset_mode_a_2000
   ```
4. **Raporlama:**
   ```powershell
   .\.venv\Scripts\python.exe -m simulation.harness.analyze_harness --dir simulation/results/dataset_mode_a_2000
   ```

### 6.4 Kesinti Kurtarma ve Bütçe Sınırı
* İnternet kesilirse veya `Ctrl+C` ile durdurursanız, aynı komuta **`--resume`** ekleyerek kaldığınız oturumdan devam edebilirsiniz.
* İsterseniz **`--max-cost-usd 5.00`** gibi bir üst sınır vererek harcama belirlenen tutara ulaşınca koşunun güvenle durmasını sağlayabilirsiniz.

---

## 7. Teknik Referans (Reference)

### 7.1 Modül Haritası (`simulation/harness/`)

| Dosya | Sorumluluğu |
| :--- | :--- |
| [`offer_adapter.py`](offer_adapter.py) | `camelCase` / `PascalCase` teklifleri ortak `CanonicalOffer` şemasına dönüştürür ve slot uyumluluk puanlarını hesaplar. |
| [`belief_state.py`](belief_state.py) | $S=64$ Bayesyen inanç dağılımı (`OfferBeliefState`), entropi, `EVPI` ve tavlanmış UI güncellemeleri ($\tau_{\text{UI}}=0.25$). |
| [`bandit_harness.py`](bandit_harness.py) | `HarnessBanditEngine` (`HARNESS_DIM = CONTEXT_DIM + 7 = 35`), `DelayedHybridLinUCB`, `all_propensities`, `cooldown_turns=2`, $\gamma=0.85$. |
| [`prompts.py`](prompts.py) | `SELLER_GLOSSARY`, `SELLER_RULES`, `PRESERVE_TERMS_BY_ARM` ve `MODEL_PRICING_PER_1M`. |
| [`assistant_service.py`](assistant_service.py) | `HarnessAssistantService`: `.env` anahtar yükleyici, Gemini LLM çağrısı (`gemini-3.*` için `thinking_level="low"`), kesik JSON temizleyici ve guardrail'ler. |
| [`customer_brain.py`](customer_brain.py) | `CustomerBrain`: `customer_utility`, `compute_hazard_step` ve sıfır-sızıntılı müşteri LLM politikası. |
| [`semantic_env.py`](semantic_env.py) | `SemanticUIEnv`: `mode_a` ve `snapshot_branch` için FastAPI `TestClient` tabanlı bellek içi UI ortamı. |
| [`playwright_env.py`](playwright_env.py) | `PlaywrightUIEnv`: `mode_b` için Chromium tarayıcı + `[data-semantic-id]` SDO otomasyonu. |
| [`server.py`](server.py) | Bağımsız FastAPI sunucusu (`/bandit/telemetry`, `/bandit/decision`, `/bandit/session/settle`, `/harness/state/{visit_id}`). |
| [`logger.py`](logger.py) | `JsonlTrajectoryLogger` (`turns.jsonl`, `sessions.jsonl`, `bandit_state.json`, `manifest.json`). |
| [`run_experiment.py`](run_experiment.py) | Ana CLI çalıştırıcısı (`snapshot_branch`, `mode_a`, `mode_b`). |
| [`analyze_harness.py`](analyze_harness.py) | `report.json` üreticisi (`per_arm`, `IPS` / `DR`, iki yönlü ANOVA, $R_1$). |

### 7.2 10 Bandit Kolu ve Zorunlu Terimler

| Kol ID (`arm_id`) | Amacı | Korunan Terimler (`PRESERVE_TERMS_BY_ARM`) |
| :--- | :--- | :--- |
| `q_usage_profile` | Şehir içi / uzun yol kullanım profili | `şehir içi`, `uzun yol` |
| `q_second_car` | Evde ikinci araç durumu | `ikinci`, `araç` |
| `q_original_parts` | Orijinal parça hassasiyeti | `orijinal parça` |
| `q_damage_history` | Son yıllardaki hasar kaydı | `hasar kaydı` |
| `q_replacement_car` | İkame araç ihtiyacı | `ikame araç`, `alternatif` |
| `q_deductible_tolerance` | Muafiyet toleransı | `muafiyet` |
| `q_service_preference` | Yetkili / serbest servis tercihi | `yetkili servis`, `serbest servis` |
| `q_budget_ceiling` | Yıllık prim bütçe tavanı | `bütçe`, `prim` |
| `q_imm_awareness` | İMM limiti farkındalığı | `İMM` |
| `q_null` | Sessiz kal (soru sorma) | — |

### 7.3 CLI Parametreleri (`run_experiment.py`)

| Parametre | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `--mode` | *(zorunlu)* | `snapshot_branch`, `mode_a` veya `mode_b` |
| `--fake` / `--live` | `--fake` | `--fake`: ücretsiz yerel şablonlar; `--live`: gerçek Gemini API |
| `--model` | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` veya `gemini-3.8-flash` |
| `--n-personas` | `10` | Üretilecek müşteri (persona) sayısı |
| `--max-turns` | `8` | Oturum başına azami tur sayısı (`mode_a` / `mode_b`) |
| `--max-proactive-turns` | `3` | Oturum başına azami proaktif soru hakkı |
| `--repeats` | `3` | `snapshot_branch` modunda her persona × kol tekrarı |
| `--seed` | `42` | Tekrarlanabilirlik rastgele tohumu |
| `--out` | *(zorunlu)* | Çıktı klasörü yolu |
| `--resume` | `False` | Yarım kalan koşuya kaldığı yerden devam eder |
| `--headed` | `False` | `mode_b` sırasında Chromium penceresini ekranda gösterir |
| `--max-cost-usd` | `None` | Belirlenen USD sınırına ulaşınca koşuyu durdurur |

---

## 8. Doğrulanmış Pilot Sonuçlarımız

`dataset_snapshot_100` (3.000 dal, \$4.28) ve `dataset_mode_b_50` (50 canlı tarayıcı oturumu, \$0.30) koşularının ayrıntılı değerlendirme raporu için:

* [pilot_datasets_report.md](../results/reports/pilot_datasets_report.md)
