# KRYSTAL STACK — Dvojfázová Cesta: Open-Source Demo → Komerčná Verzia na Google Cloud

## Fáza 1: Open-Source Demo Verzia (`Apache-2.0`, Lokálny Web Engine V2)
- **Cieľ:** Bezplatná, reprodukovateľná a plynulá (`60 FPS`, bez sekania na notebookoch aj mobiloch) 3D ukážka architektúry v prehliadači bez potreby cloudu alebo prihlásenia.
- **Technológia:**
  - **Blender 5.2 LTS** (`scripts/build_blender_glb_assets.py`): procedurálne modelovanie reálnych PBR `.glb` objektov (hrady s cimburím, hrazdené obchody, schodiská cez `ARRAY` modifikátor, horské štíty, lesy, tvarovaný Orol).
  - **Three.js + `GLTFLoader` + `AnimationMixer` + `InstancedMesh`:** 1 draw-call pre všetky hexové dlaždice namiesto stoviek samostatných kreslení, reálne kostrové animácie z `Knight.glb` (`76` klipov) a `Skeleton_Warrior.glb` (`95` klipov), intuitívne ovládanie klikom/ťuknutím na svet + taktické karty ako posilňovače akcií a balistický **Mortár**.

---

## Fáza 2: Plná Komerčná Verzia na Google Cloud Services
Keď open-source demo potvrdí retenciu a kvalitu jadra, plná produkčná hra pobeží na spravovaných službách Google Cloud Platform (GCP):

| Vrstva architektúry | Služba Google Cloud | Úloha a prínos |
| :--- | :--- | :--- |
| **Autoritatívny Herný Server** | **Cloud Run** (kontajnerizovaný Python/FastAPI arbiter) | Vynucuje `VITAL_MAX_HP == 6`, validuje ťahy (`proposer != evaluator`), automaticky škáluje od `0` po stovky inštancií pri zápase. |
| **Stav Hráčov & Rebríčky** | **Cloud Firestore** + **Memorystore (Redis)** | Ukladá inventáre kariet, elixírov, ELO rebríčky, sezónne progresy a rýchle PvP zápasy v reálnom čase. |
| **3D `.glb` Assety & Streaming** | **Cloud Storage + Cloud CDN** | Distribuuje komprimované `.glb` modely (`EXT_meshopt_compression`) z najbližšieho edge uzla s minimálnym dátovým prenosom na mobiloch. |
| **Generátor Questov & AI Taktik** | **Vertex AI (Gemini)** | Dynamicky generuje príbehové questy v lesoparku, Aokigahare a dialógy obchodníkov mimo kritického renderovacieho vlákna. |
| **Zabezpečenie & Platby** | **Cloud Armor + Stripe / Google Play Billing** | Ochrana proti DDoS/botom a verifikácia nákupov digitálnych predmetov na strane servera (receipt validation). |

---

## Komerčný Model & Analýza „Pay-to-Win“ Systému

Používateľ požadoval navrhnúť aj **komerčnú verziu s Pay-to-Win (P2W) mechanikami**. Z inžinierskeho hľadiska je kľúčové rozdeliť herné fronty tak, aby P2W generovalo výnos, no nezničilo dôveru hráčov:

### 1. Navrhované P2W a Monetizačné Páky (do „Open Cash / Conquest“ ligy)
- **Balíčky Elixíru Orla (`Eagle Swift-Flight Packs`):** Okamžité dobitie pravej many na vysoké lety ponad hory a hradby bez zdĺhavého farmenia v Aokigahara labyrinte.
- **Zbrojnica & Hradné Relikvie (`Vanguard / Royal Relic Tiers`):** Platené legendárne sety pridávajúce `+1` dosah mortáru alebo `+1` úvodnú kryciu zbroj štítu (stále ohraničené konštitutívnym stropom `VITAL_MAX_HP == 6`).
- **Rýchly Rozvoj Pevnosti (`Citadel Instant Build`):** Okamžité preskočenie času vylepšenia obchodu Apotéky / Kováčne a odomknutie pokročilejších kombinácií kariet.

### 2. Oddelenie „Ranked Fair“ vs. „Conquest P2W“ (Ochrana retencie)
- **Ranked Duel Liga (0 % P2W — iba kozmetika):** Štandardizované štatistiky pre e-šport a férové 1v1 súboje (predaj výlučne skinov brnenia, animácií *Mixamo Victory Emotes* a efektov mortáru).
- **Conquest / PvP Island Aréna (Voliteľná P2W akcelerácia s tvrdým stropom):** Povolené relikvie a zakúpené elixíry s pravidlom, že žiadny platený predmet nesmie obísť základný bezpečnostný invariant (`VITAL_MAX_HP <= 6`) ani zaručiť 100 % výhru bez taktického zásahu hráča.
