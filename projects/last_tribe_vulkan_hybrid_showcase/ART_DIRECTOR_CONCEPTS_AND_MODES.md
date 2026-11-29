# Krystal Stack × Last Tribe — Art Director Koncepty & Inžinierske Integrácie

**Rola dokumentu:** Preklad umeleckej vízie (*Art Direction*) do exaktných, merateľných inžiniersko-technických direktív, ktoré priamo riadia GLSL ES 3.00 shadery, dynamickú mriežku, paddingy/marginy polygónov, samo-kalibračnú slučku a prediktívne kanály udalostí pri striktnom dodržaní ústavných invariantov (`VITAL_MAX_HP == 6`, `UMA < 0.78`, $\neg\text{Valid} \implies \Delta S = 0$).

---

## 1. Štyri Konceptuálne Herné Módy

### Mód I: `MODE_KRYSTAL_SOVEREIGN_DIORAMA` (*Monolitná Kryptokryštálová Dioráma*)
- **Umelecká vízia:** Každý hex pôsobí ako vybrúsený trojvrstvový minerálny artefakt plávajúci v hlbokom vákuu. Siluety postáv (`Knight`, `Mage`, `Rogue`, `3× NPC`) musia byť jednoznačne čitateľné už v prvom zábere bez prekrývania používateľským rozhraním.
- **Stav integrácie:** `INTEGRATED` (východiskový render WebGL2 arény).
- **Inžinierska direktíva:**
  - *3-vrstvová geometria polygónu (`MULTI_SURFACE_LAYERS`):* Vonkajší zošikmený kamenný podstavec (`1.0×`), vnútorná biomová platňa zmenšená o dynamický `padding` (`1.0 - inner_padding_ratio`) a stredová vodivá runová inlej (`0.36×`).
  - *Materiálový kontrast:* `crevice_ao = 0.82`, `specular = 0.90`, `roughness = 0.22` s oddelenou Fresnel rázovou žiarou (`u_sssGlow`) pre čitateľnosť hrán pri `60 FPS`.
  - *Bezkolízne osadenie jednotiek:* `combatScale = 1.85×`, 4 rozostúpené sub-sloty na hex + kamera kalibrovaná na `lookAt [0, -0.85, 0]`, čím enemy triáda (`m5_s0`) nekoliduje so spodným HUD barom.

### Mód II: `MODE_PREDICTIVE_ECHOSPHERE` (*Kinetický Koridor Predikčných Stôp*)
- **Umelecká vízia:** Aréna nie je statická šachovnica — každý pohyb hráča, výstrel mortáru aj zámer NPC zanecháva na povrchu svetelné geomantické stopy a vopred vykresľuje „tieňovú budúcnosť“ budúcich kolízií a vznikajúcich taktických koridorov.
- **Stav integrácie:** `INTEGRATED` (`PredictiveEventChannel` + `/api/showcase/predictive_channel` + živé WebGL2 trajektórie).
- **Inžinierska direktíva:**
  - *Symetrický prediktívny kanál:* Hráčove akcie (`MORTAR_VOLLEY`, `CARD_ATTACK`, `CHESS_MOVE`) emitujú `PLAYER_EVENT_TRACE` (tyrkysová/limetková línia + otlačok stopy `eventFootprints` na prechádzaných hexoch); identický analóg pre NPC (`NPC_FLANK`, `NPC_SWARM`) emituje `NPC_AMBUSH_CORRIDOR` (jantárovo-karmínové oblúky predikujúce 3–4 budúce kroky).
  - *Emergentné segmenty mapy:* Predikcia automaticky vykryštalizuje špecializované zóny (`RUNIC_LEY_CONDUIT`, `CRYO_FROST_CORRIDOR`, `BLIGHT_NEXUS_RING`, `AMBUSH_FLANK_CONDUIT`, `SOVEREIGN_CITADEL_SHRINE`) s modifikátorom elektrického odporu $\Delta R \in [-0.35, +0.25]\ \Omega$.

### Mód III: `MODE_MINECRAFT_MATTER_GENESIS` (*Procesuálna Biomová Hmotnostná Akrecia*)
- **Umelecká vízia:** Svet organicky rastie podľa toho, aký sofistikovaný je boj a koľko prvkov sa na bojisku stretáva. Nové kontinenty sa nevysypú naraz ako náhodný šum, ale pomaly sa vynárajú z hlbiny ako súvislé biomové bloky rozdelené na 7-hexové chunky a vítajú spojencov či súperov z okrajových sektorov.
- **Stav integrácie:** `INTEGRATED` (`ProceduralSceneCompositor.expand_minecraft_biome_chunks` + `easeOutBack` shader animácie).
- **Inžinierska direktíva:**
  - *Súvislé biomové pole:* Harmonický priestorový generátor $\sin(0.42 q) + \cos(0.42 r)$ spája susedné bunky do súvislých biomových ostrovov (`GLACIER`, `LUSH_FOREST`, `DESERT`, `TOXIC_SWAMP`, `BARRENS`) a pripája súradnice priamo cez vektor suseda (`t.x + dx, t.z + dz`).
  - *Animačný prechod hmoty:* Každý nový hex začína pri `spawnAnim = 0.01`, stúpa z `y - 2.2 m` krivkou `easeOutBack`, plynule prechádza z ionizačnej tyrkysovej žiary do farby biomu a odpaľuje rázový prstenec plus zbiehajúce sa úlomky (`shards`).
  - *Auto-expanzia kamery:* `ModularDisplaySystem` priebežne prepočítava hustotu susedov ($0..6$) a proporcionálne upravuje `margin_m`, `padding_ratio` a `camera_auto_zoom`.

### Mód IV: `MODE_CHALLENGE_ASCENSION_BOSS` (*Biomorfická Ascenzia & Boss Aréna*)
- **Umelecká vízia:** Vysokohustotný taktický súboj s kolosálnym strážcom (`crystal_dragon_sanctuary.obj` / `cybernetic_titan_mech.obj`), výrazným kontrastom temného čadiča a rozžeravených kráterov pod prísnou samo-kalibráciou, aby sa pri vysokom počte trojuholníkov nikdy nestratila čitateľnosť.
- **Stav integrácie:** `PHASED_INTEGRATION` (dostupná direktíva v `ART_DIRECTOR_MODE_DIRECTIVES`, prepínateľná v `WebGL2` UI `#sel-art-mode`).
- **Inžinierska direktíva:**
  - *Kalibrovaná mriežka:* `combat_scale = 2.05×`, `base_margin = 0.20`, `base_padding = 0.11`, zvýšené `crevice_ao = 0.90` a temné pozadie `glStyle = 1`.
  - *Monotónna ochrana snímkovej frekvencie (`SelfImprovingCalibrationModule`):* Ak `observed_frame_ms` prekročí `1.35×` rozpočtu snímky, kalibrátor automaticky zníži mierku alebo horizont predikcie a pri regresii Brier/ECE vykoná rollback (`delta_s = 0`).

### Mód V: `MODE_DOTA_BIRDS_EYE_DIORAMA` (*Dota 2 Vtáčia Perspektíva & Dôkladné Biomy*)
- **Umelecká vízia:** Každý jednotlivý hex má hĺbku a hustotu miniatúrnej Dota 2 arény z vtáčej perspektívy — stromy a kryštálové obelisky na vyvýšených rímsach, toxické totemy v bažinách, lávové bašty a runové oltáre pri rieke, pričom mierka a úzky teleobjektív udržujú ostrú čitateľnosť hrdinu, spojenca aj 3+ neutrálnych/nepriateľských NPC naraz.
- **Stav integrácie:** `INTEGRATED` (`Dota 2 Camera Preset` + rozšírená kapacita jedného hexu `2.15×` + detailné biomové kulisy).
- **Inžinierska direktíva:**
  - *Špecifikácia kamery a zoomu (Source-style MOBA Bird's-Eye):* Uhol sklonu `pitch = 1.04 rad (~60°)`, úzky zorný uhol `fov = 0.56 rad (~32°)` proti perspektívnemu skresleniu hrán, `yaw = 0.08 rad`, automatický zoom `>= 1.32` podľa rozlohy expandovaných chunkov.
  - *Zvýšená kapacita jedného hexu (`6 sub-slotov`):* `[Hero, Ally, NPC_1, NPC_2, NPC_3, Biome_Prop_Shrine]` pri mierke `2.15×` a `padding >= 0.08` zabezpečuje nulové prekrytie stromov/totemov s bojovými postavami.

### Mód VI: `MODE_SIMS3_LIVING_SOCIAL_MATRICES` (*Kombinatorika Uzlov + Matice Potrieb & LLM Dialógy*)
- **Umelecká vízia:** Jednotky nie sú len anonymné figúrky — každá postava má svoju vnútornú maticu potrieb (`Energy`, `Social`, `Purpose`, `Comfort`), osobnostné črty a vzťahový graf voči súperom aj spojencom, zatiaľ čo taktické prechody medzi povrchmi spúšťajú algebru kombinatorických operácií (`14 400` kombinácií uzlov) a dialógy poháňané cez LLM.
- **Stav integrácie:** `INTEGRATED` (`TransitionCombinatoricsEngine` + `Sims3SocialMatrixAndLLMSubsystem` + `/api/showcase/combinatorics_transition` & `/api/showcase/sims_llm_dialogue`).
- **Inžinierska direktíva:**
  - *Matematická kombinatorika prechodov:* 120 stavov uzla ($5\text{ biomov} \times 4\text{ architekty} \times 6\text{ hazard/node stavov}$) vytvára deterministické operácie (`OP_CRYO_SLIDE_CHAIN`, `OP_CLIFF_VANTAGE_SURGE`, `OP_OHM_SUPERCONDUCT_ARC`, `OP_GROVE_SYMBIOSIS_REGEN`).
  - *Sociálna matica & LLM dialóg:* Interakcie upravujú afinitu $[-100, +100]$ a potreby $[0, 100]$, následne generujú kontextovú repliku cez `KrystalLLMGateway` (s transparentným označením offline šablóny pri nedostupnom lokálnom LLM serveri).

---

## 2. Tabuľka Inžinierskych Direktív (Art -> Kód)

| Art Direkcia | Inžiniersky Parameter | Zdroj v Kóde | Invariant / Strážca |
| :--- | :--- | :--- | :--- |
| Čitateľnosť 3 NPC na jednom poli | `COMBAT_SECTOR_SLOTS` + `scale >= 1.85×` | `procedural_scene_compositor.py` | Žiadne prekrytie obalov slotov |
| Vzdušnosť hustých zhlukov | `margin_m = base + nb_count * 0.032` | `ModularDisplaySystem` | `base_margin <= 0.65` |
| Oddelenie skosenia a hernej platne | `inner_deck = 1.0 - (pad + nb/6 * 0.045)` | `krystal_stack_webgl2_arena.html` | `base_padding <= 0.35` |
| Stopy akcií a predikcia NPC | `trail_nodes` + `emergent_segment` | `PredictiveEventChannel` | `UMA < 0.78`, `horizon in [1..6]` |
| Samoprispôsobenie obtiažnosti/škály | `candidate_ece <= prev_ece + 0.05` | `SelfImprovingCalibrationModule` | `delta_s = 0` pri regresii |
| Integrita postáv a života | `vital_max_hp == 6` | `krystal_kernel.constants` | Zákaz holých `assert` príkazov |
