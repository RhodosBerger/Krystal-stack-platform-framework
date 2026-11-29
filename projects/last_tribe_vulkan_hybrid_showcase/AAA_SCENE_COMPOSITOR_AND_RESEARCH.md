# Deep Research: Procedurálny Render, AAA Kompozítor Scén, Brainstorming & Hierarchické Prompty (`H0–H3`)

**Cieľ:** Identifikovať presné technické rozdiely medzi našou súčasnou WebGL2 prototypovou zostavou a finálnym trhovým AAA štandardom taktických arén, vytvoriť adaptívnu hierarchiu promptov (`H0..H3`) pre **Kompozítor Scén** a zmapovať diverzitu 3D polygónov plus procedurálne algoritmy rozširovania mapy s nástrahami.

---

## 1. Deep Research `Diff`: Súčasná Zostava vs. Finálna AAA Verzia *(Parametre Vykresľovania)*

| Parameter scény | Súčasná WebGL2 zostava (`v4-mvp`) | Finálna verzia (Trhový štandard taktickej arény) | Dopad na hráča & GPU rozpočet |
| :--- | :--- | :--- | :--- |
| **Rozmanitosť polygónov dosky** | 1 jednotný šesťuholníkový hranol (`hexMesh`) pre všetky polia | **4+ procedurálne archetypy:** Skosený hex, Stupňovitý útes (`CliffTerrace`), Konkávny kráter (`CraterBasin`), Vyvýšený monolit (`MonolithPlinth`) | Okamžitá čitateľnosť terénu a taktickej výšky bez čítania textových tooltipov |
| **Osvetlenie & Hĺbka hrán** | 1 nesieňované smerové svetlo + základný Fresnel | **Dual-tone obloha/zem ambient + štrbinová oklúzia hrán (`Crevice AO`) + sekundárne odrazené svetlo (`Rim Fill`)** | Zruší „plochý plastový“ vzhľad, oddelí jednotlivé bloky pri zachovaní `< 4 ms` GPU |
| **Nástrahy & Interaktívne polia** | Statické biómy (`R Ω`), len vizuálne efekty útoku | **5 aktívnych nástrah s vlastnou 3D geometriou:** `LAVA_FISSURE`, `THORN_SNARE`, `CRYO_ICE_MIRROR`, `VOID_PORTAL_RIFT`, `RUNE_ANVIL_BUFF` | Každý krok po mape nesie riziko alebo odmenu, čo mení trasu mortáru aj pohybu |
| **Rozširovanie mapy** | 3 pevne zakódované expanzné ostrovy (`m9..m11`) | **Deterministický algoritmus obvodovej hranice (*Frontier Ring*):** generuje nové ostrovné prstence s nástrahami a biómami v reálnom čase | Neobmedzená znovuhrateľnosť benchmarku pri konštantnom frametime |
| **Kompozítor scén & Cache** | Priame kreslenie bez predkešovania hierarchie vrstiev | **Pre-Cached Protocol (`H0..H3`):** deterministický hash zostavy (Mesh LOD + Shader Tier + Pass Budget) rešpektujúci `UMA < 0.78` | Nulové zasekávanie pri načítaní nových prstencov mapy |

---

## 2. Hierarchické Prompty Kompozítora Scén (`H0 → H3`)
Tieto štruktúrované prompty priamo zachytávajú parametre scény a adaptívne generujú prekešované protokoly v `procedural_scene_compositor.py`:

```yaml
H0_WORLD_SEED_AND_MARKET_TARGET:
  prompt: >
    Urči trhový cieľ renderu (`MARKET_ESPORTS_120HZ`, `MARKET_AAA_CINEMATIC`,
    `MARKET_HANDHELD_60HZ`, `MARKET_DARK_DUNGEON`, `MARKET_LOW_SPEC_WEB`),
    uzamkni rozpočet snímky (`8.33 ms` / `16.66 ms`) a invarianty `VITAL_MAX_HP==6`, `UMA<0.78`.

H1_POLYGON_DIVERSITY_AND_MESH_CACHE:
  prompt: >
    Na základe `poly_tier` z H0 vygeneruj do prekešovanej VAO banky 4 rozdielne 3D siluety hexov
    (`BEVELED_HEX`, `CLIFF_TERRACE`, `CRATER_BASIN`, `MONOLITH_PLINTH`) s deterministickým seedom.

H2_LIGHTING_AO_AND_ATMOS_PROTOCOL:
  prompt: >
    Kompiluj GLSL fragment shader s parametrami: `crevice_ao_strength`, `sky_ground_hemisphere`,
    `rim_bloom`, `roughness`, `specular`, `sss_glow`, pričom prispôsob intenzitu podľa trhového presetu.

H3_PROCEDURAL_FRONTIER_AND_HAZARDS:
  prompt: >
    Pri príchode na okraj alebo každé 2 kolá vyhodnoť voľné obvodové súradnice `(q, r)`,
    vypočítaj skóre prístupnosti a umiestni špecializovanú nástrahu (`LAVA_FISSURE`, `THORN_SNARE`,
    `CRYO_ICE_MIRROR`, `VOID_PORTAL_RIFT`, `RUNE_ANVIL_BUFF`) s vlastným 3D signálnym prvkom.
```

---

## 3. Brainstorming Session: Ako Vykresliť Prvky na Scénach Podľa Protokolu

1. **Prečo vyzerajú obyčajné hexové hry lacno a ako to vyriešiť jedným shaderom?**
   * *Diagnóza:* Ostré pravidelné šesťuholníky pôsobia ako tabuľka v Exceli.
   * *Riešenie v Kompozítore:* Spojiť **striedanie výšky (`stepped cliff elevation`)**, **konkávne krátery pre tekuté/ohnivé nástrahy (`CRATER_BASIN`)** a **vertex-color / shaderovú štrbinovú oklúziu** na spodnom skosení (`y < 0.0`).
2. **Ako vizuálne odlíšiť 5 nástrah bez zahltenia HUD textom?**
   * *Lávová Trhlina (`LAVA_FISSURE`):* Konkávny tmavý kráter s pulzujúcou oranžovo-červenou žiarou vnútri kotliny.
   * *Tŕňová Pasca (`THORN_SNARE`):* Asymetrický zhluk 3D ihlanových ostňov naklonených do stredu hexu.
   * *Ľadové Zrkadlo (`CRYO_ICE_MIRROR`):* Ultrahladký lesklý mnohosten (`roughness = 0.08`, vysoký Fresnel) s posunom hrdinu o +1 hex.
   * *Portálová Trhlina (`VOID_PORTAL_RIFT`):* Dvojitý naklonený levitujúci prstenec v purpurovej farbe.
   * *Runová Kováčňa (`RUNE_ANVIL_BUFF`):* Stupňovitý zlatý monolit liečiaci +1 kryštál zdravia.
3. **Ako zaručiť stabilných 60–120 FPS pri neobmedzenom raste mapy?**
   * *Riešenie:* Prekešovaná VAO geometria v GPU + `UMA < 0.78` strážca + dynamický výber *LOD / Market Preset* v Kompozítore Scén (`max_rendered_tiles` podľa `target_fps`).
