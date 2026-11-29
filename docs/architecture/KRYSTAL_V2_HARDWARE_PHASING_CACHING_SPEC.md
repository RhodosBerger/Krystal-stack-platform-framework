# Krystal Engine V2 — Osnova Architektúry, Hardvérových Nárokov, Fázovania, Kešovania a Brzdy Generovania Plôch

> **Epistemická trieda dokumentu:** Kompilácia overených lokálnych rozmerov `.glb` aktov (`CODE-PRESENT` / `LOCAL-MEASURED`) a architektonickej špecifikácie (`DESIGN-ENVELOPE`) s prísnou separáciou neoverených cieľov od nameraných hodnôt v Krystal-Stack.
> **Ústavné invarianty:** `VITAL_MAX_HP == 6`, `UMA_UTILIZATION < 0.78`, `total_bare_asserts == 0`, `ΔS = 0` pri neplatnom rozšírení sektoru.

---

## I. Osnova Architektonických Systémov V2 (Tatry · Podolie · Dunaj)

1. **Makro-svet v chunkoch (61 Makro-blokov / 427 Hexov)**
   - **Sektor 1 (`m0–m8`, 63 hexov):** Kráľovská os, Západná Bašta (`m3_s0`), Východný Labyrint a meandrujúce koryto Dunaja (`dunajCenter = 4.6 + sin(...)`).
   - **Sektor 2 (`m9–m18`, spolu 133 hexov):** Údolia s mlákami (`elev = -0.36..-0.44`), Púštne duny a Južné osady.
   - **Sektor 3 (`m19–m36`, spolu 259 hexov):** Tatranské úpätia (Ore crafting), Horský labyrint priesmykov a Lesy Víl & Mágov.
   - **Sektor 4 (`m37–m60`, spolu 427 hexov):** Vonkajšie Podolie, Zlaté pokladnice za Dunajom a pohraničné citadely.
2. **Prieskumný Orol-Spektátor (`krystal_spectral_eagle.glb`, členené krídla `EagleWingL`/`EagleWingR`)**
   - Obmedzené HP (`3/3`), vlajkový pasívny bonus (`+1 DMG` kým žije), trajektórie predzobrazujúce chunky popri osi pohybu hrdinu (`revealChunksNearWorldPos`), mimikry low-poly krídla.
3. **Oddelený Interiérový Render (`interiorScene` `[I]`) & NPC v budovách**
   - Vlastná izolovaná `THREE.Scene` (`interiorScene`, `7 draw calls`, `1 184 tris`, `46 FPS` pred pridaním interiérových NPC) bez prelínania vonkajšieho terénu: 3-poschodový prierez hradu (`CASTLE_KEEPS`) aj 2-poschodové dielne (`APOTHECARY_IDS`, `SMITHY_IDS`) s oranžovými prekážkami (`[J]`), Assassin lezením (`[C]`), modrými checkpointmi a interaktívnymi NPC postavami priamo v miestnostiach.
4. **LLM / Symbolická Analýza Taktík & Živé Bubliny Spojencov (`#bubble-layer`)**
   - 2D projekcia symbolických taktických indícií nad nepriateľmi (`⚔️↗ Skokový Sek`, `🔥↺ Brúsi čepeľ`) a klikateľné pokriky/myšlienky spojencov (`🔥⚔️ Brús! [F]`, `🦅🔭 Tatry [R]`, `⛈️⚡ Búrka [K]`).
5. **Počasie, Búrky, Povrchy, Crafting & Questy Posledného Kmeňa**
   - Štyri stupne počasia (`☀️ Jasno`, `🌫️ Tatranská Hmla`, `🌧️ Lejak`, `⛈️ Búrka & Blesky` s pulzným `PointLight` a 3D bleskom).
   - Portované questy `ARCH-01`, `ARCH-03`, `ARCH-04` z *Posledného Kmeňa*, truhlice (`krystal_treasure_chest.glb`), relikvie (`krystal_loot_relic.glb`), lesné víly (`krystal_fairy_wisp.glb`) a podtatranský crafting (`[K]`).

---

## II. Komplexná Analýza Hardvérových Nárokov pri Väčšom Počte Interakcií

### 1. Nameraná geometria a pamäťová stopa `.glb` aktov (`krystal_web_hub/godot_assets/`)

| Kategória aktov | Súbory na disku | Nameraná veľkosť / Geometria (`trimesh` / GLB) | Stratégia GPU vykresľovania |
| :--- | :--- | :--- | :--- |
| **Postavy (Rigged CC0)** | `Knight.glb`, `Barbarian.glb`, `Mage.glb`, `Rogue_Hooded.glb`, `Skeleton_Warrior.glb`, `Skeleton_Mage.glb` | 3.59–4.86 MB/postavu; **35 735 trojuholníkov spolu** (`4 588` až `6 952` tris/postavu) | 1× načítanie bez `SkinnedMesh` duplikácie; zdieľané kostrové vertex buffery |
| **Statická architektúra & Terén** | `krystal_bastion_castle.glb`, `krystal_shop_*`, `krystal_array_staircase.glb`, `krystal_hex_column.glb`, `krystal_windmill_farm.glb`, `krystal_watchtower.glb` | `5 004 B` – `118 304 B` | **`THREE.InstancedMesh` batching** (`427` hexov = `1` draw call; hrady = ~4 draw calls) |
| **Biómy & Poklady (Blender 5.2)** | `krystal_alpine_mountain.glb`, `krystal_pine_forest.glb`, `krystal_treasure_chest.glb`, `krystal_loot_relic.glb`, `krystal_fairy_wisp.glb`, `krystal_spectral_eagle.glb` | `18 348 B` – `54 892 B` | **`THREE.InstancedMesh` batching** (Overworld celkom **`125` draw calls**, `115 528` tris, `31–34 FPS` v `1280x800` Chromium) |

### 2. Úzke miesta pri raste interakcií (>100 aktívnych objektov) a ich riešenie

1. **Draw-Call Saturácia CPU→WebGL2 (HLAVNÉ ÚZKE MIESTO):**
   - *Naivné klonovanie (`.scene.clone()`):* nebatched `427` hexov + ~`34` lesov × 3 + hory + budovy by prekročilo **>600 draw calls** → prepad pod 20 FPS na integrovaných GPU / softvérovom WebGL.
   - *Riešenie v V2 (`buildInstancedBatch` + `PREDEFINED_REGIONS`):* Zlúčenie identických meshou cez `THREE.InstancedMesh` a `PREDEFINED_REGIONS` draw budget (`125–160 DC`) drží celý Overworld na **`125` draw calls** a oddelený interiér (`interiorScene`) na **`7` draw calls** (`46 FPS`).
2. **Fillrate & Shadow Map Tieňovanie (VRAM / UMA Bandwidth):**
   - Pri `window.devicePixelRatio > 1.5` (Retina/HiDPI) 427 hexov + `PCFSoftShadowMap` s 2048px tieňovou mapou zdvojnásobuje zaťaženie pixel shaderov.
   - *Riešenie v V2:* `pixelRatio` zamknutý na **`<= 1.0`** pre `30+ FPS` na bežnom hardvéri; `instMesh.castShadow = false` na základných hexoch + `THREE.PCFShadowMap` (`1024×1024`) s frustum orezaným na `±40` jednotiek.
3. **DOM Reflow & Raycasting Latencia:**
   - Raycasting nad `427` hexami pri každom `pointermove` a aktualizácia `#bubble-layer` 60× za sekundu môžu spôsobiť mikro-zadrhnutie hlavného vlákna JS.
   - *Riešenie v V2 (Fázovanie):* Sledovanie snímkovej parity (`framePhase`) — projekcia DOM bublín beží v nepárnych/zriedkavých fázach (`~20 Hz` namiesto `60 Hz`, max `2` aktívne bubliny v Overworld, `0` v `interiorScene`), zatiaľ čo vykresľovanie 3D kostier a plynulá kamera bežia na plných `30–60 Hz`.

---

## III. Stratégia Fázovania, Kešovania a Brzdy Expanzie Plôch (`P3`, `P5`, `P8`)

### 1. Kešovanie zdrojov (`Resource Caching`)
- **`glbPromiseCache` (Asset Map Cache):** Každý `.glb` súbor je HTTP-stiahnutý a parsovaný cez `GLTFLoader` **maximálne raz** za reláciu; všetky ďalšie volania vracajú tú istú cached Promise referenciu (nulové redundantné alokácie textúr/geometrií).
- **`InstanceMatrix` in-place mutácia:** Zmeny osnov labyrintov (`[L]`), počasia (`[V]`) a hmlou odkrytých chunkov (`revealChunksNearWorldPos`) nealokujú nové GPU buffery — menia iba farbu inštancie (`setColorAt` s pre-bound `instanceColor` pred `scene.add`) alebo maticu (`setMatrixAt`) s `needsUpdate = true`.

### 2. Fázový Multiplexing (`Chronometric Shadow Multiplexing`)
- **Fáza A (Render Scanout, každý frame):** `mixers.update()`, kamera, plynulý pohyb jednotiek, mávanie krídiel Orla a časticové efekty iskier/dažďa.
- **Fáza B (Taktický DOM & Bubliny, fázovo každý 3. frame / ~20 Hz):** Projekcia 3D→2D pozícií pre `#bubble-layer` a prepis textu bublín len pri zmene stavu (`el.dataset.txt !== cue.txt`), čím sa eliminujú zbytočné DOM mutácie počas snímky.

### 3. Mechanizmus Brzdy Generovania Plôch (`Expansion Brake`)
Aby mapa nerástla nekontrolovane cez rámec rozpočtu GPU a zachovala sa herná progresia:
- **Vzorec kapacity plôch pre bióm/sektor $S$:**
  $$\text{MaxPovolenéHexy}(S) = \begin{cases} 63 & S = 1 \text{ (Sektor 1)} \\ 133 & S = 2 \text{ (po Quest 1)} \\ 259 & S = 3 \text{ (po Quest 2)} \\ 427 & S = 4 \text{ (po Quest 3)} \end{cases}$$
- **Brzda (`BRZDA_AKTÍVNA`):** Pokiaľ `revealedHexes >= MaxPovolenéHexy(S)` a aktívny cieľ biómu (`QUESTS[S-1].done === false`) ešte nie je splnený, motor **zablokuje generovanie/otváranie ďalších vonkajších sektorov**, upozorní hráča v HUD (`🔒 Brzda plôch: 63/63 hexov · Splň Q1!`) a vynúti dokončenie lokálneho questu skôr, než uvoľní ďalší blok mapy.
