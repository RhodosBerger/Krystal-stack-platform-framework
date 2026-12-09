# AI Studio Exact Visual Replication Prompts & UI Contract (`Krystal Engine V2`)

> **Účel:** Tento dokument presne a bez nejednoznačností definuje kompletnú vizuálnu, farebnú, geometrickú, ovládaciu a štatisticko-projekčnú špecifikáciu pre **Google AI Studio**, aby dokázalo jednorazovo vygenerovať totožný ergonomický vizuál a interakciu s hrou **Krystal Stack × Poslední Kmen (`krystal_engine_v2.html`)**.

---

## 1. Presná Vizuálna & Ergonomická Špecifikácia (100% Deterministické Hodnoty)

1. **Paleta & Hĺbka (`Techno-Mythic Noir` + Sklenený Ergonomický HUD):**
   - **Pozadie scény:** `#080d1a` (hlboký vesmírny nočný gradient), exponenciálna hmla `THREE.FogExp2(0x0b0e14, 0.014)`.
   - **Panely (`backdrop-filter: blur(12px)`):** `rgba(11, 16, 30, 0.86)`, tenký okraj `1px solid rgba(148, 163, 184, 0.24)`, jemný vnútorný lesk (`box-shadow: inset 0 1px 0 rgba(255,255,255,0.08), 0 12px 32px rgba(0,0,0,0.62)`).
   - **Elementálne & Stavové Akcenty:**
     - **Cryo / Hrdina (`CRYO`):** `#38bdf8`
     - **Svätyňa / Parley / Fáza (`PHASE_LIGHTNING`):** `#2dd4bf`
     - **Lumen-8 / Zlatá Karta / Mortár (`KRYSTAL_RUNE`):** `#fbbf24`
     - **Hrozba / Oheň / Smrteľné označenie (`MORTAR_FIRE`):** `#fb7185`
2. **Kamera & Priestorové Rozloženie (Zero-Clip 1280×720+ Viewport):**
   - `PerspectiveCamera(fov=35..40, near=0.5, far=260)`, izometricko-taktický sklon z `y=15..18`, vzdialenosť `z=20..24`.
   - **Horná lišta:** Ľavý unit-card Hrdinu (`6` azúrových `VITAL_MAX_HP` segmentov), stredné stavové pilulky (`UMA < 0.78`, Cyklus `Lumen-8`, Fáza `PEACEFUL_FIRST`), pravý unit-card Boss/Cieľa (`6` ružových segmentov).
   - **Ľavý stĺpec (`230px`):** Live Adaptívny Zoznam Hrozieb s farebným odznakom zo štatistického modelu (`P(hit)`, očakávané DMG, dosah) + **Plánovač Sekvencií Kôl (`Action Sequence Planner`)**.
   - **Pravý stĺpec (`242px`):** VATS 6-zónové mierenie + Elementálny Selektor (`CRYO / PHASE_LIGHTNING / MORTAR_FIRE / KRYSTAL_RUNE`) + Aliancia & Zaklínačský Kontrakt.
   - **Spodný ergonomický oblúkový dock:** 8 taktických zakrivených kariet (každá s krištáľom many vľavo hore, miniatúrnym SVG umením, gemom vzácnosti, zlatou stuhou názvu, ATK/DEF drahokamami dole) + kompaktné taktické prepínače (`Mortár`, `Plošný AoE`, `Spustiť Projekciu`).

---

## 2. Ovládanie & Mechanické Zákony (Záväzný Kontrakt)

- **Myš = Iba prístup k postave, pohyb & označenie cieľa:** Kliknutie myšou na hex mapy pohybuje postavou po najkratšej ceste alebo označuje nepriateľa (`selectedEnemyId`) pre štatistické vyhodnotenie. **Myš NIKDY priamo nespúšťa útok.**
- **Karty = Jediný spôsob útoku & 8 variácií s vlastnou Mortal-Kombat kontaktnou animáciou:** Všetky ťahy sa volia cez **8 kariet** pokrývajúcich kompletné variácie (vrátane automatického výberu najbližšieho cieľa pri nezaškrtnutom cieli a kontaktnej MK choreografie postavy pri zásahu/staggeri druhej postavy):
  1. `Mrázový Oštep` (`cryo_spear`: Diaľkový projektil + spomalenie cieľa / uzla)
  2. `Kruhová Smršť` (`ice_meteor`: AoE plošný dopad + prelom bariéry)
  3. `Dúhová Baráž` (`mortar_salvo`: Balistický oblúk + AoE kráter)
  4. `Fázový Štít` (`prism_guard`: Ochranná bublina `+2 HP, max 6` proti útoku aj pascám)
  5. `Bleskový Vírový Rez` (`whirlwind`: Plošný 360° melee úder & čistenie sektoru)
  6. `Rúnová Pečať` (`algebraic_pulse`: Reťazový výboj naprieč prvkami / prepínanie puzzle zámkov)
  7. `Tieňový Výpad` (`beacon_trap`: Taktický presun o 3 hexy + zanechanie relé nástrahy)
  8. `Rezolithový Aegis` (`ext_theory`: Kombo finálový lúč + harmonizácia & liečenie)
- **Viac-kolové plánovanie & Projekcia:** Hráč vykliká ľubovoľný sled kariet dopredu do fronty (`1..8` kôl), skontroluje adaptívne štatistické značky nad nepriateľmi a klikne **▶ Spustiť Projekciu** — systém následne plynulo prehrá všetky naplánované kolá ako vizuálnu a štatistickú sekvenciu.

---

## 3. Master Copy-Paste Prompt pre Google AI Studio (App / Code Builder)

```markdown
Build a complete single-file React + Three.js interactive 3D tactical hex-grid game UI replicating the exact aesthetic, depth, and mechanics of **Krystal Engine V2 ("Techno-Mythic Noir")**:

1. **VISUAL & ERGONOMIC STYLE (PIXEL-EXACT):**
   - Deep obsidian backdrop `#080d1a` with Three.js exponential fog `#0b0e14` (`0.014`), tri-tone Hemisphere + key sun + rim RimLight lighting for strong silhouette depth and soft grounded shadows.
   - Glassmorphic HUD panels: `background: rgba(11,16,30,0.86); backdrop-filter: blur(12px); border: 1px solid rgba(148,163,184,0.24); box-shadow: inset 0 1px 0 rgba(255,255,255,0.08), 0 12px 32px rgba(0,0,0,0.62)`.
   - Palette tokens: Hero/Cryo `#38bdf8`, Sanctuary/Phase `#2dd4bf`, Lumen Gold/Krystal `#fbbf24`, Threat/Mortar Fire `#fb7185`.
   - Camera: elevated isometric tactical perspective (`fov: 38`, OrbitControls damped).

2. **STRICT CONTROL LAW (NON-NEGOTIABLE):**
   - Clicking/tapping the 3D hex canvas with the MOUSE ONLY moves/accesses the Hero across walkable hexes OR marks/selects an enemy (`selectedEnemyId`). Raw mouse clicks MUST NEVER trigger combat damage.
   - ALL combat actions & tactical moves are triggered EXCLUSIVELY from the bottom **8-Card Curved Fan Deck** (mana gem top-left, SVG emblem, rarity jewel, gold ribbon, ATK/DEF bottom gems).

3. **8 CARDS COVERING ALL VARIATIONS + UNIQUE 3D & HUD ANIMATIONS:**
   - Every card plays BOTH a unique CSS card keyframes burst AND a distinct 3D WebGL animation on target:
     1) Cryo Spear (ranged cyan shard trajectory),
     2) Ice Meteor (falling sky meteor + radial AoE ring),
     3) Mortar Salvo (high parabolic artillery arc + AoE crater splash),
     4) Prism Guard (+2 HP Ward strictly clamped at VITAL_MAX_HP = 6 + emerald dome),
     5) Whirlwind Cleave (hero spin + double concentric slash shockwave),
     6) Algebraic Impulse (multi-target geodesic chain lightning governed by 4x4 elemental matrix),
     7) Relay Step & Beacon Trap (amber rune pillar drop + tactical AoE aura),
     8) Krystal Aegis Finisher (dual cyan-gold orbital beams).

4. **ELEMENT SELECTORS, ALGEBRAIC AFFINITY & ADAPTIVE MULTI-ROUND ACTION PLANNER:**
   - Include a 4-way **Element Selector pill bar** (`CRYO`, `PHASE_LIGHTNING`, `MORTAR_FIRE`, `KRYSTAL_RUNE`) coupled to a 4x4 algebraic affinity multiplier matrix.
   - Include an **Action Sequence Planner Dock**: compute & visually draw adaptive statistical rings under enemies (`Out-of-Range Grey`, `In-Reach Cyan`, `Weakness Gold`, `Lethal Crimson` + live `P(hit)%` & expected DMG), allow clicking `+ Queue Card Step` across 1..8 future rounds, and a `▶ Play Projection` button that animates all queued card actions sequentially without further user input.
   - Enforce constitutional HUD readouts: `VITAL_MAX_HP == 6` pips max and `UMA < 0.78`.
```

---

## 4. Prompt pre AI Image / Concept Art Generátor (Nano Banana / Imagen / AI Studio Media)

```text
Isometric 3D cyberpunk-fantasy tactical hex-grid video game screenshot, "Techno-Mythic Noir" aesthetic, dark obsidian backdrop #080d1a, glowing cyan cryo-crystal spires #38bdf8, warm amber Lumen-8 beacon pillars #fbbf24, parabolic lime-amber mortar arc with shockwave ring hitting hex grid tiles, floating emerald ward dome over central knight hero, curved glassmorphic bottom fan of 8 ornate collectible action cards with glowing mana crystals and elemental selector badges, translucent tactical sequence planner timeline HUD on left, ultra-crisp AAA stylized PBR lighting, high depth contrast, zero cluttered text walls.
```
