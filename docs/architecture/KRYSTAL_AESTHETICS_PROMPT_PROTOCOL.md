# KRYSTAL STACK — Estetický & Promptový Protokol Vizuálnych Štandardov (v1.0)

Tento dokument formalizuje jednotnú vizuálnu gramatiku, promptové šablóny a renderovacie invarianty pre procedurálnu hexovú arénu **Krystal-Stack Path Game** (v súlade s Design Manuálom a *NanoBanana* globálnym pohľadom mapy).

## 1. Záväzné Vizuálne Invarianty (AAA Design Manual Guardrails)
1. **Nízkošumové povrchy (`Albedo Contrast Separation`):** Podkladové hexy držia tmavú bridlicu/obsidián (`roughness ~0.22–0.45`) bez presýteného farebného šumu, aby siluety postáv (`Rytier`, `Kostlivec`, `Orol`) a zameriavacie prvky (`DOSTREL`, Bézierove siločiary) mali okamžitú čitateľnosť.
2. **Hranicové trasovanie (`Exact K-Hex Boundary Tracing`):** Každý svetový objekt (*Mestská cesta*, *Hory*, *Lesy*, *Obchody*, *Bastionový Hrad*, *Kráľovský Zámok*, *Hexový Labyrint*) musí geometricky trasovať presnú vonkajšiu obvodovú slučku priradeného počtu $K$ šesťuholníkov (`footprint_hex_count == len(footprint_tile_ids)`).
3. **Plynulé stupňovanie terénu (`Array-Modifier Staircases`):** Rozdiely výšky $|\Delta Y| \ge 0.14$ medzi susednými hexami musia byť fyzicky prepojené stupňovaným `Array` schodiskom ($N=6$ stupňov s progresívnou škálou $S_i = 1.0 - 0.045 \cdot i$).
4. **Kontrolovaný jas a prechody zón:** Žiadne prepálené bloom biele fľaky. Medzi **Duelovou plochou**, **PvP bojovou zónou** a **Strategickou zameriavacou plochou** stoja čitateľné prechodové assety (`aether_conduit`, `toxic_totem`, `capacitor_tower`).

## 2. Promptová Architektúra pre Generovanie Biómov a Budov (Prompt Router Matrix)

| Kategória prvku | Povinný promptový token (Style Anchor) | Materiálový & svetelný invariant |
| :--- | :--- | :--- |
| **Mestská cesta (`CITY_ROAD`)** | `paved obsidian flagstones, crisp golden-cyan curbstone, zero vertical wall obstruction` | Nízky profil (`wall_height = 0.12`), polovičná cena kroku (`0.5` hop) |
| **Hory (`MOUNTAIN_RANGE`)** | `sculpted dark basalt crag ridge, faceted slate peaks, rim-lit snow crest` | Výška `0.68`, bariéra preletu `2.35` (vysoká spotreba many orla) |
| **Lesy (`FOREST_GROVE`)** | `stylized multi-tier emerald pine canopy, dark bark trunk, subtle cyan spore shimmer` | Zdroj bylinných ingrediencií pre Elixír preletu |
| **Obchody (`SHOP_*`)** | `low-noise slate plinth, gabled merchant roof, framed portal, warm amber/cyan lantern sign` | Stopa presne `1` hexu, čistá silueta podľa Design Manuálu |
| **Hrady & Zámky (`BASTION_*`, `ROYAL_*`)** | `hex-aligned curtain walls, four corner crenellated watchtowers, central stone keep` | Obvod presne `4` hexov, hradby `1.85–2.85 m` |
| **Hexový Labyrint (`HEX_LABYRINTH`)** | `carved obsidian maze walls along non-passage hex edges, glowing elixir catalyst orbs` | `7` hexov, prelet vyžaduje elixír a manu úmerne výške stien |
| **Atmosféra & Tekutiny** | `continuous DAWN → DAY → DUSK → NIGHT sun rotation + translucent tidal water plane` | Dynamický príliv bez prekrytia vysokých ciest a hradieb |

## 3. Mixamo-Kompatibilný Štandard Výrazových Animácií Postáv
Postavy využívajú deterministický 6-stavový automat synchronizovaný s GPU vrcholovým šejderom (`u_animState`, `u_animPhase`):
- `0 · IDLE_HEROIC_BREATHE` — dýchanie hrudníka a prenášanie váhy
- `1 · WALK_BEZIER_GAIT` — filmová chôdza po Bézierovej krivke s protirotáciou trupu
- `2 · ATTACK_MELEE_CHOP` — náprah, sek a dojazd úderu
- `3 · BLOCK_PARRY_GUARD` — nízky kryt štítom pri reaktívnom Parry
- `4 · HIT_STAGGER_RECOIL` — zaklonenie pri zásahu
- `5 · EMOTE_VICTORY_CHEER` — víťazný zdvih zbrane a vzpriamenie

## 4. Globálny Pohľad Mapy (NanoBanana Koncept)
Po vygenerovaní globálnej vizualizácie bude referencia pripojená priamo vedľa interaktívnej 3D scény v [krystal_stack_webgl2_arena.html](file:///c:/Users/dusan/Documents/GitHub/Krystal-stack-platform-framework/projects/last_tribe_vulkan_hybrid_showcase/web/krystal_stack_webgl2_arena.html) a overená API endpointom `/api/showcase/world_architecture`.
