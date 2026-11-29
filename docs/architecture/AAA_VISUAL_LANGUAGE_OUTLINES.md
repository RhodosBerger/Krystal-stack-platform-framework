# Osnovy Vizuálneho Jazyka pre Procedurálny Kompozítor (`AAA Visual Language`)

**Branch:** `feat/aaa-weighted-md-synthesis`  
**Princíp:** Každý vizuálny prvok na obrazovke musí niesť exaktnú sémantickú informáciu a musí byť plne reprodukovateľný procedurálnym GLSL ES 3.00 / Wavefront generátorom aj bez externých bitmapových textúr.

---

## 1. Sémantická Abeceda Farieb a Odleskov (Color & Material Grammar)

| Vizuálny Signál | Farba / Kanál (`RGB`) | Sémantický Význam v Jadre | GLSL Shader Uniformy |
| :--- | :--- | :--- | :--- |
| **Suverénna Akcia / Vodivosť** | Tyrkysová `#2dd3f1` (`[0.18, 0.83, 0.95]`) | Hráčov hrdina, nízky elektrický odpor ($R \le 1.0\ \Omega$), prediktívna stopa | `u_rimCol`, `u_sssGlow = 0.62` |
| **Taktičné Cieľovanie / Zásah** | Limetková `#acf227` (`[0.68, 0.95, 0.16]`) | Cieľový hex, oblúk mortáru, úspešné Parry (`0 dmg`) | `u_highlight = 0.85..1.0` |
| **Hrozba & NPC Koridor** | Karmínová / Jantár `#f43f5e / #fb923c` | Triáda nepriateľských NPC, prediktívny bočný koridor AI, zásah HP | `u_baseCol`, `UMA_VETO_PULSE` |
| **Posvätná Štruktúra / Vlajka** | Zlatá `#fbbf24` (`[0.98, 0.78, 0.18]`) | Portálová brána, Obelisk Core, limit ruky `3+1` | `u_specular = 0.90` |

---

## 2. Trojvrstvová Geometrická Gramatika Polygónov (`MULTI_SURFACE_LAYERS`)

1. **Vrstva 1 — Štrukturálny Čadičový Sokel (`1.00×`):** Udáva pevnú hranicu hexu s obvodovým zrezaním (`bevel rim`) a štrbinovou oklúziou (`u_creviceAO`) podľa počtu susedov (`margin = base + nb * 0.032`).
2. **Vrstva 2 — Biomová Platňa (`1.0 - padding`):** Farebne a reliéfom (`BEVELED_HEX | CLIFF_TERRACE | CRATER_BASIN | MONOLITH_PLINTH`) identifikuje biom (`GLACIER`, `LUSH_FOREST`, `DESERT`, `TOXIC_SWAMP`, `BARRENS`).
3. **Vrstva 3 — Rúnová Vodivá Inlej (`0.36×`):** Indikuje lokálny odpor $R_\Omega$, aktívnu nástrahu (`HAZARD_CATALOG`) alebo otlačenú stopu herného eventu (`eventFootprints`).

---

## 3. Svetelná & Kamerová Hierarchia (Dota 2 Bird's-Eye Standard)

- **Teleobjektív bez skreslenia hrán:** Úzky `fov = 0.56 rad (~32°)`, výškový náklon `pitch = 1.04 rad (~60°)` a `lookAt = [0, -0.85, 0]` zaručujú čitateľnosť až 6 sub-slotov na jednom poli (`Hero + Ally + 3× NPC + Shrine Prop`) nad spodnou lištou HUD.
- **Tvarová diverzifikácia (Silhouette First):** Každá postava (`Knight`, `Barbarian`, `Mage`, `Rogue`, `Valkyrie`, `Skeleton Warrior`, `Skeleton Mage`, `Slime`, `Colossus`) má unikátny obrys a obiehajúci 3D build artefakt, pričom `ground_anchor_y == 0.0` bráni vznášaniu aj prepadávaniu pod terén.

---

## 4. Vizuálna Referencia & Technický Výkres (Preset #1)

- Koncepčný náhľad (*Nano Banana*): [`aaa_preset_01_dota_diorama_concept_1795955306205.jpg`](C:/Users/dusan/.gemini/antigravity/brain/2f9aa679-1bb1-4e43-8e84-8f1f83c674c2/aaa_preset_01_dota_diorama_concept_1795955306205.jpg)
- Presný vektorový výkres (*SVG*): [`aaa_preset_01_dota_diorama_schematic.svg`](./aaa_preset_01_dota_diorama_schematic.svg)
