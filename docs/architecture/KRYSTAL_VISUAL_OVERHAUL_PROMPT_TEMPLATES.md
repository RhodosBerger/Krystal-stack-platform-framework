# KRYSTAL STACK — Promptové Šablóny s Volaním Skillov (Proti „Vizuálnej Anarchii“)

Tento protokol nahrádza ad-hoc pridávanie efektov **5-krokovou deterministickou pipeline promptov**. Každý prompt povinne aktivuje príslušné `SKILL.md` inštrukcie a neprejde ďalej bez falzifikačného auditu v živom prehliadači (`total_bare_asserts == 0`, `UMA < 0.78`, `VITAL_MAX_HP == 6`).

---

## Šablóna 1 — Hierarchia Scény & Siluetové Oddelenie Zón (Stop Vizuálnej Anarchii)
- **Povinné skilly:** `@skill:procedural-generation-pipelines`, `@skill:krystal-ux-wireframe-hud-patterns`
- **Cieľ:** Vynútiť pravidlo **80 % vizuálneho ticha / 20 % fokálnych akcentov** (Duel ↔ PvP ↔ Strategická zóna).
```text
[ROLE] Technical Art Director (WebGL2 PBR)
[LOAD_SKILLS] procedural-generation-pipelines, krystal-ux-wireframe-hud-patterns
[INVARIANT] 80% plochy tvoria nízko-šumové tmavé bridlicové hexy; dekoratívne holografy nesmú prekrývať cestu ani duel.
[TASK]
1. Stíš presýtené emisie pascí a roztrúsených spór mimo lesný bióm.
2. Oddeľ 3 zóny jasnou siluetou a obrubníkom:
   - Duelová aréna (m4_s0 - m5_s0): čisté podstavce bez prekrývajúcej geometrie.
   - Mestská cesta & Obchody (CITY_ROAD, m4_s1, m6_s2): súvislá dlažba s nízkym profilom.
   - Pevnosť, Hory a Lesy (m3, m0/m8, m2): čitateľné výškové siluety napojené Array schodiskami.
[VERIFY] Snímka v prehliadači musí oddeliť postavy od pozadia bez zlievania farieb.
```

## Šablóna 2 — Materiálové Prelínanie & Atmosféra (Úsvit / Deň / Podvečer / Noc + Hladina)
- **Povinné skilly:** `@skill:procedural-generation-pipelines`
- **Cieľ:** Eliminovať ostré hexové strihy triplanárnym prelínaním v `FS_SRC`.
```text
[ROLE] Graphics & GLSL Shader Engineer
[LOAD_SKILLS] procedural-generation-pipelines
[TASK]
V `FS_SRC` aplikuj spojité miešanie podľa `v_worldPos.xz`, výšky `v_worldPos.y` a `u_waterLevel`:
- Mokrý breh (`wetMask`): stmavenie + zvýšený Fresnelov lesk pri kontakte s prílivom.
- Horské hrebene (`frostMask`): postupný prechod čadiča do alpského mrazu nad 0.88 m.
- Plynulý 4-fázový cyklus `u_sunDir` / `u_sunCol` / `u_skyCol`: Úsvit -> Deň -> Podvečer -> Noc.
[VERIFY] Nulové GLSL chyby, viditeľný lesk mokrého pobrežia a zmena tieňov medzi dňom a podvečerom.
```

## Šablóna 3 — Charakterová Mierka, Centrovanie & Mixamo Výrazy
- **Povinné skilly:** `@skill:krystal-ux-wireframe-hud-patterns` + `.glb` assety (`Knight.glb`, `Skeleton_Warrior.glb`)
- **Cieľ:** Dominantná čitateľná mierka hrdinu a bossa nad prostredím + expresívna reč tela.
```text
[ROLE] Character Technical Animator
[TASK]
1. Centruj pivot postáv podľa ťažiska chodidiel (`footCut`), nezmenšuj mierku mečom/palicou.
2. Nastav `scaleUnit >= 1.40` pre hlavného hrdinu a bossa a veď presuny po stredoch hexov (`getTilePos`).
3. Mapuj akcie na Mixamo stavový automat (`IDLE_HEROIC_BREATHE`, `WALK_BEZIER_GAIT`, `ATTACK_MELEE_CHOP`, `BLOCK_PARRY_GUARD`, `HIT_STAGGER_RECOIL`, `EMOTE_VICTORY_CHEER`).
[VERIFY] Hrdina a boss stoja uprostred svojich podstavcov a vykonávajú plynulé pózy bez deformácie zbroje.
```

## Šablóna 4 — Hardvérová Adaptácia, Kompresia & Ubisoft/Anno Rozpočet
- **Povinné skilly:** `@skill:procedural-generation-pipelines`, `@skill:krystal-kernel-and-bot-operations`
- **Cieľ:** Plynulý chod (`60 FPS`, `UMA < 0.78`) na mobile aj desktop GPU.
```text
[ROLE] Performance & Engine Architect
[LOAD_SKILLS] procedural-generation-pipelines, krystal-kernel-and-bot-operations
[TASK]
1. Automaticky deteguj `hardwareConcurrency` / `deviceMemory` do profilov (`MOBILE_ECO <= 18k tri`, `ULTRABOOK_BALANCED <= 28k tri`, `DESKTOP_ULTRA <= 45k tri`).
2. Nahraď veľké rastrové textúry procedurálnym shaderom a pre skeletové `.glb` použi `EXT_meshopt_compression` + GPU instancing (`drawArraysInstanced`).
3. Pre mapové presety (`NANOBANANA_CITADEL`, `AOKIGAHARA_MYSTIC`, `ARCHIPELAGO_TIDES`, `RIFT_CALDERA`) stráž trojuholníkový rozpočet.
[VERIFY] `node --check` čistý, CI brána zelená (`17/17` testov), `#m-tris` v limite profilu.
```

## Šablóna 5 — NanoBanana Audit & Falzifikačná Brána
- **Povinné skilly:** `@skill:krystal-sprint-debugging-and-elemental-runtime`
- **Cieľ:** Nezávislé porovnanie živej WebGL2 snímky oproti konceptu `krystal_nanobanana_global_map_biomes_*.jpg`.
```text
[ROLE] Visual QA Auditor (proposer != evaluator)
[TASK]
Otvor živý localhost v prehliadači, skontroluj 0 chýb konzoly, 0 HTTP 404 a porovnaj snímku proti NanoBanana referencii na:
(1) čistotu duelových podstavcov, (2) zoskupené budovy bez vizuálnej anarchie, (3) čitateľnosť ciest a schodísk, (4) funkčný Bullet-Time prelet orla a zmenu dennej doby.
```
