# Krystal-Stack Path Game — Konkrétny Súpis Herného Systému, Vlastných 3D Súčiastok & Extrahované Pravidlá

**Status proveniencie:** Navrhnuté a implementované pre suverénny **Krystal-Stack WebGL2 / Vulkan Showcase**.  
*(Poznámka k pôvodu: Externá stolová/kartová hra `poslednykmen.cz` je nezávislé dielo — neexistuje žiadny dôkaz, že jej autor používa backend Krystal Stack. Náš systém zdieľa tvoj vlastný Krystal backend a preberá iba inšpiráciu taktických kmeňových stretov do vlastnej suverénnej architektúry.)*

---

## ČASŤ I — Konkrétny Súpis Zložiek (Čo tvorí herný zážitok)

### 1. Vlastné 3D Geometrické Súčasti (Procedural WebGL2 Meshes)
1. **`BeveledBasaltHexMesh` (Skosené 3D Hexové Stĺpy + Stalaktitové Korene):** 63 až 84 GPU inštancií so zkoseným vrcholom (`bevel rim`), podzemnou kryštalickou špičkou a dynamickým elevačným posunom v reálnom čase.
2. **`TribeHeroTotem3D` (Unikátne Multi-Part Totemy pre každý Kmeň):**
   * *Crystal Champion:* Rotujúci fazetovaný kryštálový oktaéder + orbitálny prstenec črepov.
   * *Druid Warden:* Smaragdový lesný obelisk s tromi živými kryštálmi a pulzujúcou aurou obnovy.
   * *Toxic Stalker:* Dvojitá špirála kyselinových tesákov s purpurovým jadrom.
3. **`VolumetricPortalBeacon` (Portálový Maják `m4_s0`):** Dva protibežné 3D toroidné/prstencové kruhy + vertikálny energetický lúč viditeľný cez celú arénu.
4. **`BallisticMortarArcMesh` (3D Parabolická Trajektória & Výbuchové Črepiny):** Žiarivá 3D letová dráha strely podľa $\sin(2\theta) = \frac{g R}{v^2}$ spúšťajúca spomalenú **Bullet-Time (`0.25×`)** kameru.

### 2. Vlastné Grafické Presety Render Enginu (5 Suverénnych GLSL Shaderov)
| Preset ID | Vizuálne prevedenie | Svetlo & Špecifický Efekt v GLSL Fragmente |
| :--- | :--- | :--- |
| **`KRYSTAL_SOVEREIGN_BASALT`** | Suverénny Basalt & Tyrkysová Žiara | Blinn-Phong odlesk + Fresnel kryštalický okraj (`#2dd3f1`) |
| **`VULKAN_THERMAL_TELEMETRY`** | Vulkan Infračervená Telemetria | Teplotná škála podľa elektrického odporu terénu $R\ (\Omega)$ a `UMA` |
| **`OBSIDIAN_GOLD_CITADEL`** | Obsidiánová & Zlatá Citadela | Teplé bronzovo-zlaté hrany (`#fbbf24`), hlboký tmavý obsidián |
| **`CRYO_AETHER_BLUEPRINT`** | Kryo-Éterický Technický Nákres | Chladný architektonický kontrast + výrazné neonové skosenie |
| **`BIOLUM_DEEP_REEF`** | Bioluminiscentný Hlboký Útes | Zelenomodrá podpovrchová luminiscencia (`SSS`) a pulzujúce žilky |

### 3. Asymetrické Kmene, Zdroje & Kartové Kombá
* **Zdroje kmeňov:** Každý kmeň pracuje s vlastným rytmom (**Kryštálový Náboj**, **Biomasa**, **Acid Zásoba**), ktoré sa dobíjajú pri pohybe na výhodnom bióme a míňajú pri zosilnení (`+ Doplnok`) alebo špeciálnych úderoch.
* **4 Hracie Systémy Dosky:** `Reakčná Aréna (Parry/Úhyb)`, `Vodivé Plochy (Ohm Surge)`, `Seizmické Plošiny & Portál`, `Dominion Portálu & Combo Overdrive`.
* **Progresívna Expanzná Mapa (`63 → 70 → 77 → 84` hexov):** Splnením konkrétnych taktických úloh v boji fyzicky vyrastajú nové 3D ostrovy priamo v GL scéne.

---

## ČASŤ II — Extrahované Autoritatívne Pravidlá Hry & Architektúry

### A. Pravidlá Hráča a Ťahu (`R-GAME`)
1. **Pravidlo Života (`K1: VITAL_MAX_HP == 6`):** Maximálny ani počiatočný počet kryštálových životov (`HP`) hrdinu ani AI nesmie nikdy prekročiť `6`. Neplatné požiadavky vyvolajú `ContractViolation` s nulovou zmenou stavu ($\Delta S = 0$).
2. **Pravidlo Šachovo-Mortárovej Osi (`R-MOVE`):** V každom kole má hráč `1` voľný krok o `1` susedný hex pozdĺž osi cieľa plus ľubovoľnú pohybovú kartu.
3. **Pravidlo Kartového Komba (`R-COMBO`):** Aktivácia doplnkovej karty (`+ Doplnok`) viaže zosilnenie (`+1 dmg` / `+1 dosah`) na nasledujúcu akčnú kartu v ruke; séria zásahov zvyšuje *Combo Overdrive*.

### B. Pravidlá Súboja, Reakcie & Férovej AI (`R-COMBAT`)
4. **Pravidlo Časovanej Reakcie (`R-PARRY`):** V režime *Reakčná Aréna* otvorí útok nepriateľa `950 ms` okno (`[Space]` / klik). Reakcia do `320 ms` udelí **Perfect Parry (`0 dmg`)**, reakcia do `950 ms` zmierni zásah na úhyb.
5. **Pravidlo Férovosti AI (`R-FAIR-AI`):** Synchronizovaná AI smie postúpiť max `1` hex za kolo, snaží sa držať odstup `2–3` hexov a jej protiútok (`<= 2 dmg`) nikdy nezníži hráča pod `1 HP` z jedného reaktívneho tiknutia mimo priameho zničenia v kritickom stave.

### C. Pravidlá Plôch, Biómov & Ohmovho Odporu (`R-SURFACE`)
6. **Pravidlo Terénnej Symbiózy (`R-BIOME`):**
   * `GLACIER` ($R = 1.5\,\Omega$): Zosilňuje kryo efekty a umožňuje zakorenenie/spomalenie.
   * `LUSH_FOREST` ($R = 1.0\,\Omega$): Kúzelné/obranné karty liečia `+2 HP` namiesto `+1` (strop `6/6`).
   * `TOXIC_SWAMP` ($R = 1.0\,\Omega$): Útočné karty pridávajú `+1 dmg`.
   * `BARRENS` ($R = 1.5\,\Omega$): Vyšší odpor tlmí prúd $I = V/R$, vyžaduje silnejšiu kartu alebo doplnok.
7. **Pravidlo Vodivosti & Elevácie (`R-PHYSICS`):** V režime *Vodivé Plochy* preskočí úder na hex s $R \le 1.0\,\Omega$ na susedné vodivé hexy; v režime *Seizmické Plošiny* útok z vyvýšeného poľa (`elev >= 0.15`) dáva `+1 dmg`.

### D. Ústavné Pravidlá Hardware Guardu (`R-KERNEL`)
8. **Pravidlo UMA Saturation (`K2: UMA < 0.78`):** Pri obsadení zbernice `UMA >= 0.78` engine zablokuje akúkoľvek ďalšiu mutáciu ($\Delta S = 0$) až do uvoľnenia pamäte alebo vrátenia ťahu cez `↺ Undo`.
9. **Pravidlo Reverzibilnej Histórie (`K3: ΔS = 0 Audit`):** Každá zmena deja, biómu, gravitácie $g$ či ťahu sa zapisuje na Undo zásobník a je okamžite auditovateľná v Bokeh Diff Monitore ($S_{t-1} \to S_t$).
