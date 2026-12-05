# MIRROR 02 — Pohľad UX Architekta, Kroková Postupnosť Hry & Game Mechanics Patterny
`[BRANCH: feat/last-tribe-vulkan-hybrid-showcase | SOURCE_PARITY: poslednikmen.cz/sk/demo + dusan-game]`

## 1. Host-Overené Fakty zo Živého Dema (`poslednikmen.cz/sk/demo`)
Priama inšpekcia bežiacej relácie potvrdila tieto koncové prvky, ktoré náš subprojekt **100 % zachováva a rozširuje**:
- **3D Drevený Stôl a `2×3` 6-Zónová Aréna (`Zóny 1–6`):** Žlté kruhové odznaky vzdialenosti (`0..3`), slot `Globálne efekty`, žetón `Vlajky` (zvyšuje limit ruky z `3` najviac o `+1`), karty dosahu (`ÚTOK 0`, `KÚZLA 0`) a fyzická krabica hry.
- **4 Režimy Zobrazenia v Nastaveniach:** `Tlačený`, `Tlačený s 3D`, `3D s kartami`, `3D` + grafika (`Automaticky`, `Vysoká`, `Úsporná`) + zvuk (`Hudba [M]`, `Hlasy hrdinov`, `Hlas rozhodcu`).
- **3 Kmene v Deme (`5/11` kariet v 1vAI Deathmatchi):** *Crystal — Vládcovia mrazu*, *Toxic — Sluhovia jedu*, *Druid — Strážcovia hvozdu*.

## 2. Osemkroková Postupnosť Hry a Odvodený `UX / Game Mechanics Pattern`

| Krok | Interakcia Hráča (UX) | Herná Mechanika | Krystal Subsystémová Slučka |
| :--- | :--- | :--- | :--- |
| **1. Výber Kmeňa & Režimu** | Výber `Crystal / Druid / Toxic` + `Tlačený..3D` | Asymetrický balíček a pasívna schopnosť | Prednačítanie kariet a SVG/3D nódov do `L1d/L2` |
| **2. Mulligan (3 karty)** | `Ponechať ruku` / `Vrátiť X a dobrať` | Riadenie počiatočnej entropie ruky | Kalibrovaný Mazákov model (`N=42`, Brier/ECE) vyhodnotí synergiu |
| **3. Voľný Krok (`0..3`)** | Klik na zónu `1–6` (alebo hex v plnom svete) | Polohovanie a kontrola dosahu | `24B KMB1` paket + izomorfný prepočet `6-Zone ↔ 37-Hex` |
| **4. Zahrávanie Karty** | Potiahnutie karty (`Pohyb s kryštálom`, `Ledová střela`) | Kontrola dosahu + v plnej hre Ohmov prúd $I \le 8\text{ A}$ | `6D CV` optická krivka + validácia kontraktu (`VITAL_MAX_HP == 6`) |
| **5. Reťazenie Efektov** | Spomalený cieľ $\to$ Zakorenenie / Umlčanie | Deterministické stavové kombo | Pri krížení `Crystal ⊗ Toxic` aplikuje Jantárový katalyzátor (`+25 %`) |
| **6. Vrátiť Ťah (`Undo`)** | Tlačidlo `Vrátiť ťah` vľavo dole | Bezrizikové skúmanie taktiky | Atómové preklopenie 128B tieňovej banky (`REVERSIBLE`, $\Delta S = 0$) |
| **7. Vlajka, Loot & Kováčňa** | Obsadenie vlajky (`Limit ruky 3+1`) / zber esencie | Dlhodobá progresia a `Skill Tree` | `PersistentSceneMemoryGenerator` uloží parametre scény do SQLite WAL |
| **8. Ukončiť Ťah (`AI premýšľa`)** | Zlaté tlačidlo `UKONČIŤ ŤAH` (`Druid premýšľa...`) | Ťah súpera + záznam do `Priebeh hry` | **Zlaté tieňové okno:** WSL/NPU prerenderuje parabolu, vyvetví quest maticu a nadabuje repliku rozhodcu/hrdinu |

## 3. GNOME / GDM Multimodálny Pod & Zdieľateľné Riešenia Nekonečných Questov
- **GNOME Pod Pattern:** Horná lišta v štýle Linux Display Managera / GNOME Shellu združuje prepínač pracovných plôch (`2×3 Stôl` | `Axiálny Hex` | `60s Polárny Radar` | `Panoptikum 30% UMA`), zatiaľ čo Linux procesy bežia izolovane vo **WSL backende**.
- **Komunitná Zdieľateľnosť v Neskorších Fázach (`Level 20–40`):** Hoci LLM obmieňa príbehový kontext do nekonečna, **Markovova matica ťaženia** vyberá z kanonických štrukturálnych vzorcov (`ARCH_01..ARCH_05`). Každý quest má zdieľateľný kód (napr. `ARCH_02_AMBER_POLARITY_CATALYSIS::TIER_4`), pod ktorým si hráči vymieňajú overené postupy.
