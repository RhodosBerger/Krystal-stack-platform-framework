# KRYSTAL: SÚOSTROVIE OHMOVEJ KORUNY — Kompletný Herný Dizajn, Svet, Frakcie a Tabuľky Buildov

> **Status:** `SOVEREIGN_ORIGINAL_IP` (overené cez `verify_trademark_sovereignty` — `0` kolízií ochranných známok)  
> **Reaktívne PvP Jadro (Fáza 1):** `2×3` zónový stôl (`poslednikmen.cz/sk/demo`) ↔ `37-Hex` Ohmova mriežka ↔ Google Maps AR lokácie (`Bratislava`, `Praha`)  
> **Ústavné kotvy:** `VITAL_MAX_HP == 6` ($\neg\text{Valid} \implies \Delta S = 0$) · `UMA < 0.78` · `I = V/R <= 8.0 A`

---

## 1. Svet, Príbehová Premisa a Atmosféra (Netechnický Pohľad)

Vysoko nad rozbitou zemskou kôrou sa nad **Starobylým Portálom** vznáša súostrovie magnetických ostrovov prepojených medenými parabolickými dráhami (**Ohm-Rails**). Každý ostrov nesie iný fyzikálny odpor $R$ a priťahuje jeden z troch kmeňov, ktoré bojujú o rovnováhu **Koruny Šiestich Zón**:

1. **Kryo-Lomová Rezonancia (*Crystal* — Severný Prstenec Hvezdárne):** Strážcovia ľadových hranolov, ktorí spomaľujú súperov a pri presnom zásahu ich ukotvia do kryštálovej mriežky (`Root`).
2. **Bioluminiscenčná Svorka (*Druid* — Východné Visuté Átrium):** Pozorovatelia budúceho balíčka (*Vízia* vrchných 2 kariet), ktorí vedú lesné zvieratá a sovy v koordinovaných náletoch.
3. **Izotopový Cech Odporu (*Toxic* — Južná Parná Zlievareň):** Alchymisti a inžinieri vysokého napätia, ktorí umlčia schopnosti nepriateľa (`30 %` šanca) a využívajú Jantárový katalyzátor na bezpečné zosilnenie výbojov o `+25 %`.

### Ako sa hra hrá (Kroková slučka zápasu)
1. **Výber Kmeňa & Režimu Zobrazenia:** Hráč zvolí frakciu a vizuál od stolového dreva (`Tlačený`) až po 3D/AR režim.
2. **Mulligan (3 karty):** Na štarte si hráč prezrie 3 karty a rozhodne sa, ktoré vymení.
3. **Voľný Krok & Zóny (`0..3`):** Na 2×3 aréne (alebo na 37-hex / Google Maps AR bojisku) okamžite vidí žlté kruhové odznaky vzdialenosti od svojho hrdinu.
4. **Karta + Vlastnosť + Ohmov Zákon:** Zahrá kartu pohybu, útoku alebo kúzla. Ak v plnej hre prekročí prúd $I = V/R > 8.0\text{ A}$, hrozí skrat; ak zmení rozhodnutie pred potvrdením kola, tlačidlo **`Vrátiť ťah`** bez penalizácie vráti stav (`ΔS = 0`).
5. **Vlajka & Odmieny:** Obsadenie vlajky zvyšuje limit ruky z `3` na `4` a po víťazstve otvára vylepšenia v `Skill Tree` a výrobu reliktov.

---

## 2. Tabuľka 1 — Taktické Herné Buildy Hráča (`KMTTM-16D` Synergie)

| Build ID | Názov Buildu & Kmeň | Kľúčová Kombinácia Kariet / Zručností | Ideálny Terén & Zóna | Výhoda & Herný Štýl | Riziko / Proti-Taktika |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`PLY_BUILD_01`** | **Mrazivá Kotva Kontroly**<br>*(Crystal)* | `Kryo-Impulz` + `Kvantový sklz` + `Kráľovský rezonátor` | `border` (2.5×), Zóny `1–4` | Spomalí súpera, okamžite ho zakorení (`Root`) a udrží si odstup mimo `Dosah útoku 0`. | Nízke základné HP (`6/6`), zraniteľný proti rýchlemu obkľúčeniu svorkou. |
| **`PLY_BUILD_02`** | **Sovia Predikcia & Nálet**<br>*(Druid)* | `Roj súmračných sôv` + `Kolos hvozdu (5×)` + `Súbeh svorky` | `resources` (2.0×), Zóny `2–5` | Kontroluje vrch balíčka a spája 3–4 bonusy do drvivého úderu (`5.2×` sila). | Závislosť od správneho poradia kariet na ruke (nutný zisk `Vlajky` na `RUKA 4`). |
| **`PLY_BUILD_03`** | **Jantárový Kondenzátor**<br>*(Toxic × Crystal Hybrid)* | `Spórový kondenzátor` + `Oblúkový výboj` + **Jantárový katalyzátor** | `altar` (3.0×), Zóny `3–6` | Odzbrojí a umlčí súpera, pričom jantárová živica bezpečne zvýši rozpočet energie o **`+25 %`**. | Bez Jantárového katalyzátora hrozí polaritná nestabilita a vetovanie ťahu (`ΔS = 0`). |
| **`PLY_BUILD_04`** | **Izotopový Bleskový Šprint**<br>*(Toxic)* | `Posuv cievok` + `Prúdová vlna` + `Dvojitá špirála` | `wasteland` (1.0×), vysoký loot | Maximálna mobilita naprieč 6 zónami a rýchle obsadzovanie vlajky pre limit ruky. | Pri nízkom odpore $R$ ľahko prekročí prúd `8.0 A` (Ohmov skrat). |
| **`PLY_BUILD_05`** | **Strážca Koruny (Defenzívny Tank)**<br>*(Druid + Guardian)* | `Biosyntetický totem` + osobnosť `Strážca (+1 obrana)` + `Prielom kanca` | `base` (5.0×, `40` kariet) | Najvyššia výdrž v tímovej obrane a efektívne craftovanie reliktov po dueli. | Pomalšie tempo na otvorenej púšti bez parabolických skratiek. |
| **`PLY_BUILD_06`** | **AR Kartograf Úlomkov**<br>*(Crystal + Scout)* | `Fázový presun kotvy` + osobnosť `Prieskumník (+5 slotov)` + `Google Maps D6` | Reálne AR mesto (*Bratislava / Praha*) | Široký inventár, zbieranie reliktov z dihedrálnych $D_6$ kotiev reálnych budov. | Nemôže si požičiavať karty z kmeňového skladu počas prípravy. |

---

## 3. Tabuľka 2 — Technické & Nasadzovacie Buildy Enginu (`BUILD_01..04`)

| Build ID | Cieľové Prostredie | Vrstva Renderu & Klienta | Backend & Akcelerácia (`Krystal Stack`) | Spotreba RAM / UMA | Účel & Pridaná Hodnota |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`ENG_BUILD_01`**<br>*(Slim Browser PvP)* | Bežný notebook / mobilný prehliadač (`8 GB RAM`) | **Babylon.js WebGL2** alebo **Inline SVG State B** (`0 WebGL`) | `ConnectionEngine` lokálny sandbox + WSL tenký stream (`60 FPS`) | **`~291 MB` RAM**<br>UMA `0.248` (`14.7 %` CPU) | Okamžité spustenie dema v prehliadači bez inštalácie, 100 % ochrana slabých GPU. |
| **`ENG_BUILD_02`**<br>*(Intel UMA Workstation)* | Intel Core + **Iris Xe (`768 SP`)** + **NPU** (`24 GB RAM`) | **Godot 4.3+ Vulkan Power Profile** + `128B PushConstants` | `KMTTM-16D` v `38.4 KB L1d` + OpenVINO NPU v okne `Súper premýšľa` (`120 FPS`) | **`~291 MB` RAM**<br>UMA `0.248` (`11.4 %` NPU) | Zlato-štandardný lokálny PvP a Google Maps AR vývojársky build (`2.31 ms` Vulkan pass). |
| **`ENG_BUILD_03`**<br>*(WSL / GNOME Multimodal Pod)* | Windows + **WSL2 Linux** / GNOME Display Manager | **GNOME Shell Pod** + prepínač `2×3 ↔ 37-Hex ↔ AR` | `ConcurrentIntelVulkanProcessSorter` + `OpenCL clvk` + `Mesa Zink` | **`< 350 MB` Pod**<br>UMA `0.29–0.46` | Suverénna linuxová správa procesov s read-only Go log scraperom bez zámkov. |
| **`ENG_BUILD_04`**<br>*(Community Clean Edition)* | Verejný **GitHub Mirror** & **Modding SDK** | Godot 4 CMS Addony (`krystal_cms_bridge`, `krystal_vulkan_power_nodes`) | Čistá replika bez `815 MB target/` balastu (`build_hybrid_community_edition.py`) | **`258 KB` repozitár**<br>(21 kurátorovaných súborov) | Virálny open-source balík pre komunitu, študentov a modderov (`Apache-2.0` + `MIT`). |

---

## 4. Tabuľka 3 — DLC Horizonty, Paralelné Reality (`R0..R3`) & Crowdfunding Míľniky

| Stupeň / Balík | Narušenie Príbehu ($\Delta\Psi$) | Aktívna Verzia Reality & Konzekvencia | Odhad Serverových Nákladov (Strojové Hodiny) | Čo Odomyká Pre Hráčov & Pre Open-Source Komunitu |
| :--- | :---: | :--- | :---: | :--- |
| **`DLC_00` / Stupeň 1**<br>*(Base & Free PvP)* | `0.00 – 0.24` | **`R0 · Zlatá Kanonická Vlna`**<br>Rýchly predrenderovaný postup, stabilný odpor $R = 1.6\ \Omega$. | **`2.40 ms / ťah`**<br>(`~82 %` úspora vs. generovanie) | Reaktívna `2×3` & `37-Hex` PvP aréna zadarmo + Babylon.js Slim klient do Open-Source. |
| **`DLC_01` / Stupeň 2**<br>*(2-mesačná vlna I)* | `0.25 – 0.54` | **`R1 · Kryštálová Difrakcia`**<br>Ostrovy menia výšku, severné hliadky majú `+1` dosah. | **`3.24 – 4.20 ms / ťah`**<br>(`3` nelineárne koridory) | Prepojenie vzdialených regiónov parabolou $y(z)=148-0.0382z^2$ + Godot 4 CMS addony. |
| **`DLC_02` / Stupeň 3**<br>*(2-mesačná vlna II)* | `0.55 – 0.79` | **`R2 · Jantárová Schizma`**<br>Cechy preberajú oltáre, odomykajú sa nelineárne skratky. | **`5.88 – 6.10 ms / ťah`**<br>(`6` prepojených horizontov) | 6D Počítačové Videnie (OpenVINO USM) + WSL/GNOME Pod + Google Maps AR mestá. |
| **`DLC_03` / Stupeň 4**<br>*(Omni-Horizont)* | `0.80 – 1.00` | **`R3 · Izotopová Singularita`**<br>Plné preskupenie aliancií a 3D SDF podzemné labyrinty. | **`7.39 – 7.80 ms / ťah`**<br>(`10` nelineárnych mostov) | Plná Fáza 2: adaptívna modulácia príbehu, AR/ML kompilátor logov a formantový dabing. |

---

## 5. Tabuľka 4 — Reálne Geopriestorové AR Lokácie (Import z Google Maps)

| Mesto / Sektor (`CANONICAL_REAL_CITIES`) | WGS84 Súradnice | Dihedrálna Grupa | Transformované Kotvy & Sieť | Výsledný Render Režim & Herná Úloha |
| :--- | :---: | :---: | :--- | :--- |
| **`bratislava_castle_danube`**<br>*(Bratislava — Hrad & Dunaj)* | `48.1421° N, 17.1003° E` | **`D_6`** (`α = 0.5236 rad`) | `4` dominantné budovy $\to$ `24` AR kotiev, `42` vrcholov, cesty zachované | **`AR_2_5D_URBAN_HEX_GRID`** — Obrana Dunajských mostov a hradného brala v `2×3` / hex zónach. |
| **`praha_old_town`**<br>*(Praha — Staré Město & Týn)* | `50.0875° N, 14.4214° E` | **`D_8`** (`α = 0.3927 rad`) | `5` historických stavieb $\to$ `40` AR kotiev, `58` vrcholov, sieť uličiek | **`AR_2_5D_URBAN_HEX_GRID`** — Kryo-Lomové duely medzi vežami s prepínaním dihedrálnych zrkadiel. |
