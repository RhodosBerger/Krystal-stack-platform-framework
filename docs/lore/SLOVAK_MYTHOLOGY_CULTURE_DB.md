# Databáza Predstaviteľov Slovenskej Kultúry & Mytológia Sveta Krystal V2

> **Zásada pôvodu:** Všetky literárne väzby v tomto súbore vychádzajú výhradne z verejne dostupných, klasických diel slovenskej literatúry (verejná doména / školský kánon) prepojených na procedurálne regióny, frakcie, relikvie a dialógové kontexty v [krystal_engine_v2.html](file:///c:/Users/dusan/Documents/GitHub/Krystal-stack-platform-framework/projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html).

---

## I. Predstavitelia Kultúry & Zbierky ako Herné Frakcie a Regióny

| Predstaviteľ (Obdobie) | Zbierka / Dielo (verejná doména) | Tematické motívy v hre | Väzba na Región & Mechaniku V2 |
| :--- | :--- | :--- | :--- |
| **Samo Chalupka** (1812 – 1883) | *Spevy* — hrdinská báseň **„Mor ho!“** | Orly z Tatier, prelet ponad hory a Podolie cez šíry Dunaj, pevnosť na vysokom brale, rovnosť a odpor voči nadvláde | **Sektor I–II:** Orol-Spektátor, hrad na vysokom brale (`m3_s0`), prechod cez Dunaj, bojový pokrik v bublinách |
| **Ján Botto** (1829 – 1881) | *Spevy Jána Botto* — **„Smrť Jánošíkova“** | Vatry v horách, zbojnícke družiny v priechodoch, valašky (vrhacie sekery), sloboda ako horská vatra | **Sektor III:** Labyrint tatranských priesmykov, vatra & pochodne (`braziers`), vrhacia sekera a brúsenie čepelí |
| **Andrej Sládkovič** (1820 – 1872) | ***„Marína“***, ***„Detvan“*** | Krásno Hrona a Podpoľania, junácka sila v prírode, súlad človeka a krajiny | **Údolia & Stepi Podolia:** Podolské mlyny (`krystal_windmill_farm.glb`), bylinný crafting a prieskumná fáza pred bojom |
| **Janko Kráľ** (1822 – 1876) | *Balady* (**„Zakliata panna vo Váhu a divný Janko“**) | Hmlisté vody, zakliate brehy, víly v lesoch, nepokojné prírodné sily | **Lesy Víl & Búrky:** Kúzelné lesné víly (`krystal_fairy_wisp.glb`), búrky a blesky nad vodou |
| **Pavol Országh Hviezdoslav** (1849 – 1921) | ***„Hájnikova žena“***, *Letorosty* | Oravské hlboké hory, hájovne, poctivá ochrana lesa proti pýche a bezpráviu | **Strážne Veže & Lesné Hliadky:** Strážne bašty (`krystal_watchtower.glb`), ochrana prírody a aliančná pomoc |
| **Ľudovít Štúr** (1815 – 1856) | *Spevy a piesne*, filozofia slovenskej družiny | Zjednotenie družín, reč, spoločný postup pod jednou zástavou | **Vlajky & Verbovanie:** Aliančné zástavy (`+1 DMG` vlajkový bonus), verbovanie vojsk v osadách |

---

## II. Mytologický Kontinent & Hierarchia Úsekov (`HIERARCHY_SECTIONS`)

1. **ÚSEK I — Hradné Bralo & Mierový Prieskum (`m0–m8`)**
   - Rytier začína v mierovej prieskumnej fáze (*Exploration Phase*): môže komunikovať s **Lesným Mágom**, navštevovať obchody/kovárne, zbierať skúsenosti (`XP / Level`) a verbovať spojencov skôr, než vyvolá ostrý súboj.
2. **ÚSEK II — Podolské Mlyny, Stepi & Púštne Duny (`m9–m18`)**
   - Mlyny a hospodárstva zásobujú craftovací stôl surovinami; púštne duny a riečne brody Dunaja menia povrchovú fyziku krokov a štatistickú pravdepodobnosť zásahu.
3. **ÚSEK III — Tatranské Priesmyky & Lesy Víl (`m19–m36`)**
   - Labyrinty pod Tatrami ukrývajú relikvie a horské truhlice; víly a mágovia odhaľujú cez symbolické bubliny taktiky prepadových oddielov.
4. **ÚSEK IV — Pomedzie za Dunajom & Lair Posily Bossa (`m37–m60`)**
   - Pri eskalácii Boss Fightu (`HP <= 4/6`) vychádza z blízkej horskej skrýše (`m8_s2`) posila priamo na bojisko a dopĺňa živý zoznam hrozieb.
