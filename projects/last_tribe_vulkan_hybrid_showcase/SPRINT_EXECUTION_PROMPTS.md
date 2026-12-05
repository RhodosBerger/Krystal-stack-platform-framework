# Šprintový Balík Vývojových Promptov & Časovačov (`benchmark-pod/krystal-kmttm-pvp-port`)

> **Použitie:** Každý blok je malý, špecializovaný mikroprompt pre **Epistemic Prompt Router** (žiadny monolitický gigaprompt, striktné `VITAL_MAX_HP == 6`, `UMA < 0.78`, `0` holých `assert`ov).

## Prompt S1 — Mission Control Hub Showcase Endpointy (AKTUÁLNE PROGRAMOVANÉ)
```text
[SPRINT-S1 | HP=6 | SEPARATION=STRICT]
Cieľ: Pridaj tenký delegačný router do `krystal_web_hub/server.py` pre `/api/showcase/status`, `/api/showcase/pvp_step`, `/api/showcase/gmaps_ar`, `/api/showcase/calibration_loop` a `/api/showcase/backoffice` volaním `projects/last_tribe_vulkan_hybrid_showcase/hub_router.py`.
Overenie: Ephemeral `HTTPServer(('127.0.0.1', 0))` test bez úniku zdrojov (`ResourceWarning` clean).
```

## Prompt S2 — Živá PvP Aréna v Godote 4 (`ENG_BUILD_02`)
```text
[SPRINT-S2 | HP=6 | TARGET<=8.33ms]
Cieľ: Zhmotni `2×3` zónovú arénu + `37-Hex` prepínač v `projects/last_tribe_vulkan_hybrid_showcase/godot_addons/` nad `KrystalAetherArchipelagoPreset` a `krystal_cms_bridge`.
Overenie: 1 MultiMesh draw call, Mulligan (3 karty) -> Voľný krok -> Vrátiť ťah (ΔS = 0).
```

## Prompt S3 — WSL/GNOME Pod Démon & Bez-zámkový Go Core Bridge
```text
[SPRINT-S3 | HP=6 | GO_LOCKS=0]
Cieľ: Pripoj read-only snapshot scraper na živé Go HTTP jadro (`go-core`) a WSL2 orchestrátor deliaci úlohy medzi Slim WebGL2/SVG a WSL Vulkan/clvk/Zink.
Overenie: Nulové zablokovanie Go producenta, plynulý ConnectionEngine sandbox failover.
```

## Prompt S4 — Git Hygiena & Python 3.13 CI Parita
```text
[SPRINT-S4 | HP=6 | ZERO_BLOAT]
Cieľ: Odstráň `815 MB target/` a `backend_run_log*.txt` z Git indexu (`git rm -r --cached`), oprav Python `3.13` beh v `.github/workflows/ci.yml` a urob čistý commit na `benchmark-pod/krystal-kmttm-pvp-port`.
```
