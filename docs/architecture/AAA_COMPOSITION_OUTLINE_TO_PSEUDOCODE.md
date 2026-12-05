# Procedurálny Kompozítor — Osnovy v MD $\rightarrow$ Pseudokód $\rightarrow$ Priestorová Inferencia AAA Scény

**Branch:** `feat/aaa-weighted-md-synthesis`  
**Cieľ:** Transformovať textové charakteristiky promptu cez pevné osnovy v Markdown dokumente na formálne dátové štruktúry (`PromptCharacteristicsSpec`, `PseudocodeCompositionPlan`, `InferredAAASceneBundle`), spájať šablóny segmentov a matematicky vyriešiť optimálnu priestorovú kombináciu prvkov v engine pre inferenciu AAA scény (`VITAL_MAX_HP == 6`, `UMA < 0.78`).

---

## 1. Formálna Osnova Generovania Obrazu (MD Špecifikácia)

Každý výstup scény v procedurálnom kompozítore sa generuje podľa 4-fázovej osnovy:
1. **`[OUTLINE_PARSE]` Extrakcia charakteristík z promptu:** Biom (`GLACIER | LUSH_FOREST | TOXIC_SWAMP | DESERT | BARRENS`), svetelná nálada (`DOTA_BIRDS_EYE | CRYO_TACTICAL | DARK_ASCENSION | LIVING_GROVE`), cieľová hustota jednotiek na hex ($n \in [1..6]$) a prepojenie template segmentov (`BASTION + LEY_CONDUIT + LIVING_GROVE + RIFT_CRUCIBLE`).
2. **`[SPACE_SOLVE]` Analýza priestoru a spájanie segmentov:** Pre každý kandidátny prvok $e_i$ v okruhu sektora vypočítaj pozíciu $(x_i, z_i)$, skontroluj separáciu obálok $\|p_i - p_j\|_2 \ge d_{\min}$ a vypočítaj maticové skóre viditeľnosti pod uhlom kamery $\theta_{\text{pitch}}$ a $\text{FOV}$.
3. **`[OPTIMIZE]` Priestorový vzorec kombinácie prvkov:**
   $$\mathcal{J}(\mathcal{C}) = \sum_{i=1}^{N} w_i \cdot \text{Clarity}(e_i, \text{FOV}) - \lambda \sum_{i < j} \max\bigl(0,\, d_{\min} - \|p_i - p_j\|_2\bigr) - \mu \cdot \max\bigl(0,\, \text{UMA} - 0.78\bigr)$$
4. **`[EMIT_SCENE]` Inferencia štruktúry `InferredAAASceneBundle`:** Uzamkni zostavené sloty, prepojené šablóny segmentov, uniformy GLSL shaderu a potvrdenku SHA-256 pre WebGL2 / Godot 4 / Vulkan backend.

---

## 2. Preklad Osnovy na Spustiteľný Pseudokód

```text
ALGORITHM COMPILE_PROMPT_TO_AAA_SCENE(prompt_text, candidate_segments, uma):
  IF uma >= 0.78 OR uma < 0.0:
    RAISE ContractViolation("UMA saturation veto -> Delta S = 0")

  spec <- EXTRACT_PROMPT_CHARACTERISTICS(prompt_text)
  stitched_segments <- STITCH_TEMPLATE_SEGMENTS(candidate_segments, spec.biome)

  placed_slots <- []
  score_accum <- 0.0
  FOR idx, element IN ENUMERATE(spec.required_elements):
    cand_pos <- HEX_PERIMETER_OFFSET(idx, scale=spec.combat_scale, padding=spec.padding)
    IF MIN_DISTANCE(cand_pos, placed_slots) < spec.min_separation:
      cand_pos <- EXPAND_RADIAL_OFFSET(cand_pos, step=spec.margin)
    clarity <- COMPUTE_CAMERA_VISIBILITY(cand_pos, spec.fov_rad, spec.pitch_rad)
    score_accum <- score_accum + element.weight * clarity
    placed_slots.APPEND(SpatialElementSlot(element.id, cand_pos, clarity))

  RETURN InferredAAASceneBundle(
    spec=spec,
    stitched_segments=stitched_segments,
    placed_slots=placed_slots,
    spatial_utility_score=score_accum,
    vital_max_hp=6
  )
```

---

## 3. Konkrétne Dátové Štruktúry (Implementované v `procedural_scene_compositor.py`)

- `PromptCharacteristicsSpec`: `biome`, `lighting_preset`, `fov_rad`, `pitch_rad`, `combat_scale`, `padding_ratio`, `margin_m`, `required_elements`
- `SpatialElementSlot`: `element_id`, `role`, `offset_x`, `offset_z`, `clearance_radius_m`, `visibility_score`
- `TemplateSegmentLink`: `src_segment`, `dst_segment`, `bridge_operation`, `ohm_resistance`
- `PseudocodeCompositionPlan`: `steps`, `formula_score`, `candidate_combinations_evaluated`
- `HybridAAAMeshTemplate`: `template_id`, `obj_asset`, `ground_anchor_y` (`== 0.0`), `clearance_radius_m`, `lod_budget_tris`, `procedural_fallback`
- `InferredAAASceneBundle`: kompletný zväzok pre engine (`status == "OK"`, `vital_max_hp == 6`, prepojené šablóny a SHA-256 `composition_receipt`).

---

## 4. Cieľový Priemyselný Hybridný Štandard (Správne Zobrazenie za Všetkých Okolností)

Namiesto viazania protokolov na obmedzenia provizórneho zobrazenia stavia cieľová architektúra na priemyselnom vzore **USD / glTF / Source 2 Prefab Scene Assembly**:
1. **Nulový Ground Anchor (`ground_anchor_y == 0.0`):** Každý importovaný `.obj`/`.glb` model je normalizovaný na státie presne na styčnej ploche terénu (`Y >= 0`) vrátane výškovej odchýlky reliéfu `elev(q, r)`.
2. **Garantovaná separácia obálok:** Každý šablónový `HybridAAAMeshTemplate` definuje polomer kolízie `clearance_radius_m`; priestorový riešič automaticky rozostúpi sloty pri zmene mierky, marginu alebo počtu jednotiek.
3. **Odberný LOD & Zaručený Procedural Fallback:** Pri prekročení `lod_budget_tris` alebo výpadku siete každý template prepína na svoj deterministický procedurálny ekvivalent (`procedural_fallback`), takže kompozícia sa správne vykreslí za všetkých okolností.
