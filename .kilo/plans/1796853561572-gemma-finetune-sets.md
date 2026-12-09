# Plan: Fine-tune Gemma fine-tuning dataset sets (Concept 2)

**Target:** `projects/trigonometric_hybrid_platform_framework/cluster_pid_gemma_finetune_and_mesh_ml.py:290` — `build_gemma_abstraction_variants_and_finetune_sets`
**Output:** `reports/gemma_neurosymbolic_finetune_sets.jsonl`
**Validation:** `tests/test_x86_hex_vr_and_study_conclusion.py`
**Invariant:** `VITAL_MAX_HP == 6` (asserted in output, not asserted via bare `assert` in production path — use `ContractViolation`)

## Decisions (resolved)

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | Scope = harden existing 4 sets (SET_01..04) + add 4 new domain sets (SET_05..08) | User selected Option B; addresses SPRINT S10 DOD (zero leakage, 100% citation grounding) and current asymmetry/small-size weaknesses |
| 2 | New sets: SET_05_UMA_GOVERNANCE, SET_06_PID_REGISTRY, SET_07_INTRANET_PACKETS, SET_08_GONIOMETRIC_DESCRIPTORS | Maps to existing module functions (UMA threshold 0.78, cluster PID registry, 128B KPKT pack/unpack, goniometric sin²+cos²==1 descriptors) |
| 3 | SET_04 gets an eval split; SET_02/03/04 grown to >=5 examples each (train+eval) | Removes train-only asymmetry; meets minimum fine-tuning set size |
| 4 | SET_01 robust to missing fact source files: synthetic cited facts fallback when `run_fact_synthesis` returns empty | `synthesize_facts` reads `reports/consistency_bot_latest.json` + `conv_fingerprint_profile_sweep.json` which may not exist |
| 5 | Each JSONL record gains `citation_ids` (List[str]), `token_count` (int), `variant_id` (Optional[str]); keep `set_id`, `split`, `prompt`, `response`, `gemma_chat_text` | User selected schema; additive fields = backward compatible |
| 6 | Keep Gemma chat template `<start_of_turn>user\n...\n<end_of_turn>\n<start_of_turn>model\n...\n<end_of_turn>` | Existing convention; matches Gemma 2B/12B chat format |
| 7 | `token_count` must respect variant prefill cap (VAR_01=48, VAR_02=96) where `variant_id` is set | Aligns with variant definitions in the same function |
| 8 | Validation assertions added to existing `test_x86_hex_vr_and_study_conclusion.py` (no new test file) | User selected existing test location |
| 9 | Output path unchanged: `REPORTS / "gemma_neurosymbolic_finetune_sets.jsonl"` | No migration needed; same contract consumers (seasonal_scrum_prompt_kb_engine.py, sovereign_openvino_oneapi_app.py) |

## Affected boundaries

- **Source:** `projects/trigonometric_hybrid_platform_framework/cluster_pid_gemma_finetune_and_mesh_ml.py`
  - `build_gemma_abstraction_variants_and_finetune_sets` (lines 290-362)
  - Helper `_gemma_turn` (line 314) — extend to emit new fields
  - `REPORTS` imported from `.fact_synthesis_engine` (line 23)
- **Test:** `tests/test_x86_hex_vr_and_study_conclusion.py` (line 241 assertion block)
- **Consumers (read-only, no change):** `projects/.../seasonal_scrum_prompt_kb_engine.py:120`, `krystal_kernel/sovereign_openvino_oneapi_app.py:1915`

## Data flow

1. `run_fact_synthesis(write=False)` → facts list (may be empty if source reports missing)
2. For each set, build rows via `_gemma_turn(set_id, split, prompt, response)` → dict with `set_id`, `split`, `prompt`, `response`, `gemma_chat_text`
3. Augment each row: `citation_ids` (fact/set IDs cited in response), `token_count` (whitespace approx of `gemma_chat_text`), `variant_id` (target variant or None)
4. Verify `train_prompts ∩ eval_prompts == ∅` across ALL sets (cross-set leakage check)
5. Write JSONL to `REPORTS / "gemma_neurosymbolic_finetune_sets.jsonl"`
6. Return summary dict including `vital_max_hp`, `sets_defined`, `total_examples`, `train_eval_disjoint_verified`, `citation_grounding_rate`, `jsonl_path`

## Failure modes & mitigations

| Failure mode | Mitigation |
|---|---|
| `run_fact_synthesis` returns 0 facts (source reports missing) → SET_01 empty | Synthetic fallback facts with `[F_SYN_...]` citation IDs |
| Train/eval leakage across sets | Cross-set `train_prompts ∩ eval_prompts == ∅` check; raise `ContractViolation` on violation |
| SET_01 citation grounding < 100% | Every SET_01 response must contain a `[F_...]` or `[SET_...]` citation; assert in test |
| `token_count` exceeds variant prefill cap | Clamp/truncate `gemma_chat_text` or flag in summary; assert `<= cap` in test when `variant_id` set |
| Malformed Gemma chat template (unbalanced turns) | `_gemma_turn` always emits matched user/model pair; assert balanced count in test |
| `VITAL_MAX_HP != 6` | `ContractViolation` guard at function entry (consistent with rest of module) |

## Validation plan

Extend the existing assertion block at `tests/test_x86_hex_vr_and_study_conclusion.py:241`:

1. `gemma["train_eval_disjoint_verified"] is True` (already asserted — keep)
2. Cross-set leakage: rebuild `train_prompts`/`eval_prompts` from the written JSONL; intersection empty
3. Each set in `sets_defined` has >= 5 total examples (train + eval)
4. SET_01 citation grounding: every SET_01 row's `response` contains `[F_` or `[SET_`
5. Gemma chat template well-formed: each `gemma_chat_text` has equal `<start_of_turn>user` / `<start_of_turn>model` counts and terminates with `<end_of_turn>`
6. `token_count` <= 48 for VAR_01-targeted rows, <= 96 for VAR_02-targeted rows (where `variant_id` set)
7. Output JSONL parses line-by-line; each record has required fields
8. `vital_max_hp == 6` in returned summary

Run: `pytest tests/test_x86_hex_vr_and_study_conclusion.py -k gemma` (or full file)

## Rollout / migration

- Additive schema fields only; consumers ignoring unknown keys unaffected
- Same output path; downstream pipelines (`seasonal_scrum_prompt_kb_engine`, `sovereign_openvino_oneapi_app`) read the same file
- No version bump needed; note change in `sets_defined` list

## Open questions (out of scope for this plan, flagged)

- None blocking. Token-count method (whitespace approx vs real Gemma tokenizer) left as approximation; note it as `token_count_method: "whitespace_approx"` in summary if a real tokenizer is unavailable.

## Ordered tasks

1. Read current `build_gemma_abstraction_variants_and_finetune_sets` + `_gemma_turn` (done during planning)
2. Extend `_gemma_turn` to accept/emit `citation_ids`, `token_count`, `variant_id`
3. Add eval split to SET_04; grow SET_02/03/04 to >=5 examples each
4. Add SET_05_UMA_GOVERNANCE, SET_06_PID_REGISTRY, SET_07_INTRANET_PACKETS, SET_08_GONIOMETRIC_DESCRIPTORS with train+eval rows
5. Add synthetic cited-fact fallback for SET_01 when `run_fact_synthesis` returns empty
6. Add cross-set leakage check + `ContractViolation` on violation; add `VITAL_MAX_HP` guard at entry
7. Compute `citation_grounding_rate` for SET_01; include in return summary
8. Write JSONL with new fields to `reports/gemma_neurosymbolic_finetune_sets.jsonl`
9. Add assertions to `tests/test_x86_hex_vr_and_study_conclusion.py` (leakage, set sizes, citation grounding, template well-formedness, token caps, vital_max_hp)
10. Run pytest; verify all assertions pass and `vital_max_hp == 6`
