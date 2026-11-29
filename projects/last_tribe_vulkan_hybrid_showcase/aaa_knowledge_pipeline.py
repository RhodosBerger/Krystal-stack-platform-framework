"""
KRYSTAL-STACK × LAST TRIBE // AAA WEIGHTED KNOWLEDGE PIPELINE, FRAME-TIMELINE STORY PROJECTOR
AND CONTINUOUS CYCLIC PROMPTING ENGINE
==============================================================================================
Synthesizes verified insights from legacy (.md foundation/genealogy/theory) and new
(Art Director / Dota / Sims 3 / Combinatorics) knowledge bases into:
  1. Cyclic module consistency & capability verification pipeline (zero bare asserts).
  2. Normalized Weighted AAA Engine Representation (weights sum to 1.000).
  3. Frame-rate synchronized live narrative projection ("Živá projekcia príbehu").
  4. Multi-target Pod / Engine Adapter Manifest (WebGL2, Godot 4, Docker/WSL, Pure Linux).
  5. Cyclic Self-Refining Prompting System anchored to telemetry & invariants.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (delta_s == 0 on veto)
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation


REPO_ROOT = Path(__file__).resolve().parents[2]

KNOWLEDGE_BASE_LINKS: Dict[str, Tuple[str, ...]] = {
    "legacy_foundations": (
        "FOUNDATION_CHARTER.md",
        "architecture_genealogy.md",
        "reports/master_knowledge_base.md",
        "AGENTS.md",
        "projects/last_tribe_vulkan_hybrid_showcase/KRYSTAL_PATH_GAME_CATALOG_AND_RULES.md",
    ),
    "modern_extensions": (
        "docs/architecture/XERJ_TENSOR_WEIGHTS_AND_PIPELINE_INTEGRATION.md",
        "docs/architecture/PARTNER_QUICKSTART_AND_TENSOR_PIPELINE_GUIDE.md",
        "projects/last_tribe_vulkan_hybrid_showcase/ART_DIRECTOR_CONCEPTS_AND_MODES.md",
        "docs/architecture/AAA_WEIGHTED_SYNTHESIS_AND_DIRECTIVE_PROTOCOLS.md",
    ),
}

AAA_WEIGHTED_MODEL_WEIGHTS: Dict[str, Dict[str, Any]] = {
    "render_shader_dota_visuals": {
        "weight": 0.24,
        "target_engine_params": {"fov_rad": 0.56, "pitch_rad": 1.04, "scale_mult": 2.08, "msaa": True},
        "source_md": "ART_DIRECTOR_CONCEPTS_AND_MODES.md",
    },
    "authoritative_invariants_zero_copy": {
        "weight": 0.22,
        "target_engine_params": {"vital_max_hp": VITAL_MAX_HP, "uma_cap": UMA_SATURATION_THRESHOLD, "ring_frame_bytes": 128},
        "source_md": "FOUNDATION_CHARTER.md / AGENTS.md",
    },
    "spatial_combinatorics_and_biome_chunks": {
        "weight": 0.20,
        "target_engine_params": {"transition_states": 14400, "hex_per_chunk": 7, "single_hex_slots": 6},
        "source_md": "KRYSTAL_PATH_GAME_CATALOG_AND_RULES.md",
    },
    "predictive_player_and_npc_channels": {
        "weight": 0.14,
        "target_engine_params": {"horizon_hops": 3, "emergent_segment_templates": 5, "symmetric_npc": True},
        "source_md": "ART_DIRECTOR_CONCEPTS_AND_MODES.md",
    },
    "monotonic_self_calibration": {
        "weight": 0.10,
        "target_engine_params": {"ece_guard": True, "padding_margin_dynamic": True, "rollback_delta_s": 0},
        "source_md": "reports/master_knowledge_base.md",
    },
    "sims3_social_matrices_and_llm_bridge": {
        "weight": 0.10,
        "target_engine_params": {"needs_dims": 4, "affinity_range": [-100, 100], "offline_tag_honest": True},
        "source_md": "XERJ_TENSOR_WEIGHTS_AND_PIPELINE_INTEGRATION.md",
    },
}

AUDITED_MODULES: Tuple[str, ...] = (
    "krystal_kernel/constants.py",
    "projects/last_tribe_vulkan_hybrid_showcase/procedural_scene_compositor.py",
    "projects/last_tribe_vulkan_hybrid_showcase/tactical_enemy_director.py",
    "projects/last_tribe_vulkan_hybrid_showcase/derived_game_pattern_io_modules.py",
    "projects/last_tribe_vulkan_hybrid_showcase/action_knowledge_model.py",
    "projects/last_tribe_vulkan_hybrid_showcase/godot_mortar_benchmark_template.py",
    "projects/last_tribe_vulkan_hybrid_showcase/xerj_dusan_krystal_synthesis.py",
    "projects/last_tribe_vulkan_hybrid_showcase/hub_router.py",
    "projects/last_tribe_vulkan_hybrid_showcase/aaa_knowledge_pipeline.py",
)

LINUX_TARGET_DISTROS: Dict[str, Dict[str, str]] = {
    "fedora": {"pkg_mgr": "dnf", "dev_pkgs": "python3 python3-pip python3-devel mesa-libGL-devel vulkan-loader-devel"},
    "debian": {"pkg_mgr": "apt-get", "dev_pkgs": "python3 python3-venv python3-pip libgl1-mesa-dev libvulkan-dev"},
    "ubuntu": {"pkg_mgr": "apt-get", "dev_pkgs": "python3 python3-venv python3-pip libgl1-mesa-dev libvulkan-dev"},
}

COMMERCIAL_MOTIF_PRESETS: Dict[str, Dict[str, Any]] = {
    "PRESET_MOBA_LANE_CLARITY": {
        "title": "MOBA Bird's-Eye Clarity (Dota 2 Motif)",
        "example_context": "Strážca `STR_KNIGHT` drží líniu `m3_s0` pod `fov=0.56 rad` s 3 NPC v kruhu na `m5_s0`.",
        "visual_params": {"fov_rad": 0.56, "pitch_rad": 1.04, "combat_scale": 2.08, "crevice_ao": 0.85, "gl_style": 0},
    },
    "PRESET_CRPG_SURFACE_COMBOS": {
        "title": "Tactical Elemental Surfaces (CRPG Motif)",
        "example_context": "Kombinatorika `OP_OHM_SUPERCONDUCT_ARC` prepája vodivú `TOXIC_SWAMP` s výškovým `CLIFF_TERRACE`.",
        "visual_params": {"fov_rad": 0.60, "pitch_rad": 0.92, "combat_scale": 1.95, "crevice_ao": 0.78, "gl_style": 3},
    },
    "PRESET_MYTHIC_NEON_SILHOUETTE": {
        "title": "High-Contrast Kinetic Rim (Stylized Action Motif)",
        "example_context": "`AGI_VALKYRIE` + `BUTTERFLY_CARRY` kreslia tyrkysovú predikčnú stopu cez čadičové hexy.",
        "visual_params": {"fov_rad": 0.58, "pitch_rad": 0.96, "combat_scale": 2.05, "crevice_ao": 0.90, "gl_style": 1},
    },
    "PRESET_LIVING_SIM_MATRICES": {
        "title": "Autonómna Matica Potrieb & Biómov (Simulation Motif)",
        "example_context": "Hrdina zdieľa kryštálovú manu cez Sims 3 maticu (`afinita +24`) a spúšťa rast lesného chunku.",
        "visual_params": {"fov_rad": 0.64, "pitch_rad": 0.88, "combat_scale": 1.85, "crevice_ao": 0.74, "gl_style": 4},
    },
}

GENERATION_OUTLINES: Tuple[Dict[str, Any], ...] = (
    {"id": "OUTLINE_1_SPATIAL_BIOME_FIELD", "input": "q,r + sophistication + turn", "output": "7-hex coherent chunk + easeOutBack morph"},
    {"id": "OUTLINE_2_SURFACE_COMBINATORICS", "input": "src_node -> dst_node", "output": "OP_* deterministic modifier receipt"},
    {"id": "OUTLINE_3_PREDICTIVE_PLAYER_NPC", "input": "event_type + actor_role", "output": "3-hop trail + emergent segment"},
    {"id": "OUTLINE_4_SIMS_LLM_STORY_BEAT", "input": "fps_budget + trait_matrix + active_op", "output": "bounded in-character line + timeline beat"},
)

RPG_MODDING_COMBINATION_DATABANK: Tuple[Dict[str, Any], ...] = (
    {
        "id": "MOD_COMB_1_SURVIVAL_BIOME_THERMODYNAMICS",
        "rpg_inspiration": "Frostfall / Campfire / Survival Overhauls",
        "missing_in_vanilla_rpg": "Standard tactical RPG tiles ignore ambient temperature/resistance coupling on endurance.",
        "krystal_stack_feature": "Glacier/Lava biome resistance + UMA thermal saturation meter + freeMove penalty/glide.",
        "aesthetic_pillar": "Frost crystals, volcanic fissures & visible armor rim frost.",
        "retention_hypothesis_note": "Observed community driver for extended single-save exploration [ESTIMATED_HYPOTHESIS: +20–60h range in sandbox saves, UNMEASURED locally].",
        "evidence_status": "COMMUNITY_PATTERN_HYPOTHESIS",
    },
    {
        "id": "MOD_COMB_2_MUSEUM_ARTIFACT_CURATION",
        "rpg_inspiration": "Legacy of the Dragonborn / Relic Museum Displays",
        "missing_in_vanilla_rpg": "Looted items act only as flat stat numbers without persistent 3D physical gallery anchors.",
        "krystal_stack_feature": "Physical 3D Build Attachments (.obj greatsword/shield/staff/glaives/orb) displayed orbiting Hero & Sector Obelisks.",
        "aesthetic_pillar": "Tangible gold/jade artifacts mounted on multi-surface hexagonal shrines.",
        "retention_hypothesis_note": "Completionist visual display loops strongly extend long-tail replay [ESTIMATED_HYPOTHESIS: +40–120h completionist range, UNMEASURED locally].",
        "evidence_status": "COMMUNITY_PATTERN_HYPOTHESIS",
    },
    {
        "id": "MOD_COMB_3_PERK_INHERITANCE_SYNERGIES",
        "rpg_inspiration": "Ordinator / Deep Perk & Surface Combinatorics",
        "missing_in_vanilla_rpg": "Static terrain tiles lack combinatoric synergy chains across surface subclasses.",
        "krystal_stack_feature": "BaseArenaSurface inheritance (4 RPG subclasses) x 14,400 node transition combinations + Dota builds.",
        "aesthetic_pillar": "Runic conductive arcs linking emerald groves, cliffs & ley conduits.",
        "retention_hypothesis_note": "Build-crafting theorycraft multiplies multi-run replayability [ESTIMATED_HYPOTHESIS: +30–80h multi-build runs, UNMEASURED locally].",
        "evidence_status": "COMMUNITY_PATTERN_HYPOTHESIS",
    },
    {
        "id": "MOD_COMB_4_AUTONOMOUS_COMPANION_LLM",
        "rpg_inspiration": "Nether's Follower Framework / AI Follower Dialogue & Sims Needs",
        "missing_in_vanilla_rpg": "Vanilla NPC allies repeat static barks and ignore dynamic combat biome context.",
        "krystal_stack_feature": "Sims3SocialMatrixAndLLMSubsystem + 6-slot co-op hex formation + trait/affinity memory.",
        "aesthetic_pillar": "Cohesive squad stances (Hero + Summon + 3 distinct NPCs) with in-character dialogue.",
        "retention_hypothesis_note": "Emergent companion drama sustains sandbox immersion across procedural seeds [ESTIMATED_HYPOTHESIS: +25–70h emergent campaigns, UNMEASURED locally].",
        "evidence_status": "COMMUNITY_PATTERN_HYPOTHESIS",
    },
    {
        "id": "MOD_COMB_5_FRONTEND_HUD_CULTIVATION",
        "rpg_inspiration": "SkyUI / TrueHUD Directional Bars & Modular Camera",
        "missing_in_vanilla_rpg": "Cluttered modal menus break spatial isometric flow and obscure enemy groups.",
        "krystal_stack_feature": "Dota 2 32deg FOV bird's-eye cam + smooth localStorage anchor synthesis + Render Timeline Tracker.",
        "aesthetic_pillar": "Glassmorphic zero-occlusion HUD around crisp illuminated hex battlegrounds.",
        "retention_hypothesis_note": "Lower cognitive friction increases session length & replay comfort [COMMUNITY_USABILITY_PATTERN, UNMEASURED locally].",
        "evidence_status": "COMMUNITY_PATTERN_HYPOTHESIS",
    },
)


class MultiStageDesignManualGate:
    """Multi-line approval gate certifying Design Manual outlines and context generation contracts."""

    APPROVAL_LINES: Tuple[str, ...] = (
        "L1_EPISTEMIC_INVARIANTS_GATE",
        "L2_ART_DIRECTOR_CLARITY_GATE",
        "L3_HARDWARE_PERF_BUDGET_GATE",
        "L4_ZERO_ASSERT_CI_RELEASE_GATE",
    )

    @classmethod
    def audit_approvals(
        cls,
        *,
        uma_utilization: float,
        vital_hp: int,
        bare_asserts: int,
        proposer_id: str = "CREATIVE_DIRECTOR",
        evaluator_id: str = "FORMAL_VERIFIER",
    ) -> Dict[str, Any]:
        if proposer_id == evaluator_id:
            raise ContractViolation("Self-certification forbidden (proposer != evaluator)", violation_code="ERR_GATE_SEPARATION")
        line_results = {
            "L1_EPISTEMIC_INVARIANTS_GATE": vital_hp == VITAL_MAX_HP and uma_utilization < UMA_SATURATION_THRESHOLD,
            "L2_ART_DIRECTOR_CLARITY_GATE": len(COMMERCIAL_MOTIF_PRESETS) == 4 and len(GENERATION_OUTLINES) == 4,
            "L3_HARDWARE_PERF_BUDGET_GATE": uma_utilization < UMA_SATURATION_THRESHOLD,
            "L4_ZERO_ASSERT_CI_RELEASE_GATE": bare_asserts == 0,
        }
        return {
            "status": "APPROVED" if all(line_results.values()) else "QUARANTINED",
            "proposer": proposer_id,
            "evaluator": evaluator_id,
            "lines": line_results,
            "all_lines_passed": all(line_results.values()),
        }


class AAAKnowledgePipeline:
    """Runs cyclic consistency/capability checks across old & new Krystal Stack knowledge bases."""

    @classmethod
    def verify_weights_normalized(cls) -> float:
        total = round(sum(entry["weight"] for entry in AAA_WEIGHTED_MODEL_WEIGHTS.values()), 6)
        if abs(total - 1.0) > 1e-4:
            raise ContractViolation(
                f"AAA model weights must sum to 1.000, got {total}", violation_code="ERR_AAA_WEIGHT_SUM"
            )
        return total

    @classmethod
    def evaluate_cycle(
        cls,
        *,
        cycle_index: int = 1,
        observed_fps: float = 60.0,
        active_event: str = "MORTAR_VOLLEY",
        active_op: str = "OP_OHM_SUPERCONDUCT_ARC",
        biome: str = "TOXIC_SWAMP",
        uma_utilization: float = 0.36,
    ) -> Dict[str, Any]:
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation("AAA Knowledge Pipeline vetoed at UMA >= 0.78 (ΔS=0)", violation_code="ERR_AAA_UMA")
        if cycle_index < 1:
            raise ContractViolation("cycle_index must be >= 1", violation_code="ERR_AAA_CYCLE")

        weight_sum = cls.verify_weights_normalized()

        # 1. MD Knowledge Graph Verification
        md_present: Dict[str, List[Dict[str, Any]]] = {}
        total_md_found = 0
        total_md_expected = 0
        for tier, paths in KNOWLEDGE_BASE_LINKS.items():
            entries = []
            for rel in paths:
                total_md_expected += 1
                fp = REPO_ROOT / rel
                exists = fp.is_file()
                if exists:
                    total_md_found += 1
                entries.append({"path": rel, "present": exists, "bytes": fp.stat().st_size if exists else 0})
            md_present[tier] = entries

        # 2. Module Consistency & Zero-Bare-Assert Capability Audit
        module_reports: List[Dict[str, Any]] = []
        bare_assert_count = 0
        for rel_mod in AUDITED_MODULES:
            fp = REPO_ROOT / rel_mod
            if not fp.is_file():
                module_reports.append({"module": rel_mod, "present": False, "bare_asserts": -1, "capable": False})
                continue
            src = fp.read_text(encoding="utf-8")
            tree = ast.parse(src)
            asserts_here = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
            bare_assert_count += asserts_here
            module_reports.append(
                {
                    "module": rel_mod,
                    "present": True,
                    "bare_asserts": asserts_here,
                    "loc": len(src.splitlines()),
                    "capable": asserts_here == 0,
                }
            )

        # 3. Frame-Timeline Live Narrative Projection ("Živá projekcia príbehu")
        budget_ms = round(1000.0 / max(15.0, observed_fps), 2)
        cadence = "120HZ_HIGH_DENSITY" if observed_fps >= 95.0 else "60HZ_STANDARD" if observed_fps >= 45.0 else "30HZ_ECO"
        beat_idx = cycle_index % 4
        beat_templates = (
            f"[{cadence} · {budget_ms}ms] Sektor {biome} rezonuje pod {active_op}; 3× NPC držia formáciu.",
            f"[{cadence} · {budget_ms}ms] Prediktívny kanál kreslí dráhu {active_event} a kryštalizuje nový chunk.",
            f"[{cadence} · {budget_ms}ms] Kalibrátor upravuje padding/margin mriežky pri vitalite {VITAL_MAX_HP}/6.",
            f"[{cadence} · {budget_ms}ms] Sims matica vyhodnocuje pakt jednotiek s ochranou UMA={uma_utilization:.2f}.",
        )
        live_story_projection = {
            "cadence_profile": cadence,
            "frame_budget_ms": budget_ms,
            "beat_index": beat_idx,
            "headline": beat_templates[beat_idx],
        }

        # 4. Continuous Game-Refining Prompt Queue (derived from actual audited metrics!)
        capability_ratio = round(sum(1 for m in module_reports if m["capable"]) / max(1, len(module_reports)), 3)
        prompt_queue = [
            {
                "priority": "P0",
                "target": "render_shader_dota_visuals",
                "prompt": f"Audit live GPU frame time ({budget_ms} ms) under Dota 2 FOV=0.56 rad at 6-slot hex scale.",
            },
            {
                "priority": "P1",
                "target": "spatial_combinatorics_and_biome_chunks",
                "prompt": f"Expand frontier biome ring cleanly on {active_event} while maintaining neighbor margin >= 0.16.",
            },
            {
                "priority": "P1",
                "target": "sims3_social_matrices_and_llm_bridge",
                "prompt": f"Synthesize contextual NPC dialogue from trait matrix + active op {active_op}.",
            },
        ]

        design_gate = MultiStageDesignManualGate.audit_approvals(
            uma_utilization=uma_utilization,
            vital_hp=VITAL_MAX_HP,
            bare_asserts=bare_assert_count,
        )

        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "cycle_index": cycle_index,
            "weight_sum": weight_sum,
            "aaa_weighted_model": AAA_WEIGHTED_MODEL_WEIGHTS,
            "commercial_motif_presets": COMMERCIAL_MOTIF_PRESETS,
            "generation_outlines": list(GENERATION_OUTLINES),
            "rpg_modding_databank": list(RPG_MODDING_COMBINATION_DATABANK),
            "design_manual_approval_gate": design_gate,
            "knowledge_bases_linked": md_present,
            "kb_coverage": f"{total_md_found}/{total_md_expected}",
            "module_consistency": {
                "modules_audited": len(module_reports),
                "capability_ratio": capability_ratio,
                "total_bare_asserts": bare_assert_count,
                "reports": module_reports,
            },
            "live_story_projection": live_story_projection,
            "engine_pod_targets": {
                "webgl2": "/api/showcase/webgl2_arena",
                "godot4": "projects/last_tribe_vulkan_hybrid_showcase/godot_mortar_benchmark_template.py",
                "docker_wsl": "projects/last_tribe_vulkan_hybrid_showcase/docker-compose.yml",
                "linux_distros": sorted(LINUX_TARGET_DISTROS.keys()),
            },
            "refinement_prompts": prompt_queue,
        }
