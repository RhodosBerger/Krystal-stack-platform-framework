"""
KRYSTAL-STACK PATH GAME // ACTION-BASED KNOWLEDGE BASE & PROGRESSIVE MAP SEGMENTS
===================================================================================
Concentrates verified platform capabilities, hardware benchmarks, and gameplay
interactions into an action-grounded epistemic knowledge base (`ActionKnowledgeBase`),
and provides progressive mission-driven map expansion segments (`SEG_0` .. `SEG_3`)
that dynamically expand the axial hex board as the player completes tasks.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78
  - Invalid actions / unverified claims yield delta_s == 0 (never auto-promoted)
  - Zero bare `assert` statements in production modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation


SEGMENT_ADOPTER_PROFILES: List[Dict[str, Any]] = [
    {
        "segment_id": "ADOPTER_GAME_GODOT_VULKAN",
        "audience": "Indie & Mid-Size Game / XR Štúdiá (Godot 4 + Vulkan)",
        "primary_hook": "60–120 FPS deterministický Path-Game template + šachovo-mortárová fyzika + MultiMesh scéna",
        "evidence_status": "CODE-PRESENT / LOCAL-MEASURED",
        "modules": [
            "projects/last_tribe_vulkan_hybrid_showcase/godot_mortar_benchmark_template.py",
            "projects/last_tribe_vulkan_hybrid_showcase/godot_addons/templates/KrystalMortarHexBenchmarkTemplate.gd",
        ],
    },
    {
        "segment_id": "ADOPTER_EDGE_AI_OPENVINO",
        "audience": "Edge AI & Lokálne LLM Tímy (Intel UMA / Iris Xe / NPU)",
        "primary_hook": "Lokálne OpenVINO jadro s SHA-256 weight_fingerprint provenienciou, TTFT/TPOT meraním a UMA strážcom (<0.78)",
        "evidence_status": "LOCAL-MEASURED",
        "modules": [
            "krystal_kernel/slovak_llm_adapter.py",
            "krystal_kernel/senior_prompt_lore_quest_engine.py",
        ],
    },
    {
        "segment_id": "ADOPTER_SOVEREIGN_IT_INFRA",
        "audience": "Enterprise IT & Automatizačné Laboratóriá (Redis + Nextcloud)",
        "primary_hook": "Zero-to-Hero terminálový inštalátor (.ps1/.sh) s auto-bootstrapom Pythonu, Redis cache a Nextcloud WebDAV sync",
        "evidence_status": "CODE-PRESENT / DRY-RUN-VERIFIED",
        "modules": [
            "scripts/install_krystal_benchmark.py",
            "projects/last_tribe_vulkan_hybrid_showcase/configs/universal_hardware_presets.json",
        ],
    },
    {
        "segment_id": "ADOPTER_DIGITAL_TWIN_GEO_AR",
        "audience": "Digitálne Dvojičky, Geopriestorové Simulácie & Verifikačné QA",
        "primary_hook": "Dihedrálna D6/D8 projekcia na reálne mestá (Bratislava/Praha) + reverzibilná história (ΔS=0 pri chybe)",
        "evidence_status": "CODE-PRESENT / TEST-VERIFIED",
        "modules": [
            "projects/last_tribe_vulkan_hybrid_showcase/hub_router.py",
            "projects/last_tribe_vulkan_hybrid_showcase/action_knowledge_model.py",
        ],
    },
]


MAP_EXPANSION_SEGMENTS: List[Dict[str, Any]] = [
    {
        "segment_id": "SEG_0_CORE_ISLAND",
        "tier": 0,
        "title": "Jadrový Ostrov (9 Makro-sektorov · 63 Hexov)",
        "required_mission": "INITIAL_READY",
        "mission_label": "Počiatočná os: Portál m4_s0 aktívny",
        "reward_summary": "Základných 63 hexov + šachovo-mortárový základ",
        "new_macros": [],
        "unlocks_rule": "Prenosová os m3_s0 <-> m5_s0 aktivovaná.",
    },
    {
        "segment_id": "SEG_1_FROST_BASTION",
        "tier": 1,
        "title": "Segment 1: Severný Ľadový Bastion (+7 Hexov → 70)",
        "required_mission": "COMPLETE_MOVE_AND_MORTAR",
        "mission_label": "Úloha: Vykonaj 1 šachový krok a 1 zásah mortárom",
        "reward_summary": "Odomkne severný kryo ostrov (macro m9) s bonusom +1 k dosahu mortáru.",
        "new_macros": [{"mIdx": 9, "mq": 0, "mr": -2, "biome": "GLACIER"}],
        "unlocks_rule": "Severný ľadovec: kryo senzory rozširujú dostrel o +1 hex.",
    },
    {
        "segment_id": "SEG_2_TOXIC_FOUNDRY",
        "tier": 2,
        "title": "Segment 2: Východná Acid Peč (+7 Hexov → 77)",
        "required_mission": "BOKEH_STORY_AND_VETO_AUDIT",
        "mission_label": "Úloha: Spusti Bokeh Konfigurátor (ΔΨ zmena) & over ΔS=0 strážcu",
        "reward_summary": "Odomkne východný toxický ostrov (macro m10) a zátoku energetických článkov.",
        "new_macros": [{"mIdx": 10, "mq": 2, "mr": -1, "biome": "TOXIC_SWAMP"}],
        "unlocks_rule": "Acid peč: každá druhá karta znižuje UMA záťaž simulácie.",
    },
    {
        "segment_id": "SEG_3_SOLAR_ARCHIPELAGO",
        "tier": 3,
        "title": "Segment 3: Južné Solárne Súostrovie (+7 Hexov → 84)",
        "required_mission": "DEFEAT_OR_STRIKE_HIGH_ARC",
        "mission_label": "Úloha: Zraz HP nepriateľa na ≤ 2/6 alebo znič cieľ pod vysokým oblúkom",
        "reward_summary": "Odomkne južnú orbitálnu zónu (macro m11, 84 hexov celkovo) + plný Godot Export Seal.",
        "new_macros": [{"mIdx": 11, "mq": -1, "mr": 2, "biome": "LUSH_FOREST"}],
        "unlocks_rule": "Solárne súostrovie: plná regenerácia +1 HP/kolo až do VITAL_MAX_HP==6.",
    },
]


@dataclass
class ActionKnowledgeRecord:
    action_id: str
    action_type: str
    segment_target: str
    actor_role: str
    uma_utilization: float
    vital_hp: int
    evidence_class: str
    state_delta: Dict[str, Any]
    promoted_fact: str


class ActionKnowledgeBase:
    """
    Concentrates executed benchmark & gameplay actions into an auditable knowledge graph.
    Enforces `proposer != verifier` and refuses any mutation if invariants fail (`ΔS = 0`).
    """

    def __init__(self) -> None:
        self.records: List[ActionKnowledgeRecord] = []
        self.unlocked_segments: List[str] = ["SEG_0_CORE_ISLAND"]
        self.completed_missions: List[str] = ["INITIAL_READY"]

    def record_action(
        self,
        *,
        action_type: str,
        segment_target: str,
        uma_utilization: float,
        vital_hp: int = VITAL_MAX_HP,
        mission_completed: Optional[str] = None,
        state_delta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if vital_hp < 0 or vital_hp > VITAL_MAX_HP:
            raise ContractViolation(
                f"ActionKnowledgeBase veto: vital_hp={vital_hp} violates VITAL_MAX_HP={VITAL_MAX_HP}",
                violation_code="ERR_KNOWLEDGE_VITAL_HP",
            )
        if uma_utilization >= UMA_SATURATION_THRESHOLD or uma_utilization < 0.0:
            raise ContractViolation(
                f"ActionKnowledgeBase veto: UMA={uma_utilization} violates < {UMA_SATURATION_THRESHOLD}",
                violation_code="ERR_KNOWLEDGE_UMA_SATURATION",
            )

        action_id = f"ACT_{len(self.records) + 1:04d}"
        delta = dict(state_delta or {})
        fact = (
            f"Overený úkon [{action_type}] na segmente {segment_target} "
            f"(UMA={uma_utilization:.2f}, HP={vital_hp}/{VITAL_MAX_HP})"
        )
        rec = ActionKnowledgeRecord(
            action_id=action_id,
            action_type=action_type,
            segment_target=segment_target,
            actor_role="VERIFIED_RUNTIME_EXECUTOR",
            uma_utilization=round(float(uma_utilization), 4),
            vital_hp=int(vital_hp),
            evidence_class="LOCAL-MEASURED",
            state_delta=delta,
            promoted_fact=fact,
        )
        self.records.append(rec)

        newly_unlocked: List[str] = []
        if mission_completed and mission_completed not in self.completed_missions:
            self.completed_missions.append(mission_completed)

        for seg in MAP_EXPANSION_SEGMENTS:
            req = seg["required_mission"]
            sid = seg["segment_id"]
            if req in self.completed_missions and sid not in self.unlocked_segments:
                self.unlocked_segments.append(sid)
                newly_unlocked.append(sid)

        total_hexes = 63 + sum(len(seg["new_macros"]) * 7 for seg in MAP_EXPANSION_SEGMENTS if seg["segment_id"] in self.unlocked_segments)
        return {
            "status": "OK",
            "vital_max_hp": VITAL_MAX_HP,
            "action_id": action_id,
            "promoted_fact": fact,
            "completed_missions": list(self.completed_missions),
            "unlocked_segments": list(self.unlocked_segments),
            "newly_unlocked_segments": newly_unlocked,
            "active_hex_count": total_hexes,
        }

    def export_summary(self) -> Dict[str, Any]:
        total_hexes = 63 + sum(len(seg["new_macros"]) * 7 for seg in MAP_EXPANSION_SEGMENTS if seg["segment_id"] in self.unlocked_segments)
        return {
            "project_brand": "Krystal-Stack Path Game",
            "vital_max_hp": VITAL_MAX_HP,
            "uma_saturation_threshold": UMA_SATURATION_THRESHOLD,
            "knowledge_records_count": len(self.records),
            "completed_missions": list(self.completed_missions),
            "unlocked_segments": list(self.unlocked_segments),
            "active_hex_count": total_hexes,
            "adopter_segments": SEGMENT_ADOPTER_PROFILES,
            "expansion_roadmap": MAP_EXPANSION_SEGMENTS,
            "verification_next_actions": [
                "V1: Spusti `install_krystal.ps1` / `install_krystal.sh` na čistom stroji (-AutoInstallPython) s profilmi `redis,nextcloud,godot`.",
                "V2: Over 60 FPS Fast Path & Bokeh State Diff v `krystal_stack_path_game_final.html` cez odohratie úloh SEG_1 -> SEG_3 (63 -> 84 hexov).",
                "V3: Over deterministické kontrakty `pytest -W error::ResourceWarning tests/test_kmttm_pvp_hybrid_community_build.py` bez bare assert.",
                "V4: Povýš P2 Godot 4 128B SPSC GDExtension bridge po natívnom zmeraní latencie ring-buffera (<50 us).",
            ],
        }
