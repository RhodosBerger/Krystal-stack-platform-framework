#!/usr/bin/env python3
"""
Tests for SMEF Three-Space Causal Execution Core (`krystal_kernel/smef_three_space.py`),
Lost Heaven Convoy Scenarios (`lost_heaven_scenarios.py`), and SMEF Benchmark.
Covers all 12 adversarial vectors (ATK-01..ATK-12), DecisionDebt fairness, N_trip
quarantine rerouting, live HTTP endpoints, and zero bare asserts in new modules.
"""

from __future__ import annotations

import ast
import http.server
import json
import math
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pytest

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from krystal_kernel.smef_three_space import (
    AuthoritySpaceCoordinator,
    BranchCandidate,
    CausalGovernor,
    CausalSlackFilter,
    FeasibilitySpaceGate,
    FeasibleSetToken,
    KslCompilationTicket,
    NormalizedVector3D,
    PhysicalVector3D,
    TrustKeyProvider,
    T12MeasurementReceipt,
    VectorT12ResidualSpec,
    select_exact_bounded_knapsack,
    select_feasible_greedy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_smef_v3_1_twelve_adversarial_vectors() -> None:
    """Executes all 12 counter-verified adversarial break attempts against smef_three_space."""
    defeated = 0
    trust_key = TrustKeyProvider(b"krystal-v3-1-ephemeral-session-key")
    spec = VectorT12ResidualSpec(
        i_plus_tolerances={"temp_c": 2.0, "latency_us": 50.0},
        i_zero_keys=frozenset({"vital_hp_violation", "ledger_drift"}),
    )

    # ATK-01: NaN in I_+
    with pytest.raises(ContractViolation):
        spec.evaluate_vector_residual(
            {"temp_c": float("nan"), "latency_us": 0.1, "vital_hp_violation": 0.0, "ledger_drift": 0.0}
        )
    defeated += 1

    # ATK-02: Inf in I_0 & NaN tolerance
    with pytest.raises(ContractViolation):
        spec.evaluate_vector_residual(
            {"temp_c": 0.5, "latency_us": 0.1, "vital_hp_violation": float("inf"), "ledger_drift": 0.0}
        )
    with pytest.raises(ContractViolation):
        VectorT12ResidualSpec(i_plus_tolerances={"temp_c": float("nan")}, i_zero_keys=frozenset())
    defeated += 1

    # ATK-03: Zero-tolerance micro-smuggling
    ok, rho_auth = spec.evaluate_vector_residual(
        {"temp_c": 0.01, "latency_us": 0.1, "vital_hp_violation": 1e-7, "ledger_drift": 0.0}
    )
    assert ok is False and math.isinf(rho_auth)
    defeated += 1

    # ATK-04: Explicit separation of rho_auth (+inf) and rho_learn (rho_learning_cap)
    gov = CausalGovernor(ewma_gamma=0.8, n_trip=3, rho_learning_cap=2.5)
    passed, r_auth, r_learn, _, _ = gov.record_t12_vector_outcome(
        "LATENCY_CRITICAL",
        "ROW_MISS",
        "T_cap_test",
        {"temp_c": 0.1, "latency_us": 1.0, "vital_hp_violation": 1.0, "ledger_drift": 0.0},
        spec,
    )
    assert passed is False and math.isinf(r_auth) and r_learn == 2.5
    defeated += 1

    # ATK-05: Welford high-variance collapse of SpeculationHorizon to 0
    gov_osc = CausalGovernor(ewma_gamma=0.8, n_trip=5)
    for r_val in (0.1, 1.95, 0.1, 1.95):
        gov_osc.record_t12_vector_outcome(
            "LATENCY_CRITICAL",
            "ROW_MISS",
            "T_osc",
            {"temp_c": r_val, "latency_us": 5.0, "vital_hp_violation": 0.0, "ledger_drift": 0.0},
            spec,
        )
    assert gov_osc.compute_horizon("LATENCY_CRITICAL", "ROW_MISS", "T_osc", lipschitz_l=1.3) == 0
    defeated += 1

    # ATK-06: CausalSlackFilter blocks PREFETCH under ROW_MISS and memory under SCANOUT
    slack_filter = CausalSlackFilter()
    q_avail = PhysicalVector3D(100.0, 100.0, 100.0)
    s_raw = NormalizedVector3D(0.6, 0.6, 0.6)
    _, b_rm = slack_filter.compute_effective_budget(q_avail, s_raw, "ROW_MISS", "PREFETCH", "SHADOW_COMPUTE", 0.40, 50.0)
    _, b_sc = slack_filter.compute_effective_budget(q_avail, s_raw, "ROW_MISS", "LAYOUT_COMPACT", "SCANOUT", 0.40, 50.0)
    assert b_rm.memory_kb == 0.0 and b_sc.memory_kb == 0.0
    defeated += 1

    # ATK-07: Quarantine hard barrier before FeasibilitySpaceGate admission
    gov_q = CausalGovernor(ewma_gamma=0.8, n_trip=2)
    for _ in range(2):
        gov_q.record_t12_vector_outcome(
            "BALANCED",
            "NONE",
            "T_quarantined",
            {"temp_c": 5.0, "latency_us": 10.0, "vital_hp_violation": 0.0, "ledger_drift": 0.0},
            spec,
        )
    live_hashes = ("T_quarantined", "base_1", "comp_1", "inv_1", "hw_1")
    ticket_q = KslCompilationTicket.issue(trust_key, *live_hashes)
    cand_q = BranchCandidate(
        "B_quar",
        "T_quarantined",
        "LAYOUT_COMPACT",
        1,
        1.1,
        PhysicalVector3D(10.0, 10.0, 10.0),
        80.0,
        2.0,
        0.99,
        9.0,
        ticket_q,
        live_hashes,
    )
    f_tok = FeasibilitySpaceGate.construct_feasible_future_set(
        [cand_q], gov_q, slack_filter, trust_key, "BALANCED", "NONE", "SHADOW_COMPUTE", q_avail, s_raw, 0.3, 50.0
    )
    assert len(f_tok.admitted) == 0
    defeated += 1

    # ATK-08: Forged FeasibleSetToken
    with pytest.raises(ContractViolation):
        FeasibleSetToken("BALANCED", "NONE", q_avail, q_avail, ())
    defeated += 1

    # ATK-09: Forged ticket HMAC & TOCTOU drift
    forged_t = KslCompilationTicket(*live_hashes, pass_mask=0x3F, delta_q_active_batch=0, hmac_digest="aa" * 32)
    with pytest.raises(ContractViolation):
        forged_t.verify_at_time_of_use(trust_key, *live_hashes)
    with pytest.raises(ContractViolation):
        ticket_q.verify_at_time_of_use(trust_key, "T_quarantined", "base_1", "COMP_DRIFT", "inv_1", "hw_1")
    defeated += 1

    # ATK-10 & ATK-11: Cross-branch receipt swap & one-time nonce replay
    coord = AuthoritySpaceCoordinator(trust_key)
    hashes_a = ("T_A", "base_1", "comp_1", "inv_1", "hw_1")
    hashes_b = ("T_B", "base_1", "comp_1", "inv_1", "hw_1")
    cand_a = BranchCandidate(
        "Branch_A", "T_A", "LAYOUT_COMPACT", 1, 1.1, PhysicalVector3D(10.0, 10.0, 10.0),
        50.0, 2.0, 0.9, 1.0, KslCompilationTicket.issue(trust_key, *hashes_a), hashes_a
    )
    cand_b = BranchCandidate(
        "Branch_B", "T_B", "LAYOUT_COMPACT", 1, 1.1, PhysicalVector3D(10.0, 10.0, 10.0),
        50.0, 2.0, 0.9, 1.0, KslCompilationTicket.issue(trust_key, *hashes_b), hashes_b
    )
    st_a, perm_a = coord.evaluate_pre_actuation_region(cand_a, 42, "tx_1", True, "BLANKING", True, True, q_avail)
    st_b, perm_b = coord.evaluate_pre_actuation_region(cand_b, 42, "tx_2", True, "BLANKING", True, True, q_avail)
    assert st_a == "AUTHORIZE_ACTUATION" and perm_a is not None
    assert st_b == "AUTHORIZE_ACTUATION" and perm_b is not None
    rec_b = T12MeasurementReceipt.issue(
        trust_key, perm_b, {"temp_c": 0.2, "latency_us": 5.0, "vital_hp_violation": 0.0, "ledger_drift": 0.0}, True
    )
    with pytest.raises(ContractViolation):
        coord.evaluate_authoritative_commit_region(perm_a, rec_b, spec)
    defeated += 1

    assert coord.evaluate_authoritative_commit_region(perm_b, rec_b, spec) == "COMMIT_AUTHORITATIVE"
    with pytest.raises(ContractViolation):
        coord.evaluate_authoritative_commit_region(perm_b, rec_b, spec)
    defeated += 1

    # ATK-12: Invalid T7 phase & SCANOUT gate
    with pytest.raises(ContractViolation):
        coord.evaluate_pre_actuation_region(cand_a, 43, "tx_3", True, "COMMIT", True, True, q_avail)
    st_scan, perm_scan = coord.evaluate_pre_actuation_region(
        cand_a, 43, "tx_3", True, "SCANOUT", True, True, q_avail
    )
    assert st_scan == "READY_HOLD" and perm_scan is None
    defeated += 1

    assert defeated == 12


def test_lost_heaven_convoy_quarantine_reroute_and_decision_debt() -> None:
    """Verify LostHeavenConvoySession: DecisionDebt, N_trip quarantine, auto-reroute & IRREVERSIBLE hold."""
    from projects.last_tribe_vulkan_hybrid_showcase.lost_heaven_scenarios import LostHeavenConvoySession

    sess = LostHeavenConvoySession(n_trip=3)

    # Run 1: Nominal dispatch chooses PRIMARY_CENTRAL_CORRIDOR, BACKUP accumulates DecisionDebt,
    # and SpeculationHorizon bounds lookahead to safe prefix stops under prior uncertainty.
    r1 = sess.dispatch_convoy_horizon(mcp_cause="BALANCED_NOMINAL", t7_phase="SHADOW_COMPUTE", uma_utilization=0.34)
    assert r1["chosen_route"] == "PRIMARY_CENTRAL_CORRIDOR"
    assert r1["horizon_allowed"] == 2 and r1["horizon_executed"] == 2
    assert r1["disposition"] == "COMMIT_AUTHORITATIVE"
    assert r1["session_telemetry"]["decision_debt"]["BACKUP_FOUNDRY_BYPASS"] > 0.0

    # IRREVERSIBLE_PHYSICAL district (harbor_docks) must stay READY_HOLD outside T7=BLANKING
    r_dock = sess.step_district(district_id="harbor_docks", t7_phase="SHADOW_COMPUTE", action="step")
    assert r_dock["state"]["authority_disposition"] == "READY_HOLD"

    # Inject consecutive T12 mismatches until PRIMARY trips N_trip=3 quarantine
    quarantined_list: list[str] = []
    for _ in range(6):
        r_fail = sess.dispatch_convoy_horizon(
            mcp_cause="ROW_MISS",
            t7_phase="BLANKING",
            uma_utilization=0.34,
            residual_by_district={"little_italy": 4.9},
            tolerance_c=2.0,
        )
        assert r_fail["disposition"] == "HOLD_AUTH_AND_COMPENSATE"
        quarantined_list = r_fail["session_telemetry"]["quarantined_topologies"]
        if len(quarantined_list) >= 1:
            break

    assert len(quarantined_list) >= 1

    # Next dispatch under ROW_MISS must automatically reroute to the healthy non-quarantined route
    r_reroute = sess.dispatch_convoy_horizon(mcp_cause="ROW_MISS", t7_phase="BLANKING", uma_utilization=0.34)
    assert r_reroute["chosen_route"] is not None
    assert r_reroute["chosen_topology"] not in quarantined_list
    assert r_reroute["disposition"] == "COMMIT_AUTHORITATIVE"


def test_lost_heaven_convoy_http_and_benchmark() -> None:
    """Verify live HTTP convoy/mismatch/reset endpoints, benchmark, and zero bare asserts."""
    from benchmarks.smef_lost_heaven_benchmark import run_smef_lost_heaven_benchmark
    from projects.last_tribe_vulkan_hybrid_showcase import hub_router

    # Check zero bare asserts across all new modules
    for rel in (
        "krystal_kernel/smef_three_space.py",
        "projects/last_tribe_vulkan_hybrid_showcase/lost_heaven_hybrid.py",
        "projects/last_tribe_vulkan_hybrid_showcase/lost_heaven_scenarios.py",
        "benchmarks/smef_lost_heaven_benchmark.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    # Benchmark check (120 trials)
    bench = run_smef_lost_heaven_benchmark(num_trials=120, seed=7)
    assert bench["status"] == "OK"
    assert bench["vital_max_hp"] == VITAL_MAX_HP
    assert bench["zero_auth_corruptions"] is True
    assert bench["b3_quarantine_tripped"] is True
    assert bench["regimes"]["B4"]["admitted_rate"] == 0.0
    assert bench["regimes"]["B2"]["median_us"] < bench["regimes"]["B1"]["median_us"]

    # Live HTTP convoy & reset test
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def send_json(self, data: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def send_text(self, text: str, content_type: str = "text/html; charset=utf-8", status: int = 200) -> None:
            raw = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            hub_router.handle_showcase_request(self, "GET")

        def do_POST(self) -> None:
            hub_router.handle_showcase_request(self, "POST")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        req_reset = urllib.request.Request(
            f"{base}/api/showcase/lost_heaven_api",
            data=json.dumps({"action": "reset"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_reset, timeout=5.0) as resp:
            reset_body = json.loads(resp.read().decode("utf-8"))
        assert reset_body["status"] == "OK"

        req_convoy = urllib.request.Request(
            f"{base}/api/showcase/lost_heaven_api",
            data=json.dumps(
                {"action": "dispatch_convoy", "mcp_cause": "BALANCED_NOMINAL", "t7_phase": "BLANKING"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_convoy, timeout=5.0) as resp:
            convoy_body = json.loads(resp.read().decode("utf-8"))
        assert convoy_body["status"] == "OK"
        assert convoy_body["chosen_route"] == "PRIMARY_CENTRAL_CORRIDOR"
        assert convoy_body["disposition"] == "COMMIT_AUTHORITATIVE"

        # Dual-Meaning Game Modes GET & Shadow Preview / Paywall Guard POST
        with urllib.request.urlopen(f"{base}/api/showcase/dual_game_modes", timeout=5.0) as resp:
            dm_body = json.loads(resp.read().decode("utf-8"))
        assert dm_body["status"] == "OK" and dm_body["validation"]["mode_count"] == 5

        req_prev = urllib.request.Request(
            f"{base}/api/showcase/dual_game_modes",
            data=json.dumps({"teaser_item_id": "SET_SALIERI_ARMORED_CONVOY", "action": "shadow_preview"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_prev, timeout=5.0) as resp:
            prev_body = json.loads(resp.read().decode("utf-8"))
        assert prev_body["disposition"] == "TEASER_PREVIEW_ONLY" and prev_body["campaign_delta_s"] == 0

        req_lock = urllib.request.Request(
            f"{base}/api/showcase/dual_game_modes",
            data=json.dumps({"teaser_item_id": "SET_SALIERI_ARMORED_CONVOY", "action": "equip_campaign"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_lock, timeout=5.0)
        try:
            assert exc_info.value.code == 400
            veto = json.loads(exc_info.value.read().decode("utf-8"))
            assert veto["status"] == "VETO" and veto["delta_s"] == 0
        finally:
            exc_info.value.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_dual_game_modes_schema_and_entitlement_guard() -> None:
    """Verify Dual-Meaning Game Modes schema, Plane A/B isomorphism, and deferred pricing gate."""
    from projects.last_tribe_vulkan_hybrid_showcase.dual_game_modes import (
        DUAL_GAME_MODES_SPEC,
        resolve_demo_teaser_action,
        validate_dual_modes_schema,
    )

    val = validate_dual_modes_schema()
    assert val["status"] == "OK" and val["mode_count"] == 5 and val["sovereign_ip_clean"] is True
    for mode in DUAL_GAME_MODES_SPEC["modes"]:
        assert mode["plane_a_gameplay"]["title"]
        assert mode["plane_b_system_kernel"]["verified_invariant"]
        assert mode["entitlement_teaser"]["campaign_delta_s_on_preview"] == 0

    # Entitled with DLC_01 unlocks SET_SALIERI_ARMORED_CONVOY
    eq_ok = resolve_demo_teaser_action(
        teaser_item_id="SET_SALIERI_ARMORED_CONVOY",
        action="equip_campaign",
        owned_dlc_packs=["DLC_00_BASE_CANONICAL_WAVE", "DLC_01_HORIZON_CROSSING_PACK"],
    )
    assert eq_ok["disposition"] == "EQUIPPED_AUTHORITATIVE" and eq_ok["campaign_delta_s"] == 1

    # Unauthorized full-version equip raises ContractViolation (Delta S = 0)
    with pytest.raises(ContractViolation):
        resolve_demo_teaser_action(teaser_item_id="GAUNTLET_OMNI_HORIZON_TRIAL", action="equip_campaign")
    with pytest.raises(ContractViolation):
        resolve_demo_teaser_action(teaser_item_id="SET_SALIERI_ARMORED_CONVOY", uma_utilization=0.81)


def test_future_scene_precache_supersampling_sensor_and_forward_deps() -> None:
    """Verify storyline scene precaching, symplectic supersampling sensor, and forward dependency collapse."""
    from projects.last_tribe_vulkan_hybrid_showcase import hub_router
    from projects.last_tribe_vulkan_hybrid_showcase.future_scene_sensor_bridge import (
        FutureSceneSensorBridge,
        UnknownFrameSlot,
    )

    bridge = FutureSceneSensorBridge()
    slot_id = "E7_BRIDGE_THERMAL"
    bridge.register_forward_dependency(slot_id, "NoirWetAsphaltShader", "SCENE_PRECACHE", "SHADOW_PURE", 2.0)
    bridge.register_forward_dependency(slot_id, "HarborDocksActuator", "ACTUATION", "IRREVERSIBLE_PHYSICAL", 1.5)

    slot = UnknownFrameSlot(
        slot_id=slot_id,
        dimension="Celsius",
        allowed_range=(58.0, 66.0),
        current_measured_anchor=60.0,
        predicted_target=62.0,
        confidence=0.88,
    )
    # 1. SCANOUT holds supersampling & precache
    scan_res = bridge.precache_story_and_sample_sensor(slot=slot, t7_phase="SCANOUT", uma_utilization=0.34)
    assert scan_res["disposition"] == "SCANOUT_READY_HOLD" and scan_res["supersampled_frames_count"] == 0

    # 2. SHADOW_COMPUTE runs symplectic + Halton 2x supersampling and stages shadow consumers
    prep_res = bridge.precache_story_and_sample_sensor(
        slot=slot, t7_phase="SHADOW_COMPUTE", uma_utilization=0.34, supersample_factor=2
    )
    assert prep_res["disposition"] == "SHADOW_SUPERSAMPLED_AND_PRECACHED"
    assert prep_res["epistemic_class"] == "PREDICTED_INTERPOLATED"
    assert prep_res["jacobian_verified"] is True
    assert prep_res["supersampled_frames_count"] >= 4
    assert prep_res["throughput_multiplier"] > 1.0
    readiness = {d["consumer_id"]: d["pre_materialization_state"] for d in prep_res["dependent_readiness"]}
    assert readiness["NoirWetAsphaltShader"] == "STAGED_IN_SHADOW_CACHE"
    assert readiness["HarborDocksActuator"] == "BLOCKED_WAIT_FOR_MEASURED"

    # 3. Materialization within tolerance -> releases forward dependents
    mat_ok = bridge.materialize_sensor_output(slot_id=slot_id, measured_value=62.4)
    assert mat_ok["authority_verdict"] == "COMMIT_AUTHORITATIVE" and mat_ok["authoritative_delta_s"] == 1
    outcomes_ok = {d["consumer_id"]: d["action"] for d in mat_ok["dependent_outcomes"]}
    assert outcomes_ok["NoirWetAsphaltShader"] == "RELEASED_FROM_SHADOW_CACHE"
    assert outcomes_ok["HarborDocksActuator"] == "RELEASED_FROM_SHADOW_CACHE"

    # 4. Materialization mismatch -> discards dependents with Delta S == 0
    bridge.precache_story_and_sample_sensor(slot=slot, t7_phase="SHADOW_COMPUTE", uma_utilization=0.34, supersample_factor=2)
    mat_bad = bridge.materialize_sensor_output(slot_id=slot_id, measured_value=65.9)
    assert mat_bad["authority_verdict"] == "HOLD_AUTH_AND_COMPENSATE" and mat_bad["authoritative_delta_s"] == 0
    assert all(d["action"] == "DISCARDED_DELTA_S_ZERO" for d in mat_bad["dependent_outcomes"])

    # 5. UMA >= 0.78 & NaN guard -> ContractViolation
    with pytest.raises(ContractViolation):
        bridge.precache_story_and_sample_sensor(slot=slot, uma_utilization=0.81)
    with pytest.raises(ContractViolation):
        UnknownFrameSlot("BAD", "C", (0.0, 10.0), 1.0, float("nan"), 0.5)

    # 6. Router token & zero bare assert check
    router_text = Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")
    assert "/api/showcase/future_scene_sensor" in router_text
    bridge_tree = ast.parse(
        Path("projects/last_tribe_vulkan_hybrid_showcase/future_scene_sensor_bridge.py").read_text(encoding="utf-8")
    )
    assert [n for n in ast.walk(bridge_tree) if isinstance(n, ast.Assert)] == []


def test_procedural_sector_generator_cyclic_layers_and_invariants() -> None:
    """Verify quest-driven procedural sectors, generative hex plates, and contiguous travel roads."""
    from projects.last_tribe_vulkan_hybrid_showcase import hub_router
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_sector_generator import (
        generate_procedural_sector,
        hex_axial_distance,
    )

    s0 = generate_procedural_sector(sector_id="SEC_LOST_HEAVEN_01", traversal_index=0)
    s1 = generate_procedural_sector(sector_id="SEC_LOST_HEAVEN_02", traversal_index=1)
    assert s0["constitutional_invariants"]["vital_max_hp"] == 6
    assert s0["constitutional_invariants"]["total_uma_utilization"] < 0.78
    assert s0["layout_bounds"]["base_margin"] != s1["layout_bounds"]["base_margin"]
    assert s0["layer_instances"][0]["template_layer_id"] != s1["layer_instances"][0]["template_layer_id"]
    assert s0["layer_instances"][0]["transform"]["story_variant"] != s1["layer_instances"][0]["transform"]["story_variant"]

    # Hex plates & meaningful contiguous travel roads
    assert len(s0["hex_plates"]) >= 6
    assert len(s0["travel_roads"]) >= 3
    plate_coords = {tuple(p["coord_qr"]): p for p in s0["hex_plates"]}
    for q in s0["distributed_quests"]:
        assert tuple(q["coord_qr"]) in plate_coords
        assert plate_coords[tuple(q["coord_qr"])]["plate_purpose"] == "QUEST_HUB"

    for road in s0["travel_roads"]:
        assert road["connectivity_verified"] is True
        wps = [tuple(c) for c in road["hex_waypoints"]]
        assert len(wps) >= 2
        for i in range(len(wps) - 1):
            assert hex_axial_distance(wps[i], wps[i + 1]) == 1
            assert wps[i] in plate_coords and wps[i + 1] in plate_coords

    # Determinism & ContractViolation checks
    assert generate_procedural_sector(sector_id="SEC_LOST_HEAVEN_01", traversal_index=0) == s0
    assert len(s0["atypical_quest_structures"]) == len(s0["distributed_quests"])
    for st in s0["atypical_quest_structures"]:
        assert st["epistemic_class"] == "MODEL_OUTPUT"
        assert st["connectivity_verified"] is True
        assert tuple(st["focal_hex_qr"]) in plate_coords
    assert s0["atypical_quest_structures"][0]["archetype_topology"] != s1["atypical_quest_structures"][0]["archetype_topology"]
    with pytest.raises(ContractViolation):
        generate_procedural_sector(sector_id="BAD_ID", traversal_index=0)
    assert "/api/showcase/procedural_sector" in Path("projects/last_tribe_vulkan_hybrid_showcase/hub_router.py").read_text(encoding="utf-8")


def test_geodetic_real_map_adventure_biomes_and_crafting() -> None:
    """Verify Google Maps real-city biomes, travel-scaled gathering, and combat crafting contracts."""
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_sector_generator import (
        compute_travel_discovery_chance,
        craft_combat_item,
        gather_materials_along_travel,
        generate_geodetic_adventure_biome,
        hex_axial_distance,
    )

    seen_biomes = set()
    for city in ("bratislava_castle_danube", "praha_old_town", "tokyo_shibuya_scramble"):
        biome = generate_geodetic_adventure_biome(city_key=city, traversal_index=0)
        anchor = biome["geodetic_biome_anchor"]
        assert anchor["source_city_key"] == city
        assert len(anchor["subliminal_street_echoes"]) >= 1
        seen_biomes.add(anchor["biome_archetype"])
        plate_coords = {tuple(p["coord_qr"]) for p in biome["hex_plates"]}
        assert all(road["connectivity_verified"] is True for road in biome["travel_roads"])
        for road in biome["travel_roads"]:
            wps = [tuple(c) for c in road["hex_waypoints"]]
            for idx in range(len(wps) - 1):
                assert hex_axial_distance(wps[idx], wps[idx + 1]) == 1
                assert wps[idx] in plate_coords and wps[idx + 1] in plate_coords
    assert len(seen_biomes) == 3

    with pytest.raises(ContractViolation):
        generate_geodetic_adventure_biome(city_key="unknown_city")

    # Discovery probability strictly increases with travel distance (capped at 0.95)
    c0 = compute_travel_discovery_chance(0.40, 0)
    c4 = compute_travel_discovery_chance(0.40, 4)
    c9 = compute_travel_discovery_chance(0.40, 9)
    assert c0 < c4 <= c9 <= 0.95

    sector = generate_geodetic_adventure_biome(city_key="bratislava_castle_danube", traversal_index=1)
    node = sector["resource_nodes"][0]
    g_res = gather_materials_along_travel(
        sector_manifest=sector,
        node_id=node["node_id"],
        travel_distance_hex=8,
        inventory={"ore": 1, "herb": 2, "relic": 1},
    )
    assert g_res["vital_max_hp"] == 6
    assert g_res["effective_drop_chance"] > node["base_drop_chance"]
    if g_res["found"]:
        with pytest.raises(ContractViolation):
            gather_materials_along_travel(
                sector_manifest=sector,
                node_id=node["node_id"],
                travel_distance_hex=2,
            )

    with pytest.raises(ContractViolation):
        gather_materials_along_travel(
            sector_manifest=sector,
            node_id=node["node_id"],
            travel_distance_hex=2,
            uma_utilization=0.79,
        )

    crafted_sword = craft_combat_item(
        recipe_id="TATRA_SWORD",
        inventory={"ore": 2, "herb": 1, "relic": 1},
        hero_hp=5,
    )
    assert crafted_sword["usable_in_combat"] is True
    assert crafted_sword["combat_effect"]["dmg_bonus"] == 1
    assert crafted_sword["inventory"]["ore"] == 1
    assert crafted_sword["inventory"]["relic"] == 0

    # Healing item enforces VITAL_MAX_HP == 6
    crafted_elixir = craft_combat_item(
        recipe_id="FAIRY_ELIXIR",
        inventory={"ore": 0, "herb": 2, "relic": 0},
        hero_hp=5,
    )
    assert crafted_elixir["hero_hp_after"] == 6

    with pytest.raises(ContractViolation):
        craft_combat_item(recipe_id="TATRA_SWORD", inventory={"ore": 0, "relic": 0})


def test_aesthetic_synthesis_and_unexpected_ml_coordinate_protocols() -> None:
    """Verify golden-ratio aesthetics, schema keys, and unexpected ML-coordinate protocols."""
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_sector_generator import (
        generate_procedural_sector,
        hex_axial_distance,
        resolve_unexpected_ml_coordinates,
    )

    schema = json.loads(Path("schemas/procedural_sector_generator.schema.json").read_text(encoding="utf-8"))
    s0 = generate_procedural_sector(sector_id="SEC_LOST_HEAVEN_01", traversal_index=0)
    for req_key in schema["required"]:
        assert req_key in s0

    aes = s0["aesthetic_synthesis"]
    assert abs(aes["golden_ratio_target"] - 1.61803398875) < 1e-6
    assert 0.0 <= aes["margin_m"] <= 0.65
    assert 0.0 <= aes["padding_ratio"] <= 0.35
    assert 0.0 <= aes["overall_aesthetic_score"] <= 1.0
    assert aes["aesthetic_gate_passed"] is True

    existing = [(int(p["coord_qr"][0]), int(p["coord_qr"][1])) for p in s0["hex_plates"]]
    collide_pt = (float(existing[0][0]), float(existing[0][1]))
    island_pt = (8.0, -4.0)
    oob_pt = (99.0, 99.0)

    resolved = resolve_unexpected_ml_coordinates(
        ml_pattern_coords=[collide_pt, island_pt, oob_pt],
        existing_plate_coords=existing,
        uma_utilization=0.32,
        max_safe_axial_radius=24,
        sector_id="SEC_LOST_HEAVEN_01",
    )
    summary = resolved["protocol_summary"]
    assert summary["epistemic_status"] == "PATTERN_CANDIDATE"
    assert summary["proposer_role"] != summary["evaluator_role"]
    assert summary["resolved_collision_count"] == 1
    assert summary["synthesized_bridge_count"] == 1
    assert summary["quarantined_count"] == 1
    assert [a["protocol_action"] for a in summary["protocol_actions"]] == [
        "RESOLVE_HEX_COLLISION",
        "SYNTHESIZE_BRIDGE_SPINE",
        "QUARANTINE_OUT_OF_BOUNDS",
    ]
    for road in resolved["synthesized_roads"]:
        wps = [tuple(c) for c in road["hex_waypoints"]]
        for i in range(len(wps) - 1):
            assert hex_axial_distance(wps[i], wps[i + 1]) == 1

    # NaN / Inf and UMA ceiling enforce ContractViolation (Delta S = 0)
    with pytest.raises(ContractViolation):
        resolve_unexpected_ml_coordinates(
            ml_pattern_coords=[(float("nan"), 1.0)],
            existing_plate_coords=existing,
        )
    with pytest.raises(ContractViolation):
        resolve_unexpected_ml_coordinates(
            ml_pattern_coords=[(1.0, float("inf"))],
            existing_plate_coords=existing,
        )
    with pytest.raises(ContractViolation):
        resolve_unexpected_ml_coordinates(
            ml_pattern_coords=[island_pt],
            existing_plate_coords=existing,
            uma_utilization=0.78,
        )

    for rel in (
        "projects/last_tribe_vulkan_hybrid_showcase/procedural_sector_generator.py",
        "projects/last_tribe_vulkan_hybrid_showcase/hub_router.py",
    ):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []


def test_hub_router_procedural_sector_actions() -> None:
    """Verify /api/showcase/procedural_sector handles city biomes, ML coords, gather, and craft."""
    import io
    from projects.last_tribe_vulkan_hybrid_showcase.hub_router import handle_showcase_request

    class _StubHandler:
        def __init__(self, path: str, body: dict | None = None) -> None:
            self.path = path
            payload = json.dumps(body or {}).encode("utf-8") if body is not None else b""
            self.headers = {"Content-Length": str(len(payload))}
            self.rfile = io.BytesIO(payload)
            self.status: int | None = None
            self.response: dict | None = None

        def send_json(self, data: dict, status: int = 200) -> None:
            self.status = status
            self.response = data

    # 1. Geodetic biome over GET
    h_city = _StubHandler("/api/showcase/procedural_sector?city=praha_old_town&traversal_index=0")
    handle_showcase_request(h_city, "GET")
    assert h_city.status == 200
    assert h_city.response is not None
    assert h_city.response["geodetic_biome_anchor"]["source_city_key"] == "praha_old_town"
    assert h_city.response["aesthetic_synthesis"]["aesthetic_gate_passed"] is True

    # 2. ML unexpected coordinate protocols + gather over POST
    h_gather = _StubHandler(
        "/api/showcase/procedural_sector",
        body={
            "sector_id": "SEC_HTTP_01",
            "action": "gather",
            "travel_distance_hex": 6,
            "inventory": {"ore": 1, "herb": 0, "relic": 1},
        },
    )
    handle_showcase_request(h_gather, "POST")
    assert h_gather.status == 200
    assert h_gather.response is not None
    assert "gather_result" in h_gather.response
    assert h_gather.response["gather_result"]["effective_drop_chance"] > 0.4

    # 3. Craft over POST + ContractViolation VETO (Delta S == 0)
    h_craft = _StubHandler(
        "/api/showcase/procedural_sector",
        body={"action": "craft", "recipe_id": "TATRA_SWORD", "inventory": {"ore": 2, "relic": 1}, "hero_hp": 5},
    )
    handle_showcase_request(h_craft, "POST")
    assert h_craft.status == 200
    assert h_craft.response is not None and h_craft.response["combat_effect"]["dmg_bonus"] == 1

    h_veto = _StubHandler(
        "/api/showcase/procedural_sector",
        body={"action": "craft", "recipe_id": "TATRA_SWORD", "inventory": {"ore": 0, "relic": 0}},
    )
    handle_showcase_request(h_veto, "POST")
    assert h_veto.status == 400
    assert h_veto.response is not None
    assert h_veto.response["status"] == "VETO"
    assert h_veto.response["delta_s"] == 0


def test_witcher_combat_choreography_complex_maps_and_design_manual_ui() -> None:
    """Verify real-battle enemy choreography, Witcher contract encounter, complex map protocol, and Hub UI."""
    import io
    from projects.last_tribe_vulkan_hybrid_showcase.hub_router import handle_showcase_request
    from projects.last_tribe_vulkan_hybrid_showcase.procedural_sector_generator import generate_procedural_sector
    from projects.last_tribe_vulkan_hybrid_showcase.tactical_enemy_director import TacticalEnemyDirector

    for arch in ("FLANK_SKIRMISHER", "HEAVY_BERSERKER", "CASTER_KITE", "APEX_DUELIST"):
        turn = TacticalEnemyDirector.evaluate_synchronized_turn(
            player_q=0,
            player_r=0,
            enemy_q=2,
            enemy_r=0,
            player_hp=6,
            enemy_hp=6,
            difficulty="contested",
            movement_archetype=arch,
            wave_disturbance_delta_psi=0.25,
        )
        assert turn["step_hexes"] <= 1
        assert turn["fairness_guard_applied"] is True
        choreo = turn["battle_choreography"]
        assert choreo["movement_archetype"] == arch
        assert choreo["lunge_speed"] > 0.0
        assert choreo["windup_telegraph_s"] > 0.0
        assert choreo["fast_render_keyframe_slots"] >= 4

    with pytest.raises(ContractViolation):
        TacticalEnemyDirector.evaluate_synchronized_turn(
            player_q=0,
            player_r=0,
            enemy_q=2,
            enemy_r=0,
            movement_archetype="INVALID_ARCH",
        )

    sector = generate_procedural_sector(sector_id="SEC_WITCHER_TEST_01", traversal_index=0)
    assert [q["axis"] for q in sector["autonomous_branching_questions"]] == [
        "EVENT_BRANCH",
        "TECH_SPEC_BRANCH",
        "NARRATIVE_BRANCH",
    ]
    cmf = sector["complex_map_frame_protocol"]
    assert cmf["fixed_frame_spec"]["vital_max_hp"] == 6
    assert cmf["render_ne_state"] is True
    assert cmf["audit_passed"] is True
    assert len(cmf["generative_variations"]) >= 3

    class _StubHandler:
        def __init__(self, path: str, body: dict | None = None) -> None:
            self.path = path
            payload = json.dumps(body or {}).encode("utf-8") if body is not None else b""
            self.headers = {"Content-Length": str(len(payload))}
            self.rfile = io.BytesIO(payload)
            self.status: int | None = None
            self.response: dict | None = None

        def send_json(self, data: dict, status: int = 200) -> None:
            self.status = status
            self.response = data

    h_wc = _StubHandler("/api/showcase/witcher_contract?city=bratislava_castle_danube&branch=APPLY_ALCHEMICAL_OIL")
    handle_showcase_request(h_wc, "GET")
    assert h_wc.status == 200
    assert h_wc.response is not None
    assert h_wc.response["witcher_contract"]["active_branch"] == "APPLY_ALCHEMICAL_OIL"
    assert h_wc.response["enemy_combat_unit"]["synchronized_turn"]["battle_choreography"]["mutual_clash_expected"] is True

    # Verify zero bare asserts in TacticalEnemyDirector
    td_tree = ast.parse(Path("projects/last_tribe_vulkan_hybrid_showcase/tactical_enemy_director.py").read_text(encoding="utf-8"))
    assert [n for n in ast.walk(td_tree) if isinstance(n, ast.Assert)] == []

    # Verify browser engine real-battle choreography & Witcher Contract UX + Design Manual Hub Dropdowns
    v2_text = Path("projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html").read_text(encoding="utf-8")
    for token in ("spawnBladeSlashArc", "heroLungeAnim", "triggerWitcherMedallion", "applyWitcherBladeOil", "tools-dropdown"):
        assert token in v2_text

    hub_text = Path("krystal_web_hub/static/index.html").read_text(encoding="utf-8")
    for token in ("theme-design-manual", "krystal_ui_kit.css", "nav-dropdown", "hubMenuSearch", "hamiltonianDisplay", "fpsDisplay", "trackedEventsCount"):
        assert token in hub_text


def test_unified_telemetry_tracker_and_connected_interfaces() -> None:
    """Verify /api/showcase/telemetry_track contracts and tracker wiring across connected interfaces."""
    import io
    from projects.last_tribe_vulkan_hybrid_showcase.hub_router import handle_showcase_request

    class _StubHandler:
        def __init__(self, path: str, body: dict | None = None) -> None:
            self.path = path
            payload = json.dumps(body or {}).encode("utf-8") if body is not None else b""
            self.headers = {"Content-Length": str(len(payload))}
            self.rfile = io.BytesIO(payload)
            self.status: int | None = None
            self.response: dict | None = None

        def send_json(self, data: dict, status: int = 200) -> None:
            self.status = status
            self.response = data

    h_post = _StubHandler(
        "/api/showcase/telemetry_track",
        body={
            "surface": "krystal_engine_v2",
            "event_type": "combat_lunge",
            "fps": 58.0,
            "uma_utilization": 0.34,
            "vital_hp": 6,
            "detail": {"card": "cryo_spear"},
        },
    )
    handle_showcase_request(h_post, "POST")
    assert h_post.status == 200
    assert h_post.response is not None
    assert h_post.response["vital_max_hp"] == 6
    assert h_post.response["total_tracked"] >= 1
    assert h_post.response["surfaces"]["krystal_engine_v2"] >= 1

    # Violating UMA >= 0.78 or VITAL_MAX_HP == 6 triggers HTTP 400 VETO (Delta S = 0)
    h_bad = _StubHandler(
        "/api/showcase/telemetry_track",
        body={"surface": "krystal_engine_v2", "uma_utilization": 0.81, "vital_hp": 6},
    )
    handle_showcase_request(h_bad, "POST")
    assert h_bad.status == 400
    assert h_bad.response is not None and h_bad.response["delta_s"] == 0

    h_get = _StubHandler("/api/showcase/telemetry_track")
    handle_showcase_request(h_get, "GET")
    assert h_get.status == 200
    assert h_get.response is not None and len(h_get.response["recent_events"]) >= 1

    tracker_js = Path("krystal_web_hub/static/krystal_telemetry_tracker.js")
    assert tracker_js.exists()
    assert "/api/showcase/telemetry_track" in tracker_js.read_text(encoding="utf-8")

    connected_htmls = (
        "krystal_web_hub/static/index.html",
        "projects/last_tribe_vulkan_hybrid_showcase/web/krystal_engine_v2.html",
        "projects/last_tribe_vulkan_hybrid_showcase/web/lost_heaven_hybrid.html",
        "projects/last_tribe_vulkan_hybrid_showcase/web/best_practices_game.html",
        "projects/last_tribe_vulkan_hybrid_showcase/web/krystal_stack_webgl2_arena.html",
        "krystal_web_hub/static/krystal_ui_kit_studio.html",
        "krystal_web_hub/static/ai_performance_lab.html",
        "krystal_web_hub/static/sovereign_overview_manual_studio.html",
        "krystal_web_hub/static/game_elements_design_manual.html",
        "krystal_web_hub/static/play_game.html",
        "krystal_web_hub/static/godot_canvas_3d_game.html",
        "krystal_web_hub/static/code_gene_studio.html",
    )
    for rel in connected_htmls:
        assert "krystal_telemetry_tracker.js" in Path(rel).read_text(encoding="utf-8")


def test_multimode_projection_legacy_ui_restructure_and_deploy_assets() -> None:
    """Verify multi-mode showcase endpoint, legacy UI upgrades, staged renders, and pyproject.toml."""
    import io
    import tomllib
    from projects.last_tribe_vulkan_hybrid_showcase.hub_router import handle_showcase_request

    class _StubHandler:
        def __init__(self, path: str, body: dict | None = None) -> None:
            self.path = path
            payload = json.dumps(body or {}).encode("utf-8") if body is not None else b""
            self.headers = {"Content-Length": str(len(payload))}
            self.rfile = io.BytesIO(payload)
            self.status: int | None = None
            self.response: dict | None = None

        def send_json(self, data: dict, status: int = 200) -> None:
            self.status = status
            self.response = data

    h_modes = _StubHandler("/api/showcase/mode_showcase?city=praha_old_town&uma=0.34")
    handle_showcase_request(h_modes, "GET")
    assert h_modes.status == 200
    assert h_modes.response is not None
    assert h_modes.response["authoritative_state"]["vital_max_hp"] == 6
    assert h_modes.response["authoritative_state"]["render_ne_state"] is True
    assert len(h_modes.response["projections"]) == 4

    legacy_views = (
        "krystal_web_hub/static/vr_studio.html",
        "krystal_web_hub/static/arch_ui.html",
        "krystal_web_hub/static/studio.html",
        "krystal_web_hub/static/oxygen_client_dashboard.html",
        "krystal_web_hub/static/bootstrap_demo.html",
        "projects/last_tribe_vulkan_hybrid_showcase/web/best_practices_game.html",
    )
    for rel in legacy_views:
        txt = Path(rel).read_text(encoding="utf-8")
        assert "krystal_design_manual_override.css" in txt
        assert "krystal_telemetry_tracker.js" in txt

    renders_dir = Path("docs/assets/renders")
    for img_name in (
        "krystal_hub_design_manual_v2.png",
        "krystal_engine_v2_witcher_battle.png",
        "krystal_engine_v2_live_telemetry.png",
        "lost_heaven_hybrid_studio.png",
    ):
        assert (renders_dir / img_name).exists()

    toml_data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert "dependencies" in toml_data["project"]
    assert "dependencies" not in toml_data["project"]["scripts"]
    readme_txt = Path("README.md").read_text(encoding="utf-8")
    assert "docs/assets/renders/krystal_engine_v2_witcher_battle.png" in readme_txt
