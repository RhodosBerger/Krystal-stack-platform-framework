#!/usr/bin/env python3
"""
KRYSTAL STACK // QUALIFIED EXTENSION DISCOVERY, QUALIFICATION & TOPOLOGICAL SORTER
===================================================================================
Discovers real workspace extensions/addons (`godot_addons`, `krystal_web_hub`,
`deploy/gnome_gdm_wsl_godot`, `advanced_cnc_copilot/blender_addon`, `vscode`, `cif`),
audits disk presence, OS/WSL compatibility, UMA headroom (`< 0.78`), thermal ceiling
(`<= 75.0 C`), trust tier, and dependency DAG, and assembles a deterministically
sorted, qualified execution chain.

Invariants:
  - VITAL_MAX_HP == 6
  - Zero bare `assert` statements (`ContractViolation` -> `Delta S == 0`).
  - Dependency-respecting topological tie-breaking guarantees every dependent
    extension sorts strictly after its qualified prerequisites.
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import (
    ARRHENIUS_MAX_TEMP_C,
    UMA_SATURATION_THRESHOLD,
    VITAL_MAX_HP,
    ContractViolation,
)
from projects.last_tribe_vulkan_hybrid_showcase.openvino_telemetry_graphql_layer import (
    emit_purposeful_taxonomy_log,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

if VITAL_MAX_HP != 6:
    raise ContractViolation(
        f"Constitutional breach: VITAL_MAX_HP must equal 6, got {VITAL_MAX_HP}",
        violation_code="ERR_VITAL_MAX_HP",
    )

VALID_SORT_POLICIES: Tuple[str, ...] = (
    "balanced_readiness",
    "low_uma_first",
    "linux_native_priority",
    "game_render_pipeline",
)


@dataclass(frozen=True)
class ExtensionDescriptor:
    extension_id: str
    title: str
    category: str  # core_bridge | render_3d | os_desktop | ide_tooling | plugin_loader | content_pack
    entrypoint_rel_path: str
    platforms: Tuple[str, ...]  # ("windows", "linux")
    depends_on: Tuple[str, ...]
    uma_cost: float
    max_safe_temp_c: float
    trust_tier: str  # CORE_SIGNED | MIT_CC0_VERIFIED | COMMUNITY_AUDIT_REQUIRED
    priority_weight: int
    description: str


EXTENSION_CATALOG: Tuple[ExtensionDescriptor, ...] = (
    ExtensionDescriptor(
        extension_id="EXT_CIF_CMS_PLUGINS",
        title="CIF Dynamic CMS Plugin Loader",
        category="plugin_loader",
        entrypoint_rel_path="advanced_cnc_copilot/backend/cms/cif/cif_plugins.py",
        platforms=("windows", "linux"),
        depends_on=(),
        uma_cost=0.02,
        max_safe_temp_c=75.0,
        trust_tier="CORE_SIGNED",
        priority_weight=95,
        description="Lightweight Python plugin registry & CIF hook loader.",
    ),
    ExtensionDescriptor(
        extension_id="EXT_GODOT_WEB_BUILDER",
        title="Web Hub Godot Builder Extension UI",
        category="core_bridge",
        entrypoint_rel_path="krystal_web_hub/static/godot_builder_extension.html",
        platforms=("windows", "linux"),
        depends_on=(),
        uma_cost=0.03,
        max_safe_temp_c=75.0,
        trust_tier="CORE_SIGNED",
        priority_weight=92,
        description="Zero-dependency localhost HTML extension surface synced with Krystal Hub.",
    ),
    ExtensionDescriptor(
        extension_id="EXT_GODOT_VULKAN_POWER_NODES",
        title="Godot 4 Vulkan/OpenCL Power Nodes Addon",
        category="render_3d",
        entrypoint_rel_path="projects/last_tribe_vulkan_hybrid_showcase/godot_addons/addons/krystal_vulkan_power_nodes/plugin.cfg",
        platforms=("windows", "linux"),
        depends_on=("EXT_GODOT_WEB_BUILDER",),
        uma_cost=0.11,
        max_safe_temp_c=72.0,
        trust_tier="MIT_CC0_VERIFIED",
        priority_weight=88,
        description="Vulkan/OpenCL/OpenGL shader & power-node mapper for Godot 4 arenas.",
    ),
    ExtensionDescriptor(
        extension_id="EXT_GODOT_CMS_BRIDGE",
        title="Godot 4 CMS & GraphQL Telemetry Bridge",
        category="core_bridge",
        entrypoint_rel_path="projects/last_tribe_vulkan_hybrid_showcase/godot_addons/addons/krystal_cms_bridge/plugin.cfg",
        platforms=("windows", "linux"),
        depends_on=("EXT_GODOT_VULKAN_POWER_NODES", "EXT_CIF_CMS_PLUGINS"),
        uma_cost=0.05,
        max_safe_temp_c=73.5,
        trust_tier="CORE_SIGNED",
        priority_weight=90,
        description="Syncs Godot 4 tactical scenes with Krystal CMS & GraphQL endpoints.",
    ),
    ExtensionDescriptor(
        extension_id="EXT_BLENDER_CNC_LINK",
        title="Blender Live-Link & Part Factory Addon",
        category="render_3d",
        entrypoint_rel_path="advanced_cnc_copilot/blender_addon/__init__.py",
        platforms=("windows", "linux"),
        depends_on=("EXT_CIF_CMS_PLUGINS",),
        uma_cost=0.14,
        max_safe_temp_c=71.0,
        trust_tier="MIT_CC0_VERIFIED",
        priority_weight=82,
        description="Real-time Blender mesh, spiral tensor driver & CAM part-factory addon.",
    ),
    ExtensionDescriptor(
        extension_id="EXT_GNOME_WAYLAND_POD",
        title="GNOME Shell Wayland / WSL2 GDM Extension",
        category="os_desktop",
        entrypoint_rel_path="deploy/gnome_gdm_wsl_godot/gnome_extension/metadata.json",
        platforms=("linux",),
        depends_on=("EXT_GODOT_WEB_BUILDER",),
        uma_cost=0.04,
        max_safe_temp_c=74.0,
        trust_tier="CORE_SIGNED",
        priority_weight=85,
        description="Pure Linux GNOME/Wayland desktop pod & GDM compositor bridge.",
    ),
    ExtensionDescriptor(
        extension_id="EXT_VSCODE_COPILOT_BRIDGE",
        title="VS Code Telemetry & Copilot Extension Host",
        category="ide_tooling",
        entrypoint_rel_path="advanced_cnc_copilot/extensions/vscode/src/extension.js",
        platforms=("windows", "linux"),
        depends_on=("EXT_CIF_CMS_PLUGINS",),
        uma_cost=0.04,
        max_safe_temp_c=75.0,
        trust_tier="COMMUNITY_AUDIT_REQUIRED",
        priority_weight=76,
        description="TypeScript IDE extension surfacing live copilot & showcase telemetry.",
    ),
    ExtensionDescriptor(
        extension_id="EXT_MODULAR_CONTENT_LIBS",
        title="5-Domain Showcase Content Libraries Bundle",
        category="content_pack",
        entrypoint_rel_path="projects/last_tribe_vulkan_hybrid_showcase/content_libs/__init__.py",
        platforms=("windows", "linux"),
        depends_on=("EXT_GODOT_WEB_BUILDER",),
        uma_cost=0.02,
        max_safe_temp_c=75.0,
        trust_tier="CORE_SIGNED",
        priority_weight=94,
        description="Node-driven Affiliate, Game Biome, Hardware, Robotics & Editorial libraries.",
    ),
)


def _compute_topo_levels(descriptors: Sequence[ExtensionDescriptor]) -> Dict[str, int]:
    """Topological depth calculation guaranteeing dependency-before-dependent ordering."""
    by_id = {d.extension_id: d for d in descriptors}
    in_degree: Dict[str, int] = {d.extension_id: 0 for d in descriptors}
    children: Dict[str, List[str]] = {d.extension_id: [] for d in descriptors}
    level: Dict[str, int] = {d.extension_id: 0 for d in descriptors}

    for d in descriptors:
        for dep in d.depends_on:
            if dep in by_id:
                in_degree[d.extension_id] += 1
                children[dep].append(d.extension_id)

    queue: deque[str] = deque(eid for eid, deg in in_degree.items() if deg == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in children[cur]:
            level[nxt] = max(level[nxt], level[cur] + 1)
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if visited != len(descriptors):
        raise ContractViolation(
            "Dependency cycle detected among workspace extensions (Delta S = 0)",
            violation_code="ERR_EXTENSION_CYCLE",
        )
    return level


def _trust_score(tier: str) -> int:
    if tier == "CORE_SIGNED":
        return 3
    if tier == "MIT_CC0_VERIFIED":
        return 2
    return 1


def discover_available_extensions() -> Dict[str, Any]:
    """Return raw inventory of all discovered workspace extensions with disk presence status."""
    items: List[Dict[str, Any]] = []
    on_disk_count = 0
    for desc in EXTENSION_CATALOG:
        present = (REPO_ROOT / desc.entrypoint_rel_path).is_file()
        if present:
            on_disk_count += 1
        items.append(
            {
                **asdict(desc),
                "platforms": list(desc.platforms),
                "depends_on": list(desc.depends_on),
                "present_on_disk": present,
            }
        )
    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "total_discovered": len(items),
        "present_on_disk_count": on_disk_count,
        "extensions": items,
    }


def qualify_and_sort_extensions(
    *,
    sort_policy: str = "balanced_readiness",
    target_platform: str = "auto",
    uma_utilization: float = 0.44,
    ambient_temp_c: float = 64.0,
    allow_audit_required: bool = True,
    include_wsl_linux: bool = True,
    custom_descriptors: Optional[Sequence[ExtensionDescriptor]] = None,
    emit_telemetry_log: bool = False,
) -> Dict[str, Any]:
    """
    Qualify available extensions against disk presence, platform compatibility, trust
    policy, UMA headroom (< 0.78), Arrhenius thermal limits (<= 75.0 C), and DAG
    dependencies, then emit a deterministically sorted assembly.
    """
    if sort_policy not in VALID_SORT_POLICIES:
        raise ContractViolation(
            f"Unknown sort_policy='{sort_policy}'; expected {VALID_SORT_POLICIES}",
            violation_code="ERR_EXT_SORT_POLICY",
        )
    if target_platform not in ("auto", "windows", "linux"):
        raise ContractViolation(
            f"Invalid target_platform='{target_platform}'",
            violation_code="ERR_EXT_PLATFORM",
        )
    if not math.isfinite(uma_utilization) or uma_utilization < 0.0 or uma_utilization >= UMA_SATURATION_THRESHOLD:
        raise ContractViolation(
            f"uma_utilization={uma_utilization} violates < {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
            violation_code="ERR_EXT_UMA_CEILING",
        )
    if not math.isfinite(ambient_temp_c) or ambient_temp_c > ARRHENIUS_MAX_TEMP_C:
        raise ContractViolation(
            f"ambient_temp_c={ambient_temp_c} exceeds {ARRHENIUS_MAX_TEMP_C} C (Delta S = 0)",
            violation_code="ERR_EXT_THERMAL_CEILING",
        )

    effective_platform = ("linux" if sys.platform.startswith("linux") else "windows") if target_platform == "auto" else target_platform
    descriptors = list(custom_descriptors) if custom_descriptors is not None else list(EXTENSION_CATALOG)
    topo_levels = _compute_topo_levels(descriptors)

    preliminary_qualified: Dict[str, Dict[str, Any]] = {}
    disqualified: List[Dict[str, Any]] = []

    # First pass: direct per-extension qualification
    for desc in descriptors:
        on_disk = (REPO_ROOT / desc.entrypoint_rel_path).is_file()
        reason_code: Optional[str] = None
        reason_msg: Optional[str] = None

        if not on_disk:
            reason_code = "ERR_EXT_FILE_MISSING"
            reason_msg = f"Entrypoint missing on disk: {desc.entrypoint_rel_path}"
        elif effective_platform not in desc.platforms and not (include_wsl_linux and "linux" in desc.platforms):
            reason_code = "ERR_EXT_PLATFORM_INCOMPATIBLE"
            reason_msg = f"Extension targets {desc.platforms}, excluded on '{effective_platform}'"
        elif uma_utilization + desc.uma_cost >= UMA_SATURATION_THRESHOLD:
            reason_code = "ERR_EXT_UMA_OVERFLOW"
            reason_msg = (
                f"Projected UMA {round(uma_utilization + desc.uma_cost, 3)} >= {UMA_SATURATION_THRESHOLD}"
            )
        elif ambient_temp_c > desc.max_safe_temp_c:
            reason_code = "ERR_EXT_THERMAL_CAP"
            reason_msg = f"Ambient {ambient_temp_c} C > extension safe cap {desc.max_safe_temp_c} C"
        elif (not allow_audit_required) and desc.trust_tier == "COMMUNITY_AUDIT_REQUIRED":
            reason_code = "ERR_EXT_TRUST_GATE"
            reason_msg = "Extension requires manual community audit (`allow_audit_required=False`)"

        if reason_code is not None:
            disqualified.append(
                {
                    "extension_id": desc.extension_id,
                    "title": desc.title,
                    "reason_code": reason_code,
                    "reason": reason_msg,
                }
            )
            continue

        uma_margin = round(UMA_SATURATION_THRESHOLD - (uma_utilization + desc.uma_cost), 4)
        temp_margin = round(desc.max_safe_temp_c - ambient_temp_c, 2)
        linux_bonus = 1 if ("linux" in desc.platforms and len(desc.platforms) == 1) else (0.5 if "linux" in desc.platforms else 0.0)
        render_bonus = 1 if desc.category in ("render_3d", "core_bridge") else 0

        qual_score = round(
            0.40 * (desc.priority_weight / 100.0)
            + 0.25 * (_trust_score(desc.trust_tier) / 3.0)
            + 0.20 * min(1.0, uma_margin / 0.35)
            + 0.15 * min(1.0, max(0.0, temp_margin / 15.0)),
            4,
        )

        preliminary_qualified[desc.extension_id] = {
            **asdict(desc),
            "platforms": list(desc.platforms),
            "depends_on": list(desc.depends_on),
            "present_on_disk": on_disk,
            "topo_level": topo_levels[desc.extension_id],
            "qualification_score": qual_score,
            "projected_uma_after_load": round(uma_utilization + desc.uma_cost, 4),
            "thermal_headroom_c": temp_margin,
            "linux_affinity": linux_bonus,
            "render_affinity": render_bonus,
            "status": "QUALIFIED",
        }

    # Second pass: transitive dependency pruning — disqualify dependents whose prerequisites were disqualified
    changed = True
    while changed:
        changed = False
        for eid in list(preliminary_qualified.keys()):
            entry = preliminary_qualified[eid]
            missing_deps = [d for d in entry["depends_on"] if d not in preliminary_qualified]
            if missing_deps:
                disqualified.append(
                    {
                        "extension_id": eid,
                        "title": entry["title"],
                        "reason_code": "ERR_EXT_DEPENDENCY_DISQUALIFIED",
                        "reason": f"Prerequisite extension(s) failed qualification: {missing_deps}",
                    }
                )
                del preliminary_qualified[eid]
                changed = True

    def _sort_key(item: Dict[str, Any]) -> Tuple[Any, ...]:
        tl = item["topo_level"]
        if sort_policy == "low_uma_first":
            return (tl, item["uma_cost"], -item["thermal_headroom_c"], -item["qualification_score"], item["extension_id"])
        if sort_policy == "linux_native_priority":
            return (tl, -item["linux_affinity"], -item["qualification_score"], item["extension_id"])
        if sort_policy == "game_render_pipeline":
            return (tl, -item["render_affinity"], -item["qualification_score"], item["extension_id"])
        # balanced_readiness
        return (tl, -item["qualification_score"], -item["priority_weight"], item["extension_id"])

    sorted_qualified = sorted(preliminary_qualified.values(), key=_sort_key)
    for rank_idx, item in enumerate(sorted_qualified):
        item["load_rank"] = rank_idx + 1

    assembly_digest = hashlib.sha256(
        f"{sort_policy}|{effective_platform}|{'->'.join(i['extension_id'] for i in sorted_qualified)}".encode("utf-8")
    ).hexdigest()[:12]

    if emit_telemetry_log:
        emit_purposeful_taxonomy_log(
            purpose_id="PURPOSE_DISTRIBUTION_GATE",
            taxonomy_kernel="branch_heavy",
            source_domain=f"ExtSorter.{sort_policy}",
            target_domain=f"Platform.{effective_platform}",
            grid_coord=(len(sorted_qualified), len(disqualified)),
            uma_utilization=uma_utilization,
            temp_celsius=ambient_temp_c,
            evidence_class="LOCAL-MEASURED",
            payload_summary={
                "assembly_id": assembly_digest,
                "qualified_count": len(sorted_qualified),
                "disqualified_count": len(disqualified),
            },
        )

    return {
        "status": "OK",
        "vital_max_hp": VITAL_MAX_HP,
        "evidence_status": "LOCAL-MEASURED",
        "assembly_id": f"EXT_ASM_{assembly_digest.upper()}",
        "sort_policy": sort_policy,
        "effective_platform": effective_platform,
        "allow_audit_required": allow_audit_required,
        "qualified_count": len(sorted_qualified),
        "disqualified_count": len(disqualified),
        "ordered_load_sequence": [i["extension_id"] for i in sorted_qualified],
        "qualified_extensions": sorted_qualified,
        "disqualified_extensions": disqualified,
    }
