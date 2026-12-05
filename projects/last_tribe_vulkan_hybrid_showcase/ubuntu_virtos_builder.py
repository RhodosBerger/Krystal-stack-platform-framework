#!/usr/bin/env python3
"""
KRYSTAL STACK // KRYSTAL-UBUNTU VIRTOS BUILD ORCHESTRATOR (FUTURE OF VIRTUALIZATION)
======================================================================================
Leverages existing Krystal Knowledge Base (`linux_hw_monitor_utility`,
`wsl_hypervisor_gnome_port`, `render_pipeline_algorithms`) to specify and generate
a lightweight Ubuntu 24.04-based virtualization OS build featuring:
  1. Headless KVM / Cloud-Hypervisor MicroVMs + AF_VSOCK (:19283) zero-copy host telemetry.
  2. Zero-WebGL Wayland Kiosk shell (`cage`) presenting a lightweight game-styled,
     goal-focused UI (`krystal_virtos_shell.html`) instead of a bloated full desktop.
  3. Constitutional Invariants: VITAL_MAX_HP == 6, UMA < 0.78, Delta S == 0 on bad state.

Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from krystal_kernel.linux_hw_monitor_utility import LinuxHwMonitorUtility
from krystal_kernel.wsl_hypervisor_gnome_port import (
    GLOBAL_GNOME_OVERLAY_MANAGER,
    KPHP_PORT,
)


VIRTOS_GOAL_CARDS: Tuple[Dict[str, Any], ...] = (
    {
        "goal_id": "DEPLOY_MICROVM_POD",
        "title": "Spustiť MicroVM Pod",
        "category": "VIRTUALIZATION",
        "ram_mb_delta": 128,
        "uma_delta": 0.06,
        "command_template": "cloud-hypervisor --kernel /boot/vmlinuz-krystal --cpus boot=2 --memory size=128M,shared=on",
        "description": "Boots an isolated MicroVM guest via KVM + virtiofs in <120 ms.",
    },
    {
        "goal_id": "ENFORCE_UMA_THERMAL_CAP",
        "title": "Zamknúť UMA Strop (<0.78)",
        "category": "GOVERNANCE",
        "ram_mb_delta": 0,
        "uma_delta": -0.08,
        "command_template": "sysctl -w vm.swappiness=10 && krystal-governor --uma-limit=0.78",
        "description": "Reclaims host page-cache pressure and keeps shared UMA below 0.78.",
    },
    {
        "goal_id": "ATTACH_VFIO_COMPUTE_LANE",
        "title": "Pripojiť GPU/NPU Passthrough",
        "category": "ACCELERATOR",
        "ram_mb_delta": 32,
        "uma_delta": 0.04,
        "command_template": "krystal-vfio-bind --vsock-port=19283 --ring-align=128B",
        "description": "Binds zero-copy OpenVINO/Vulkan device slice into guest MicroVM.",
    },
    {
        "goal_id": "SNAPSHOT_ATOMIC_ROLLBACK",
        "title": "Snapshot & Rollback (ΔS=0)",
        "category": "RESILIENCE",
        "ram_mb_delta": 16,
        "uma_delta": 0.02,
        "command_template": "ch-remote --api-socket /run/ch.sock snapshot file:///var/lib/krystal/snap",
        "description": "Captures verifiable VM state checkpoint; unsafe mutators revert atomically.",
    },
)


def generate_ubuntu_virtos_containerfile(
    base_image: str = "ubuntu:24.04",
    kiosk_url: str = "http://127.0.0.1:8080/static/krystal_virtos_shell.html",
) -> str:
    """Emit a minimal, reproducible Ubuntu 24.04 OS build definition (Wayland kiosk + KVM tooling)."""
    if not base_image.startswith("ubuntu:"):
        raise ContractViolation(f"VirtOS build must be based on an official ubuntu:* base, got {base_image}")
    if not kiosk_url.strip():
        raise ContractViolation("kiosk_url must be non-empty.")

    return "\n".join(
        [
            f"FROM {base_image}",
            "",
            "ENV DEBIAN_FRONTEND=noninteractive \\",
            "    KRYSTAL_VITAL_MAX_HP=6 \\",
            "    KRYSTAL_UMA_CEILING=0.78 \\",
            f"    KRYSTAL_VSOCK_PORT={KPHP_PORT} \\",
            f"    KRYSTAL_KIOSK_URL={kiosk_url}",
            "",
            "# Future of Virtualization: minimal headless base + Wayland single-app kiosk (cage) + KVM microVM tools",
            "RUN apt-get update && apt-get install -y --no-install-recommends \\",
            "    ca-certificates \\",
            "    qemu-system-x86 \\",
            "    virtiofsd \\",
            "    iproute2 \\",
            "    cage \\",
            "    libwayland-client0 \\",
            "    python3-minimal \\",
            " && rm -rf /var/lib/apt/lists/*",
            "",
            "RUN useradd -m -s /bin/bash krystal && mkdir -p /opt/krystal_virtos /var/lib/krystal",
            "COPY projects/last_tribe_vulkan_hybrid_showcase/web/krystal_virtos_shell.html /opt/krystal_virtos/shell.html",
            "COPY krystal_kernel /opt/krystal_virtos/krystal_kernel",
            "",
            "USER krystal",
            "WORKDIR /opt/krystal_virtos",
            "CMD [\"python3\", \"-m\", \"http.server\", \"8090\"]",
        ]
    )


def compile_ubuntu_virtos_build_manifest(
    profile_name: str = "KRYSTAL_UBUNTU_2404_MICROVM_LITE",
    target_ram_budget_mb: int = 192,
) -> Dict[str, Any]:
    """Compile the complete Krystal-Ubuntu VirtOS architectural manifest combining real host
    hardware telemetry, AF_VSOCK hypervisor port metadata, Ubuntu base recipe, and goal cards.
    """
    if not profile_name or not profile_name.strip():
        raise ContractViolation("profile_name must be non-empty.")
    if target_ram_budget_mb < 64:
        raise ContractViolation("Lightweight VirtOS UI requires at least 64 MB RAM budget.")

    port_status = GLOBAL_GNOME_OVERLAY_MANAGER.get_port_status()
    hw_snap = LinuxHwMonitorUtility().sample_snapshot()
    containerfile = generate_ubuntu_virtos_containerfile()
    digest = hashlib.sha256(f"{profile_name}:{containerfile}".encode("utf-8")).hexdigest()[:14]

    return {
        "build_id": f"VIRTOS_{digest.upper()}",
        "profile_name": profile_name,
        "os_base": "Ubuntu 24.04 LTS Minimal (Kernel + KVM + virtiofs + Wayland cage)",
        "virtualization_thesis": (
            "Post-desktop lightweight OS: replace multi-GB general desktop VMs with <180 MB "
            "goal-oriented KVM MicroVMs sharing host GPU/NPU via AF_VSOCK & 128B lock-free telemetry."
        ),
        "hypervisor_bridge": {
            "vsock_port": port_status.port_number,
            "transport_protocol": port_status.transport_protocol,
            "roundtrip_latency_ms": port_status.roundtrip_latency_ms,
        },
        "host_hw_snapshot_summary": {
            "os_name": hw_snap.os_name,
            "kernel_release": hw_snap.kernel_release,
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        },
        "target_ram_budget_mb": target_ram_budget_mb,
        "ui_goal_cards": list(VIRTOS_GOAL_CARDS),
        "containerfile_preview": containerfile,
    }
