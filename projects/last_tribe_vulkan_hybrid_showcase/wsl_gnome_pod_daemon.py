#!/usr/bin/env python3
"""
LAST TRIBE × KRYSTAL STACK // SPRINT S3: WSL/GNOME POD DAEMON & LOCK-FREE GO CORE BRIDGE
========================================================================================
Implements the isolated WSL2/GNOME Display Manager Pod orchestrator and non-blocking
read-only observer bridge to the unthrottled Go HTTP Core (`go-core`), with automatic
`ConnectionEngine`-compatible local sandbox failover when the Go process is offline.

Scrapes (read-only, zero locks on Go producer):
  - `configs/` environment & preset manifests,
  - `projects/last_tribe_vulkan_hybrid_showcase/storage/acceleration_calibration_trace.jsonl`,
  - `logs/bot/pending_process_wal.jsonl`,
and packages a Phase-2 AR/ML corpus readiness digest alongside the live Pod session state.

Constitutional Invariants:
  - VITAL_MAX_HP == 6 (ContractViolation -> Delta S == 0)
  - UMA_SATURATION_THRESHOLD == 0.78
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.showcase_engine import (
    REPO_ROOT,
    SUBPROJECT_ROOT,
    UnthrottledGoCoreObserverAndArCorpusBridge,
    WslGnomeMultimodalPodBackend,
)


class WslGnomePodDaemonBridge:
    """
    Coordinates the WSL2 Linux / GNOME Display Manager Pod session and performs
    lock-free, read-only health & telemetry scraping from an optional Go Core daemon
    (default `http://127.0.0.1:8081`), falling back deterministically to the local sandbox.
    """

    DEFAULT_GO_CORE_URL: str = "http://127.0.0.1:8081"

    def __init__(
        self,
        go_core_url: str = DEFAULT_GO_CORE_URL,
        repo_root: Path = REPO_ROOT,
        storage_root: Optional[Path] = None,
    ) -> None:
        self.go_core_url = go_core_url.rstrip("/")
        self.repo_root = repo_root
        self.storage_root = storage_root or (SUBPROJECT_ROOT / "storage")
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.pod_backend = WslGnomeMultimodalPodBackend()

    def probe_go_core_lockfree(self, timeout_s: float = 0.25) -> Dict[str, Any]:
        """Non-blocking read-only HTTP probe of the Go Core telemetry surface."""
        try:
            with urllib.request.urlopen(f"{self.go_core_url}/health", timeout=timeout_s) as resp:
                raw = resp.read(8192).decode("utf-8", errors="replace")
            return {
                "go_core_reachable": True,
                "mode": "LIVE_GO_CORE_UNTHROTTLED",
                "endpoint": self.go_core_url,
                "payload_preview": raw[:256],
            }
        except (urllib.error.URLError, TimeoutError, OSError):
            return {
                "go_core_reachable": False,
                "mode": "SANDBOX_FALLBACK_LOCK_FREE",
                "endpoint": self.go_core_url,
                "payload_preview": "",
            }

    def scrape_ar_ml_corpus_metrics(self) -> Dict[str, Any]:
        base_obs = UnthrottledGoCoreObserverAndArCorpusBridge.scrape_isolated_telemetry_snapshot(self.repo_root)
        cal_log = self.storage_root / "acceleration_calibration_trace.jsonl"
        cal_entries: List[Dict[str, Any]] = []
        if cal_log.is_file():
            with cal_log.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        try:
                            cal_entries.append(json.loads(s))
                        except json.JSONDecodeError:
                            continue

        latest_ece = cal_entries[-1]["kmttm_calibrated_ece"] if cal_entries else None
        return {
            **base_obs,
            "calibration_trace_samples": len(cal_entries),
            "latest_calibration_ece": latest_ece,
            "corpus_ready_for_phase2_ar_ml": len(cal_entries) >= 3,
        }

    def run_pod_daemon_tick(
        self,
        client_capabilities: Optional[Dict[str, bool]] = None,
        uma_utilization: float = 0.34,
        gear: int = 3,
        vital_hp: int = VITAL_MAX_HP,
    ) -> Dict[str, Any]:
        if vital_hp != VITAL_MAX_HP:
            raise ContractViolation(
                f"Pod daemon tick vetoed: vital_hp={vital_hp} != 6 (Delta S = 0)",
                violation_code="ERR_POD_DAEMON_HP",
            )
        if not (0.0 <= uma_utilization < UMA_SATURATION_THRESHOLD):
            raise ContractViolation(
                f"Pod daemon tick vetoed: UMA {uma_utilization} >= {UMA_SATURATION_THRESHOLD} (Delta S = 0)",
                violation_code="ERR_POD_DAEMON_UMA",
            )

        caps = client_capabilities or {"webgpu": True, "webgl2": True}
        pod_session = self.pod_backend.orchestrate_pod_session(caps, uma_utilization=uma_utilization, gear=gear)
        go_probe = self.probe_go_core_lockfree()
        corpus = self.scrape_ar_ml_corpus_metrics()

        manifest = {
            "vital_max_hp": VITAL_MAX_HP,
            "daemon_id": "krystal-wsl-gnome-pod-v1",
            "wsl_launch_cmd": "wsl -e bash -c 'WAYLAND_DISPLAY=wayland-0 python3 -m projects.last_tribe_vulkan_hybrid_showcase.wsl_gnome_pod_daemon'",
            "gnome_shell_mode": pod_session["pod_ux_shell"],
            "selected_client_tier": pod_session["selected_client_tier"],
            "go_core_probe": go_probe,
            "ar_ml_corpus_snapshot": corpus,
            "wsl_sorted_processes": pod_session["wsl_sorted_processes"],
        }
        manifest["manifest_sha256"] = hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]

        manifest_path = self.storage_root / "wsl_pod_launch_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {**manifest, "manifest_path": str(manifest_path)}


if __name__ == "__main__":
    print(json.dumps(WslGnomePodDaemonBridge().run_pod_daemon_tick(), ensure_ascii=False, indent=2))
