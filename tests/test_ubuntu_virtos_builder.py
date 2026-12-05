#!/usr/bin/env python3
"""Tests for Krystal-Ubuntu VirtOS Builder & Lightweight Goal-Focused UI Shell."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from krystal_kernel.constants import ContractViolation
from krystal_kernel.wsl_hypervisor_gnome_port import KPHP_PORT
from projects.last_tribe_vulkan_hybrid_showcase.ubuntu_virtos_builder import (
    compile_ubuntu_virtos_build_manifest,
    generate_ubuntu_virtos_containerfile,
)


ROOT = Path(__file__).resolve().parents[1] / "projects" / "last_tribe_vulkan_hybrid_showcase"


def test_zero_bare_asserts_in_ubuntu_virtos_builder() -> None:
    tree = ast.parse((ROOT / "ubuntu_virtos_builder.py").read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0


def test_ubuntu_virtos_build_manifest_and_lightweight_ui_shell() -> None:
    cf = generate_ubuntu_virtos_containerfile()
    assert "FROM ubuntu:24.04" in cf
    assert "cage" in cf and "qemu-system-x86" in cf

    manifest = compile_ubuntu_virtos_build_manifest()
    assert manifest["hypervisor_bridge"]["vsock_port"] == KPHP_PORT == 19283
    assert manifest["host_hw_snapshot_summary"]["vital_max_hp_invariant"] == 6
    assert len(manifest["ui_goal_cards"]) == 4

    shell_html = (ROOT / "web" / "krystal_virtos_shell.html").read_text(encoding="utf-8")
    assert "KRYSTAL-UBUNTU 24.04 VIRTOS SHELL" in shell_html
    assert "Zero-WebGL" in shell_html
    assert "DEPLOY_MICROVM_POD" in shell_html

    with pytest.raises(ContractViolation):
        generate_ubuntu_virtos_containerfile(base_image="alpine:latest")
