#!/usr/bin/env python3
"""Tests for Item Identity & Verified Cache Reload + Unique Diagrammatic Recipe Book Trading."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from krystal_kernel.constants import ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.item_cache_and_recipe_trade import (
    ItemIdentityCacheStore,
    RecipeBookMarketEngine,
)


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "projects"
    / "last_tribe_vulkan_hybrid_showcase"
    / "item_cache_and_recipe_trade.py"
)


def test_zero_bare_asserts_in_item_cache_and_recipe_trade() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0


def test_item_identity_cache_save_reload_and_tamper_detection(tmp_path: Path) -> None:
    cache_file = tmp_path / "item_cache.json"
    store = ItemIdentityCacheStore(cache_path=cache_file)

    record = store.register_and_cache_item(
        item_code="01_KRYSTAL_RELIC__06_QUEN_AEGIS",
        item_kind="MATRIX_12X12_ITEM",
        owner_player_id="player_alpha",
        metadata={"condition": "PRISTINE", "lumen8_cycle": 5},
    )
    assert record.item_uid.startswith("ITM_")
    assert cache_file.exists()

    # Reload via fresh instance reading from disk cache
    fresh_store = ItemIdentityCacheStore(cache_path=cache_file)
    reloaded = fresh_store.reload_verified_item(record.item_uid)
    assert reloaded == record

    # Tamper disk cache metadata -> must reject with ContractViolation
    raw = json.loads(cache_file.read_text(encoding="utf-8"))
    raw[record.item_uid]["metadata"]["condition"] = "HACKED_MYTHIC"
    cache_file.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ContractViolation):
        fresh_store.reload_verified_item(record.item_uid)


def test_unique_diagrammatic_recipe_books_and_inter_player_trading() -> None:
    market = RecipeBookMarketEngine()
    book_a = market.issue_unique_recipe_book("alice", player_slot_index=0, recipes_per_book=4)
    book_b = market.issue_unique_recipe_book("bob", player_slot_index=1, recipes_per_book=4)

    ids_a = {r["recipe_id"] for r in book_a["recipes"]}
    ids_b = {r["recipe_id"] for r in book_b["recipes"]}
    assert len(ids_a) == 4
    assert len(ids_b) == 4
    assert ids_a.isdisjoint(ids_b)

    for rec in book_a["recipes"]:
        assert "flowchart LR" in rec["combination_diagram_mermaid"]
        assert len(rec["diagram_edges"]) == 3

    give_a = book_a["recipes"][0]["recipe_id"]
    give_b = book_b["recipes"][0]["recipe_id"]
    trade = market.trade_recipes_between_players("alice", give_a, "bob", give_b)
    assert trade["trade_status"] == "COMMITTED"

    new_ids_a = {r["recipe_id"] for r in market.get_player_book("alice")}
    new_ids_b = {r["recipe_id"] for r in market.get_player_book("bob")}
    assert give_b in new_ids_a and give_a not in new_ids_a
    assert give_a in new_ids_b and give_b not in new_ids_b

    with pytest.raises(ContractViolation):
        market.trade_recipes_between_players("alice", give_a, "bob", give_b)  # Alice no longer owns give_a
