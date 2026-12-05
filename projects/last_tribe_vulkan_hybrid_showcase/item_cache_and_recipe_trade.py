#!/usr/bin/env python3
"""
KRYSTAL STACK // ITEM IDENTITY, VERIFIED CACHE RELOAD & TRADEABLE RECIPE BOOKS
===============================================================================
Implements two core protocols:
  1. Item Identification & Persistent Cache Reload Protocol (`ItemIdentityCacheStore`):
     Every generated or crafted item receives a deterministic canonical ID and
     SHA-256 provenance digest (`ItemIdentityRecord`) enabling verified cache save/reload.
     Tampered hashes or corrupt cache records fail strictly with `ContractViolation` (Delta S == 0).
  2. Unique Diagrammatic Recipe Books & Inter-Player Trading (`RecipeBookMarketEngine`):
     Each player receives a distinct personal Recipe Book containing specific material/heuristic
     combinations rendered as explicit graph & Mermaid diagrams (`combination_diagram_mermaid`),
     stimulating direct recipe trading across players.

Constitutional Invariants:
  - VITAL_MAX_HP == 6
  - UMA < 0.78 (ContractViolation -> Delta S == 0)
  - Render(S) != S
  - Zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from krystal_kernel.constants import UMA_SATURATION_THRESHOLD, VITAL_MAX_HP, ContractViolation
from projects.last_tribe_vulkan_hybrid_showcase.ml_decision_tensor_director import (
    CRAFTABLE_RESOURCE_POOL,
)


# ---------------------------------------------------------------------------
# 1. Cryptographic Item Identification & Cache Reload Protocol
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ItemIdentityRecord:
    """Canonical identity record enabling verified cache persistence and reload."""

    item_uid: str
    item_code: str
    item_kind: str
    owner_player_id: str
    metadata: Dict[str, Any]
    integrity_sha256: str


def compute_item_integrity_digest(
    item_uid: str,
    item_code: str,
    item_kind: str,
    owner_player_id: str,
    metadata: Dict[str, Any],
) -> str:
    canonical_payload = json.dumps(
        {
            "item_uid": item_uid,
            "item_code": item_code,
            "item_kind": item_kind,
            "owner_player_id": owner_player_id,
            "metadata": metadata,
            "vital_max_hp": VITAL_MAX_HP,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


class ItemIdentityCacheStore:
    """Persistent verified cache for game items keyed by canonical UID + SHA-256 signature."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = cache_path
        self._memory_cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path is not None and self.cache_path.exists():
            self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ContractViolation("Corrupt item cache root structure (expected dict).")
        self._memory_cache = raw

    def _flush_disk_cache(self) -> None:
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._memory_cache, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    def register_and_cache_item(
        self,
        item_code: str,
        item_kind: str,
        owner_player_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ItemIdentityRecord:
        if not item_code or not item_code.strip():
            raise ContractViolation("item_code must be non-empty.")
        if not item_kind or not item_kind.strip():
            raise ContractViolation("item_kind must be non-empty.")
        if not owner_player_id or not owner_player_id.strip():
            raise ContractViolation("owner_player_id must be non-empty.")

        meta = dict(metadata or {})
        uid_seed = f"{item_code}:{item_kind}:{owner_player_id}:{json.dumps(meta, sort_keys=True)}"
        item_uid = f"ITM_{hashlib.sha256(uid_seed.encode('utf-8')).hexdigest()[:14].upper()}"
        digest = compute_item_integrity_digest(
            item_uid=item_uid,
            item_code=item_code.strip(),
            item_kind=item_kind.strip(),
            owner_player_id=owner_player_id.strip(),
            metadata=meta,
        )
        record = ItemIdentityRecord(
            item_uid=item_uid,
            item_code=item_code.strip(),
            item_kind=item_kind.strip(),
            owner_player_id=owner_player_id.strip(),
            metadata=meta,
            integrity_sha256=digest,
        )
        self._memory_cache[item_uid] = asdict(record)
        self._flush_disk_cache()
        return record

    def reload_verified_item(self, item_uid: str) -> ItemIdentityRecord:
        """Reload an item from memory/disk cache strictly after validating its SHA-256 digest."""
        if self.cache_path is not None and self.cache_path.exists():
            self._load_disk_cache()

        entry = self._memory_cache.get(item_uid)
        if entry is None:
            raise ContractViolation(f"Item UID '{item_uid}' not found in cache (Delta S = 0).")

        expected_digest = compute_item_integrity_digest(
            item_uid=entry["item_uid"],
            item_code=entry["item_code"],
            item_kind=entry["item_kind"],
            owner_player_id=entry["owner_player_id"],
            metadata=entry.get("metadata", {}),
        )
        if entry.get("integrity_sha256") != expected_digest:
            raise ContractViolation(
                f"Cache integrity violation for '{item_uid}': checksum mismatch (Delta S = 0)."
            )

        return ItemIdentityRecord(
            item_uid=entry["item_uid"],
            item_code=entry["item_code"],
            item_kind=entry["item_kind"],
            owner_player_id=entry["owner_player_id"],
            metadata=dict(entry.get("metadata", {})),
            integrity_sha256=entry["integrity_sha256"],
        )


# ---------------------------------------------------------------------------
# 2. Unique Diagrammatic Recipe Books & Inter-Player Recipe Trading
# ---------------------------------------------------------------------------

def _build_master_recipe_catalog() -> List[Dict[str, Any]]:
    recipes: List[Dict[str, Any]] = []
    pool_len = len(CRAFTABLE_RESOURCE_POOL)
    for idx in range(12):
        mat_a = CRAFTABLE_RESOURCE_POOL[idx % pool_len]
        mat_b = CRAFTABLE_RESOURCE_POOL[(idx + 2) % pool_len]
        catalyst = "LUMEN8_CATALYST" if idx % 2 == 0 else "CHRONO_FLUX_COIL"
        output_name = f"SYNTH_{mat_a}_{mat_b}_MK{(idx % 3) + 1}"
        recipe_id = f"RCP_{idx + 1:02d}_{mat_a[:4]}_{mat_b[:4]}"
        diagram_mermaid = (
            f"flowchart LR\n"
            f"  A[\"{mat_a}\"] --> C{{\"{catalyst}\"}}\n"
            f"  B[\"{mat_b}\"] --> C\n"
            f"  C --> D[\"{output_name}\"]"
        )
        recipes.append(
            {
                "recipe_id": recipe_id,
                "inputs": [mat_a, mat_b],
                "catalyst": catalyst,
                "output": output_name,
                "heuristic_link": 101 + (idx % 8),
                "combination_diagram_mermaid": diagram_mermaid,
                "diagram_edges": [
                    {"from": mat_a, "to": catalyst},
                    {"from": mat_b, "to": catalyst},
                    {"from": catalyst, "to": output_name},
                ],
            }
        )
    return recipes


MASTER_RECIPE_CATALOG: List[Dict[str, Any]] = _build_master_recipe_catalog()


class RecipeBookMarketEngine:
    """Assigns distinct, partially non-overlapping diagrammatic Recipe Books per player
    and enables atomic inter-player recipe trading.
    """

    def __init__(self) -> None:
        self._player_books: Dict[str, List[Dict[str, Any]]] = {}

    def issue_unique_recipe_book(
        self,
        player_id: str,
        player_slot_index: int,
        recipes_per_book: int = 4,
    ) -> Dict[str, Any]:
        """Issue each player a unique rotated slice of the 12 combinatorial diagrammatic recipes."""
        if not player_id or not player_id.strip():
            raise ContractViolation("player_id must be non-empty.")
        if isinstance(player_slot_index, bool) or not isinstance(player_slot_index, int) or player_slot_index < 0:
            raise ContractViolation("player_slot_index must be a non-negative integer.")
        if not (1 <= recipes_per_book <= len(MASTER_RECIPE_CATALOG)):
            raise ContractViolation("recipes_per_book out of bounds.")

        total = len(MASTER_RECIPE_CATALOG)
        start = (player_slot_index * recipes_per_book) % total
        assigned: List[Dict[str, Any]] = []
        for offset in range(recipes_per_book):
            assigned.append(dict(MASTER_RECIPE_CATALOG[(start + offset) % total]))

        self._player_books[player_id] = assigned
        return {
            "player_id": player_id,
            "book_id": f"BOOK_{player_id.upper()}_{start}",
            "recipe_count": len(assigned),
            "recipes": assigned,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }

    def get_player_book(self, player_id: str) -> List[Dict[str, Any]]:
        if player_id not in self._player_books:
            raise ContractViolation(f"No recipe book registered for player '{player_id}'.")
        return list(self._player_books[player_id])

    def trade_recipes_between_players(
        self,
        player_a: str,
        recipe_from_a: str,
        player_b: str,
        recipe_from_b: str,
    ) -> Dict[str, Any]:
        """Atomically exchange diagrammatic recipes between two players' recipe books."""
        if player_a == player_b:
            raise ContractViolation("Player cannot trade recipes with themselves (Delta S = 0).")
        if player_a not in self._player_books or player_b not in self._player_books:
            raise ContractViolation("Both trading players must hold registered recipe books.")

        book_a = self._player_books[player_a]
        book_b = self._player_books[player_b]

        item_a = next((r for r in book_a if r["recipe_id"] == recipe_from_a), None)
        item_b = next((r for r in book_b if r["recipe_id"] == recipe_from_b), None)
        if item_a is None or item_b is None:
            raise ContractViolation("Requested trade recipe missing from sender's recipe book (Delta S = 0).")

        if any(r["recipe_id"] == recipe_from_b for r in book_a) or any(
            r["recipe_id"] == recipe_from_a for r in book_b
        ):
            raise ContractViolation("Duplicate recipe exchange rejected to preserve unique book progression.")

        # Atomic swap commit
        self._player_books[player_a] = [r for r in book_a if r["recipe_id"] != recipe_from_a] + [item_b]
        self._player_books[player_b] = [r for r in book_b if r["recipe_id"] != recipe_from_b] + [item_a]

        return {
            "trade_status": "COMMITTED",
            "player_a": player_a,
            "player_a_received": recipe_from_b,
            "player_b": player_b,
            "player_b_received": recipe_from_a,
            "uma_ceiling": UMA_SATURATION_THRESHOLD,
            "vital_max_hp_invariant": VITAL_MAX_HP,
        }
