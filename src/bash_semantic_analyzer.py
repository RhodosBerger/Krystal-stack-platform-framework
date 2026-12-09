#!/usr/bin/env python3
"""
================================================================================
KRYSTAL-STACK: BASH SEMANTIC ANALYZER (NS_BASH_01)
================================================================================
Module: src/bash_semantic_analyzer.py
Purpose: Parse bash commands into AST and decompose into semantic primitives
Constitutional Invariant: VITAL_MAX_HP == 6
================================================================================
"""

from __future__ import annotations

import bashlex
import re
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from krystal_kernel.constants import VITAL_MAX_HP, ContractViolation
from krystal_kernel.sovereign_bot_scale_dimensioner import LayerSystemId


if VITAL_MAX_HP != 6:
    raise ContractViolation(f"Constitutional invariant breach: VITAL_MAX_HP must be 6, got {VITAL_MAX_HP}")


# ==============================================================================
# 1. SEMANTIC PRIMITIVE TAXONOMY
# ==============================================================================

class BashOpType(str, Enum):
    """Semantic classification of bash operations."""
    FILE_READ        = "FILE_READ"
    FILE_WRITE       = "FILE_WRITE"
    PROCESS_SPAWN    = "PROCESS_SPAWN"
    PIPE             = "PIPE"
    REDIRECT         = "REDIRECT"
    NETWORK          = "NETWORK"
    PACKAGE          = "PACKAGE"
    VARIABLE         = "VARIABLE"
    CONTROL_FLOW     = "CONTROL_FLOW"
    UNKNOWN          = "UNKNOWN"


@dataclass(frozen=True)
class SemanticPrimitive:
    """
    Atomic semantic unit extracted from bash AST.
    Each primitive represents one classifiable operation with metadata.
    """
    primitive_id: str
    op_type: BashOpType
    raw_text: str
    args: List[str]
    flags: List[str]
    position: Tuple[int, int]  # (start_byte, end_byte) in source
    confidence: float  # [0.0, 1.0] classification confidence
    layer_affinity: LayerSystemId
    strategy_tier: str  # READ_ONLY, MUTATING_LOCAL, MUTATING_SYSTEM, PRIVILEGED, LONG_RUNNING
    constraint_bounds: Dict[str, Any]
    rollback_plan: str
    risk_score: float  # [0.0, 1.0]
    vital_max_hp: int = VITAL_MAX_HP

    def __post_init__(self) -> None:
        if self.vital_max_hp != VITAL_MAX_HP:
            raise ContractViolation(f"VITAL_MAX_HP breach in SemanticPrimitive: {self.vital_max_hp} != {VITAL_MAX_HP}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["op_type"] = self.op_type.value
        d["layer_affinity"] = self.layer_affinity.value
        d["position"] = list(self.position)
        return d


@dataclass
class BashAST:
    """Wrapper around bashlex AST with utility methods."""
    root_nodes: List[bashlex.ast.node]
    source_text: str
    parse_errors: List[str]

    def all_nodes(self) -> List[bashlex.ast.node]:
        """Flatten AST into list of all nodes (pre-order traversal)."""
        nodes = []
        for root in self.root_nodes:
            nodes.extend(self._flatten(root))
        return nodes

    def _flatten(self, node: bashlex.ast.node) -> List[bashlex.ast.node]:
        result = [node]
        for child in getattr(node, "parts", []) + getattr(node, "list", []) + getattr(node, "then", []) + getattr(node, "else", []):
            if isinstance(child, bashlex.ast.node):
                result.extend(self._flatten(child))
        return result


# ==============================================================================
# 2. BASH SEMANTIC ANALYZER
# ==============================================================================

class BashSemanticAnalyzer:
    """
    Parses bash commands/scripts and decomposes into semantic primitives.
    Uses bashlex for robust parsing; falls back to regex for unparsable fragments.
    """

    # Command -> op_type mapping (high-confidence patterns)
    COMMAND_OP_MAP: Dict[str, BashOpType] = {
        # File reads
        "cat": BashOpType.FILE_READ,
        "head": BashOpType.FILE_READ,
        "tail": BashOpType.FILE_READ,
        "grep": BashOpType.FILE_READ,
        "awk": BashOpType.FILE_READ,
        "less": BashOpType.FILE_READ,
        "more": BashOpType.FILE_READ,
        "zcat": BashOpType.FILE_READ,
        "bzcat": BashOpType.FILE_READ,
        "xzcat": BashOpType.FILE_READ,
        "od": BashOpType.FILE_READ,
        "hexdump": BashOpType.FILE_READ,
        "xxd": BashOpType.FILE_READ,
        "stat": BashOpType.FILE_READ,
        "ls": BashOpType.FILE_READ,
        "find": BashOpType.FILE_READ,
        "locate": BashOpType.FILE_READ,
        "which": BashOpType.FILE_READ,
        "type": BashOpType.FILE_READ,
        "file": BashOpType.FILE_READ,
        "diff": BashOpType.FILE_READ,
        "cmp": BashOpType.FILE_READ,
        "sort": BashOpType.FILE_READ,
        "uniq": BashOpType.FILE_READ,
        "cut": BashOpType.FILE_READ,
        "wc": BashOpType.FILE_READ,
        "md5sum": BashOpType.FILE_READ,
        "sha256sum": BashOpType.FILE_READ,
        "sha1sum": BashOpType.FILE_READ,
        "base64": BashOpType.FILE_READ,
        "iconv": BashOpType.FILE_READ,
        "tr": BashOpType.FILE_READ,
        "expand": BashOpType.FILE_READ,
        "unexpand": BashOpType.FILE_READ,
        "fold": BashOpType.FILE_READ,
        "fmt": BashOpType.FILE_READ,
        "pr": BashOpType.FILE_READ,
        "nl": BashOpType.FILE_READ,
        "tac": BashOpType.FILE_READ,
        "rev": BashOpType.FILE_READ,
        "shuf": BashOpType.FILE_READ,
        "comm": BashOpType.FILE_READ,
        "join": BashOpType.FILE_READ,
        "paste": BashOpType.FILE_READ,

        # File writes
        "tee": BashOpType.FILE_WRITE,
        "sed": BashOpType.FILE_WRITE,  # with -i
        "cp": BashOpType.FILE_WRITE,
        "mv": BashOpType.FILE_WRITE,
        "rm": BashOpType.FILE_WRITE,
        "mkdir": BashOpType.FILE_WRITE,
        "rmdir": BashOpType.FILE_WRITE,
        "touch": BashOpType.FILE_WRITE,
        "chmod": BashOpType.FILE_WRITE,
        "chown": BashOpType.FILE_WRITE,
        "chgrp": BashOpType.FILE_WRITE,
        "ln": BashOpType.FILE_WRITE,
        "dd": BashOpType.FILE_WRITE,
        "truncate": BashOpType.FILE_WRITE,
        "shred": BashOpType.FILE_WRITE,
        "wipe": BashOpType.FILE_WRITE,
        "sponge": BashOpType.FILE_WRITE,

        # Process spawn
        "nohup": BashOpType.PROCESS_SPAWN,
        "disown": BashOpType.PROCESS_SPAWN,
        "setsid": BashOpType.PROCESS_SPAWN,
        "exec": BashOpType.PROCESS_SPAWN,
        "timeout": BashOpType.PROCESS_SPAWN,
        "nice": BashOpType.PROCESS_SPAWN,
        "renice": BashOpType.PROCESS_SPAWN,
        "ionice": BashOpType.PROCESS_SPAWN,
        "chrt": BashOpType.PROCESS_SPAWN,
        "systemd-run": BashOpType.PROCESS_SPAWN,

        # Pipes
        "xargs": BashOpType.PIPE,
        "parallel": BashOpType.PIPE,

        # Network
        "curl": BashOpType.NETWORK,
        "wget": BashOpType.NETWORK,
        "wget2": BashOpType.NETWORK,
        "aria2c": BashOpType.NETWORK,
        "ssh": BashOpType.NETWORK,
        "scp": BashOpType.NETWORK,
        "sftp": BashOpType.NETWORK,
        "rsync": BashOpType.NETWORK,
        "nc": BashOpType.NETWORK,
        "netcat": BashOpType.NETWORK,
        "socat": BashOpType.NETWORK,
        "telnet": BashOpType.NETWORK,
        "ftp": BashOpType.NETWORK,
        "tftp": BashOpType.NETWORK,

        # Package management
        "apt": BashOpType.PACKAGE,
        "apt-get": BashOpType.PACKAGE,
        "apt-cache": BashOpType.PACKAGE,
        "dpkg": BashOpType.PACKAGE,
        "rpm": BashOpType.PACKAGE,
        "yum": BashOpType.PACKAGE,
        "dnf": BashOpType.PACKAGE,
        "pacman": BashOpType.PACKAGE,
        "pip": BashOpType.PACKAGE,
        "pip3": BashOpType.PACKAGE,
        "pipx": BashOpType.PACKAGE,
        "poetry": BashOpType.PACKAGE,
        "conda": BashOpType.PACKAGE,
        "mamba": BashOpType.PACKAGE,
        "npm": BashOpType.PACKAGE,
        "yarn": BashOpType.PACKAGE,
        "pnpm": BashOpType.PACKAGE,
        "cargo": BashOpType.PACKAGE,
        "go": BashOpType.PACKAGE,
        "gem": BashOpType.PACKAGE,
        "bundle": BashOpType.PACKAGE,
        "composer": BashOpType.PACKAGE,
        "luarocks": BashOpType.PACKAGE,
        "flatpak": BashOpType.PACKAGE,
        "snap": BashOpType.PACKAGE,
        "brew": BashOpType.PACKAGE,
        "port": BashOpType.PACKAGE,
        "emerge": BashOpType.PACKAGE,
        "nix-env": BashOpType.PACKAGE,
        "guix": BashOpType.PACKAGE,

        # Control flow
        "if": BashOpType.CONTROL_FLOW,
        "then": BashOpType.CONTROL_FLOW,
        "else": BashOpType.CONTROL_FLOW,
        "elif": BashOpType.CONTROL_FLOW,
        "fi": BashOpType.CONTROL_FLOW,
        "for": BashOpType.CONTROL_FLOW,
        "while": BashOpType.CONTROL_FLOW,
        "until": BashOpType.CONTROL_FLOW,
        "case": BashOpType.CONTROL_FLOW,
        "esac": BashOpType.CONTROL_FLOW,
        "select": BashOpType.CONTROL_FLOW,
        "break": BashOpType.CONTROL_FLOW,
        "continue": BashOpType.CONTROL_FLOW,
        "return": BashOpType.CONTROL_FLOW,
        "exit": BashOpType.CONTROL_FLOW,

        # Variable
        "export": BashOpType.VARIABLE,
        "declare": BashOpType.VARIABLE,
        "local": BashOpType.VARIABLE,
        "readonly": BashOpType.VARIABLE,
        "unset": BashOpType.VARIABLE,
        "source": BashOpType.VARIABLE,
        ".": BashOpType.VARIABLE,
        "eval": BashOpType.VARIABLE,
        "set": BashOpType.VARIABLE,
        "shopt": BashOpType.VARIABLE,
    }

    # Redirection operators -> op_type
    REDIRECT_OP_MAP: Dict[str, BashOpType] = {
        ">": BashOpType.FILE_WRITE,
        ">>": BashOpType.FILE_WRITE,
        "<": BashOpType.FILE_READ,
        "<<": BashOpType.FILE_READ,
        "<<<": BashOpType.FILE_READ,
        "2>": BashOpType.FILE_WRITE,
        "2>>": BashOpType.FILE_WRITE,
        "&>": BashOpType.FILE_WRITE,
        "&>>": BashOpType.FILE_WRITE,
        ">|": BashOpType.FILE_WRITE,
    }

    def __init__(self) -> None:
        pass

    def parse(self, command: str) -> BashAST:
        """
        Parse bash command/script into AST.
        Returns BashAST with root nodes and any parse errors.
        """
        if not command or not command.strip():
            raise ContractViolation("Empty bash command", violation_code="ERR_BASH_EMPTY")

        parse_errors: List[str] = []
        root_nodes: List[bashlex.ast.node] = []

        try:
            parsed = bashlex.parse(command)
            root_nodes = parsed
        except bashlex.errors.ParsingError as e:
            parse_errors.append(f"Bashlex parse error: {e}")
            # Try to recover by splitting on newlines/semicolons
            root_nodes = self._fallback_parse(command, parse_errors)
        except Exception as e:
            parse_errors.append(f"Unexpected parse error: {e}")
            root_nodes = self._fallback_parse(command, parse_errors)

        return BashAST(
            root_nodes=root_nodes,
            source_text=command,
            parse_errors=parse_errors
        )

    def _fallback_parse(self, command: str, parse_errors: List[str]) -> List[bashlex.ast.node]:
        """Fallback: split on statement boundaries and parse individually."""
        nodes: List[bashlex.ast.node] = []
        # Split on semicolons, newlines, &&, || (but not inside quotes)
        statements = self._split_statements(command)
        for stmt in statements:
            stmt = stmt.strip()
            if not stmt:
                continue
            try:
                parsed = bashlex.parse(stmt)
                nodes.extend(parsed)
            except Exception as e:
                parse_errors.append(f"Fallback parse failed for '{stmt[:50]}...': {e}")
        return nodes

    def _split_statements(self, command: str) -> List[str]:
        """Split command into individual statements respecting quotes."""
        result = []
        current = []
        in_single = False
        in_double = False
        escape = False

        for char in command:
            if escape:
                current.append(char)
                escape = False
                continue

            if char == "\\" and not in_single:
                escape = True
                current.append(char)
                continue

            if char == "'" and not in_double:
                in_single = not in_single
                current.append(char)
                continue

            if char == '"' and not in_single:
                in_double = not in_double
                current.append(char)
                continue

            if char in ";\n" and not in_single and not in_double:
                stmt = "".join(current).strip()
                if stmt:
                    result.append(stmt)
                current = []
                continue

            current.append(char)

        if current:
            stmt = "".join(current).strip()
            if stmt:
                result.append(stmt)

        return result

    def decompose(self, ast: BashAST) -> List[SemanticPrimitive]:
        """
        Decompose AST into semantic primitives.
        Returns list of classified primitives with strategy metadata.
        """
        primitives: List[SemanticPrimitive] = []
        primitive_counter = 0

        for node in ast.all_nodes():
            prim = self._classify_node(node, ast.source_text, primitive_counter)
            if prim:
                primitives.append(prim)
                primitive_counter += 1

        # If no primitives found (parse failed), try regex-based extraction
        if not primitives and ast.source_text.strip():
            primitives = self._regex_fallback(ast.source_text, primitive_counter)

        return primitives

    def _classify_node(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify a single AST node into a semantic primitive."""
        node_type = node.kind

        if node_type == "command":
            return self._classify_command(node, source, counter)
        elif node_type == "pipe":
            return self._classify_pipe(node, source, counter)
        elif node_type == "redirect":
            return self._classify_redirect(node, source, counter)
        elif node_type == "for" or node_type == "while" or node_type == "until":
            return self._classify_loop(node, source, counter)
        elif node_type == "if":
            return self._classify_if(node, source, counter)
        elif node_type == "case":
            return self._classify_case(node, source, counter)
        elif node_type == "function":
            return self._classify_function(node, source, counter)
        elif node_type == "list":
            return self._classify_list(node, source, counter)

        return None

    def _classify_command(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify a command node (simple command with args)."""
        parts = getattr(node, "parts", [])
        if not parts:
            return None

        # Get command word (first part)
        cmd_word = self._extract_word(parts[0])
        if not cmd_word:
            return None

        # Extract args and flags
        args = []
        flags = []
        for part in parts[1:]:
            word = self._extract_word(part)
            if word:
                if word.startswith("-"):
                    flags.append(word)
                else:
                    args.append(word)

        # Determine op_type
        base_cmd = cmd_word.split("/")[-1]  # strip path
        op_type = self.COMMAND_OP_MAP.get(base_cmd, BashOpType.UNKNOWN)

        # Special cases
        if base_cmd == "sed" and "-i" in flags:
            op_type = BashOpType.FILE_WRITE

        # Get position
        pos = getattr(node, "pos", (0, 0))
        if isinstance(pos, tuple) and len(pos) == 2:
            position = pos
        else:
            position = (0, len(source))

        # Get raw text
        raw_text = source[position[0]:position[1]] if position[1] <= len(source) else cmd_word

        # Confidence based on known command mapping
        confidence = 0.95 if base_cmd in self.COMMAND_OP_MAP else 0.3

        # Map to strategy metadata
        layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(op_type, base_cmd, flags)

        return SemanticPrimitive(
            primitive_id=f"prim_{counter:04d}",
            op_type=op_type,
            raw_text=raw_text,
            args=args,
            flags=flags,
            position=position,
            confidence=confidence,
            layer_affinity=layer_affinity,
            strategy_tier=strategy_tier,
            constraint_bounds=constraint_bounds,
            rollback_plan=rollback_plan,
            risk_score=risk_score,
        )

    def _classify_pipe(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify a pipe node."""
        pos = getattr(node, "pos", (0, 0))
        raw_text = source[pos[0]:pos[1]] if isinstance(pos, tuple) and pos[1] <= len(source) else "|"

        layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(BashOpType.PIPE, "|", [])

        return SemanticPrimitive(
            primitive_id=f"prim_{counter:04d}",
            op_type=BashOpType.PIPE,
            raw_text=raw_text,
            args=[],
            flags=[],
            position=pos if isinstance(pos, tuple) else (0, 0),
            confidence=0.9,
            layer_affinity=layer_affinity,
            strategy_tier=strategy_tier,
            constraint_bounds=constraint_bounds,
            rollback_plan=rollback_plan,
            risk_score=risk_score,
        )

    def _classify_redirect(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify a redirection node."""
        # bashlex redirect node has: input, output, here_doc, etc.
        redirect_type = getattr(node, "type", "")
        op_type = self.REDIRECT_OP_MAP.get(redirect_type, BashOpType.REDIRECT)

        pos = getattr(node, "pos", (0, 0))
        raw_text = source[pos[0]:pos[1]] if isinstance(pos, tuple) and pos[1] <= len(source) else redirect_type

        layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(op_type, redirect_type, [])

        return SemanticPrimitive(
            primitive_id=f"prim_{counter:04d}",
            op_type=op_type,
            raw_text=raw_text,
            args=[redirect_type],
            flags=[],
            position=pos if isinstance(pos, tuple) else (0, 0),
            confidence=0.85,
            layer_affinity=layer_affinity,
            strategy_tier=strategy_tier,
            constraint_bounds=constraint_bounds,
            rollback_plan=rollback_plan,
            risk_score=risk_score,
        )

    def _classify_loop(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify loop constructs (for, while, until)."""
        pos = getattr(node, "pos", (0, 0))
        raw_text = source[pos[0]:pos[1]] if isinstance(pos, tuple) and pos[1] <= len(source) else node.kind

        layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(BashOpType.CONTROL_FLOW, node.kind, [])

        return SemanticPrimitive(
            primitive_id=f"prim_{counter:04d}",
            op_type=BashOpType.CONTROL_FLOW,
            raw_text=raw_text,
            args=[],
            flags=[],
            position=pos if isinstance(pos, tuple) else (0, 0),
            confidence=0.8,
            layer_affinity=layer_affinity,
            strategy_tier=strategy_tier,
            constraint_bounds=constraint_bounds,
            rollback_plan=rollback_plan,
            risk_score=risk_score,
        )

    def _classify_if(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify if/then/else/fi constructs."""
        pos = getattr(node, "pos", (0, 0))
        raw_text = source[pos[0]:pos[1]] if isinstance(pos, tuple) and pos[1] <= len(source) else "if"

        layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(BashOpType.CONTROL_FLOW, "if", [])

        return SemanticPrimitive(
            primitive_id=f"prim_{counter:04d}",
            op_type=BashOpType.CONTROL_FLOW,
            raw_text=raw_text,
            args=[],
            flags=[],
            position=pos if isinstance(pos, tuple) else (0, 0),
            confidence=0.8,
            layer_affinity=layer_affinity,
            strategy_tier=strategy_tier,
            constraint_bounds=constraint_bounds,
            rollback_plan=rollback_plan,
            risk_score=risk_score,
        )

    def _classify_case(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify case/esac constructs."""
        pos = getattr(node, "pos", (0, 0))
        raw_text = source[pos[0]:pos[1]] if isinstance(pos, tuple) and pos[1] <= len(source) else "case"

        layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(BashOpType.CONTROL_FLOW, "case", [])

        return SemanticPrimitive(
            primitive_id=f"prim_{counter:04d}",
            op_type=BashOpType.CONTROL_FLOW,
            raw_text=raw_text,
            args=[],
            flags=[],
            position=pos if isinstance(pos, tuple) else (0, 0),
            confidence=0.8,
            layer_affinity=layer_affinity,
            strategy_tier=strategy_tier,
            constraint_bounds=constraint_bounds,
            rollback_plan=rollback_plan,
            risk_score=risk_score,
        )

    def _classify_function(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify function definitions."""
        pos = getattr(node, "pos", (0, 0))
        raw_text = source[pos[0]:pos[1]] if isinstance(pos, tuple) and pos[1] <= len(source) else "function"

        layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(BashOpType.VARIABLE, "function", [])

        return SemanticPrimitive(
            primitive_id=f"prim_{counter:04d}",
            op_type=BashOpType.VARIABLE,
            raw_text=raw_text,
            args=[],
            flags=[],
            position=pos if isinstance(pos, tuple) else (0, 0),
            confidence=0.7,
            layer_affinity=layer_affinity,
            strategy_tier=strategy_tier,
            constraint_bounds=constraint_bounds,
            rollback_plan=rollback_plan,
            risk_score=risk_score,
        )

    def _classify_list(self, node: bashlex.ast.node, source: str, counter: int) -> Optional[SemanticPrimitive]:
        """Classify command lists (semicolon, &&, || separated)."""
        # Lists are containers; classify their children instead
        return None

    def _extract_word(self, part: bashlex.ast.node) -> Optional[str]:
        """Extract literal word from a bashlex word node."""
        # bashlex WordNode has a 'word' attribute directly
        if part.kind == "word":
            if hasattr(part, "word") and part.word:
                return part.word
            # Fallback: try to extract from parts
            return "".join(p.value for p in getattr(part, "parts", []) if p.kind == "literal")
        elif part.kind == "literal":
            return part.value
        return None

    def _get_strategy_metadata(
        self,
        op_type: BashOpType,
        cmd: str,
        flags: List[str]
    ) -> Tuple[LayerSystemId, str, Dict[str, Any], str, float]:
        """Map op_type to strategy metadata (layer, tier, bounds, rollback, risk)."""

        # Default metadata - bash commands map to cognitive (L3) and constitutional (L5) layers
        # which have appropriate latency budgets for command execution (MACRO/EPOCH scales)
        meta: Dict[BashOpType, Tuple[LayerSystemId, str, Dict[str, Any], str, float]] = {
            BashOpType.FILE_READ: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "READ_ONLY",
                {"max_memory": 0.5, "max_latency_ms": 5000, "max_concurrency": 16},
                "No rollback needed (read-only)",
                0.1
            ),
            BashOpType.FILE_WRITE: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "MUTATING_LOCAL",
                {"max_memory": 0.6, "max_latency_ms": 10000, "max_concurrency": 4},
                "Backup file before write; restore on failure",
                0.4
            ),
            BashOpType.PROCESS_SPAWN: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "MUTATING_LOCAL",
                {"max_memory": 0.7, "max_latency_ms": 30000, "max_concurrency": 4, "timeout_s": 300},
                "Track PID; send SIGTERM on rollback",
                0.5
            ),
            BashOpType.PIPE: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "MUTATING_LOCAL",
                {"max_memory": 0.5, "max_latency_ms": 100, "max_concurrency": 8},
                "No direct rollback; upstream processes may need termination",
                0.3
            ),
            BashOpType.REDIRECT: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "MUTATING_LOCAL",
                {"max_memory": 0.5, "max_latency_ms": 5000, "max_concurrency": 8},
                "Same as FILE_WRITE/FILE_READ depending on direction",
                0.3
            ),
            BashOpType.NETWORK: (
                LayerSystemId.L7_BACKPRESSURE_CONTROLLER,
                "MUTATING_SYSTEM",
                {"max_memory": 0.6, "max_latency_ms": 30000, "max_concurrency": 4, "uma_ceiling": 0.78},
                "Close connections; cleanup temp files",
                0.6
            ),
            BashOpType.PACKAGE: (
                LayerSystemId.L5_CONSTITUTIONAL_GATE,
                "PRIVILEGED",
                {"max_memory": 0.8, "max_latency_ms": 300000, "max_concurrency": 1, "requires_sudo": True, "timeout_s": 600},
                "Package removal with autoremove; config backup",
                0.8
            ),
            BashOpType.VARIABLE: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "READ_ONLY",
                {"max_memory": 0.1, "max_latency_ms": 1000, "max_concurrency": 64},
                "Unset variable; restore previous value if tracked",
                0.05
            ),
            BashOpType.CONTROL_FLOW: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "LONG_RUNNING",
                {"max_memory": 0.5, "max_latency_ms": 3600000, "max_concurrency": 4, "max_iterations": 10000},
                "Break/continue handling; loop counter tracking",
                0.5
            ),
            BashOpType.UNKNOWN: (
                LayerSystemId.L3_COGNITIVE_CADENCE,
                "READ_ONLY",
                {"max_memory": 0.5, "max_latency_ms": 10000, "max_concurrency": 4},
                "Manual review required",
                0.7
            ),
        }

        return meta.get(op_type, meta[BashOpType.UNKNOWN])

    def _regex_fallback(self, source: str, counter: int) -> List[SemanticPrimitive]:
        """Regex-based extraction for unparsable commands."""
        primitives: List[SemanticPrimitive] = []

        # Simple pattern: first word is command
        match = re.match(r"^\s*([a-zA-Z0-9_./-]+)", source.strip())
        if match:
            cmd = match.group(1).split("/")[-1]
            op_type = self.COMMAND_OP_MAP.get(cmd, BashOpType.UNKNOWN)

            layer_affinity, strategy_tier, constraint_bounds, rollback_plan, risk_score = self._get_strategy_metadata(op_type, cmd, [])

            primitives.append(SemanticPrimitive(
                primitive_id=f"prim_{counter:04d}",
                op_type=op_type,
                raw_text=source[:200],
                args=[],
                flags=[],
                position=(0, min(len(source), 200)),
                confidence=0.4,
                layer_affinity=layer_affinity,
                strategy_tier=strategy_tier,
                constraint_bounds=constraint_bounds,
                rollback_plan=rollback_plan,
                risk_score=risk_score,
            ))

        return primitives


# ==============================================================================
# 3. DIAGNOSTIC ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("=== Krystal Bash Semantic Analyzer Diagnostic ===")
    assert VITAL_MAX_HP == 6

    analyzer = BashSemanticAnalyzer()

    test_commands = [
        "cat /etc/passwd | grep root",
        "sed -i 's/foo/bar/g' config.txt",
        "curl -X POST https://api.example.com/data -d '{\"key\":\"value\"}'",
        "apt-get update && apt-get install -y vim",
        "for i in {1..10}; do echo $i; done",
        "export PATH=/usr/local/bin:$PATH",
    ]

    for cmd in test_commands:
        print(f"\nAnalyzing: {cmd}")
        ast = analyzer.parse(cmd)
        primitives = analyzer.decompose(ast)
        for p in primitives:
            print(f"  [{p.op_type.value}] {p.raw_text[:60]} -> {p.layer_affinity.value} / {p.strategy_tier} (risk={p.risk_score:.2f})")

    print("\n✓ BashSemanticAnalyzer operational with VITAL_MAX_HP == 6 invariant.")
