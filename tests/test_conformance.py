"""Mechanical conformance gates: AST zero-magic-literals, domain-agnostic naming, dashes, and grid."""

from __future__ import annotations

from pathlib import Path
import pytest

from caption_geometry_engine.gates import (
    scan_ast_numeric_literals,
    scan_domain_agnostic_naming,
    scan_forbidden_dashes,
)
from caption_geometry_engine.grid_runtime import ConfigError, GridLedger, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src" / "caption_geometry_engine"
SKILL_FILE = Path("/home/username/.agents/skills/caption-geometry-engine/SKILL.md")


def test_zero_hardcoded_numeric_literals_in_src() -> None:
    sources = sorted(SRC_DIR.glob("*.py"))
    assert len(sources) >= 8
    violations = scan_ast_numeric_literals(sources)
    assert violations == [], f"Non-identity numeric literals found: {violations}"


def test_domain_agnostic_naming_gate() -> None:
    paths = sorted(SRC_DIR.glob("*.py")) + sorted((REPO_ROOT / "config").glob("*.json"))
    violations = scan_domain_agnostic_naming(paths)
    assert violations == [], f"Domain-coupled names found: {violations}"


def test_zero_forbidden_em_dashes_across_repo_and_skill() -> None:
    candidates: list[Path] = []
    for folder in (SRC_DIR, REPO_ROOT / "tests", REPO_ROOT / "config", REPO_ROOT / ".github"):
        candidates.extend(path for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    for root_file in ("README.md", "LICENSE", "pyproject.toml", ".gitignore"):
        target = REPO_ROOT / root_file
        if target.is_file():
            candidates.append(target)
    if SKILL_FILE.is_file():
        candidates.append(SKILL_FILE)
    violations = scan_forbidden_dashes(candidates)
    assert violations == [], f"Forbidden em dashes found: {violations}"


def test_grid_constraints_clamping_expansion_and_ledger() -> None:
    cfg = load_config("default")
    clamped = load_config("default", overrides={"min_words_per_cue": 6, "max_words_per_cue": 4})
    assert clamped.param("min_words_per_cue") == 4
    with pytest.raises(ConfigError):
        load_config("default", overrides={"min_words_per_cue": 4, "target_words_per_cue": 2})

    expanded = cfg.grid.expand_axis("hud_window_words", "high")
    assert expanded.generation == cfg.grid.generation + 1
    assert expanded.axes["hud_window_words"].high > cfg.grid.axes["hud_window_words"].high

    ledger = GridLedger(lifecycle_order=cfg.grid.lifecycle_order)
    assert ledger.current_stage("probe") == "represented"
    assert ledger.advance("probe", "verified") == "verified"
    with pytest.raises(ConfigError):
        ledger.advance("probe", "proposed")
