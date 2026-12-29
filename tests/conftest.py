"""Pytest configuration and fixtures for tests."""

import os
import pytest
from pathlib import Path


def get_starter_kit_dir() -> Path | None:
    starter_kit = os.environ.get("STARTER_KIT_DIR")
    if starter_kit:
        path = Path(starter_kit)
        if path.exists():
            return path
    # Auto-detect parent of ai-interviewer if valid kit
    parent = Path(__file__).resolve().parents[2]
    if (parent / "harness" / "__init__.py").exists() and (parent / "candidates").exists():
        return parent
    return None


@pytest.fixture(scope="session")
def starter_kit_dir() -> Path:
    path = get_starter_kit_dir()
    if path is None:
        pytest.skip("STARTER_KIT_DIR environment variable not set or invalid")
    return path


def _cand_fixture(starter_kit_dir: Path, cid: str) -> Path:
    path = starter_kit_dir / "candidates" / cid
    if not path.exists():
        pytest.skip(f"Candidate directory not found: {path}")
    return path


@pytest.fixture(scope="session")
def candidate_01_dir(starter_kit_dir: Path) -> Path:
    return _cand_fixture(starter_kit_dir, "candidate_01")


@pytest.fixture(scope="session")
def candidate_02_dir(starter_kit_dir: Path) -> Path:
    return _cand_fixture(starter_kit_dir, "candidate_02")


@pytest.fixture(scope="session")
def candidate_03_dir(starter_kit_dir: Path) -> Path:
    return _cand_fixture(starter_kit_dir, "candidate_03")


@pytest.fixture(scope="session")
def candidate_04_dir(starter_kit_dir: Path) -> Path:
    return _cand_fixture(starter_kit_dir, "candidate_04")


@pytest.fixture(scope="session")
def candidate_05_dir(starter_kit_dir: Path) -> Path:
    return _cand_fixture(starter_kit_dir, "candidate_05")


@pytest.fixture(scope="session")
def candidate_06_dir(starter_kit_dir: Path) -> Path:
    return _cand_fixture(starter_kit_dir, "candidate_06")
