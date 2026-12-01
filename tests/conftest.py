from __future__ import annotations

import shutil
import uuid
from pathlib import PureWindowsPath
from pathlib import Path

import pytest

from swmm_pilot.scenarios.astlingen_assets import (
    ASTLINGEN_UPSTREAM_FILENAMES,
    ensure_astlingen_assets,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _normalize_local_astlingen_input(input_path: Path) -> Path:
    if not input_path.exists():
        return input_path

    lines = input_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    changed = False
    normalized: list[str] = []
    known_asset_names = set(ASTLINGEN_UPSTREAM_FILENAMES)

    for line in lines:
        stripped = line.strip()
        if "FILE" not in stripped or '"' not in line:
            normalized.append(line)
            continue

        prefix, quote, remainder = line.partition('"')
        raw_path, quote2, suffix = remainder.partition('"')
        if not quote2:
            normalized.append(line)
            continue

        basename = PureWindowsPath(raw_path).name
        if basename in known_asset_names:
            normalized.append(f'{prefix}"{basename}"{suffix}')
            changed = changed or (basename != raw_path)
            continue

        normalized.append(line)

    if changed:
        input_path.write_text("\n".join(normalized) + "\n", encoding="utf-8")
    return input_path


def _ensure_test_astlingen_input(repo_root: Path) -> Path:
    """Provide the upstream Astlingen model and rainfall files in tests/data/astlingen/.

    The upstream files are not committed. Missing ones are copied from the
    tutorial download folder when available, otherwise downloaded.
    """
    target_dir = repo_root / "tests" / "data" / "astlingen"
    target_dir.mkdir(parents=True, exist_ok=True)
    tutorial_dir = repo_root / "data" / "tutorial" / "astlingen"
    for filename in ASTLINGEN_UPSTREAM_FILENAMES:
        source = tutorial_dir / filename
        destination = target_dir / filename
        if source.exists() and not destination.exists():
            shutil.copy2(source, destination)
    return _normalize_local_astlingen_input(
        ensure_astlingen_assets(target_dir=target_dir).input_file
    )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def astlingen_inp(repo_root: Path) -> Path:
    return _ensure_test_astlingen_input(repo_root)


@pytest.fixture(scope="session")
def astlingen_hotstart(repo_root: Path) -> Path:
    return repo_root / "tests" / "data" / "astlingen" / "Astlingen_SWMM_hotstart_DWF.hsf"


@pytest.fixture(scope="session")
def swmm_test_inp(repo_root: Path) -> Path:
    return repo_root / "tests" / "data" / "swmm_test.inp"


@pytest.fixture
def runtime_tmp_dir(repo_root: Path) -> Path:
    base_dir = repo_root / "tests" / "_runtime_tmp"
    base_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = base_dir / uuid.uuid4().hex
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield temp_dir
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
