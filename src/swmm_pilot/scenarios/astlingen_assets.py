"""Helpers for fetching external Astlingen benchmark assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PureWindowsPath
from pathlib import Path
from typing import Final
from urllib.error import URLError
from urllib.request import Request, urlopen


ASTLINGEN_UPSTREAM_REPO_URL: Final[str] = "https://github.com/open-toolbox/SWMM-Astlingen"
ASTLINGEN_UPSTREAM_REF: Final[str] = "master"
_ASTLINGEN_UPSTREAM_RAW_REPO_URL: Final[str] = "https://raw.githubusercontent.com/open-toolbox/SWMM-Astlingen"
ASTLINGEN_UPSTREAM_RAW_BASE_URL: Final[str] = f"{_ASTLINGEN_UPSTREAM_RAW_REPO_URL}/{ASTLINGEN_UPSTREAM_REF}"
ASTLINGEN_UPSTREAM_FILENAMES: Final[tuple[str, ...]] = (
    "Astlingen_SWMM.inp",
    "1Astlingen_Erft1.txt",
    "2Astlingen_Erft2.txt",
    "3Astlingen_Erft3.txt",
    "4Astlingen_Erft4.txt",
    "EFD_Control.txt",
    "Readme.txt",
    "astingen.jpg",
)


@dataclass(frozen=True)
class AstlingenAssetBundle:
    """Resolved local paths for one fetched Astlingen benchmark asset set."""

    root_dir: Path
    input_file: Path
    rain_files: tuple[Path, ...]
    control_rules_file: Path
    readme_file: Path
    backdrop_image: Path


def ensure_astlingen_assets(
    *,
    target_dir: str | Path,
    ref: str = ASTLINGEN_UPSTREAM_REF,
    overwrite: bool = False,
    timeout_s: float = 60.0,
) -> AstlingenAssetBundle:
    """Fetch the upstream Astlingen benchmark assets into one local cache dir.

    Missing files are downloaded from the given upstream Git ref. Existing
    files are reused unless ``overwrite=True`` is requested.
    """

    root_dir = Path(target_dir).resolve()
    root_dir.mkdir(parents=True, exist_ok=True)

    for filename in ASTLINGEN_UPSTREAM_FILENAMES:
        destination = root_dir / filename
        if destination.exists() and not overwrite:
            continue
        _download_astlingen_asset(
            filename=filename,
            destination=destination,
            ref=ref,
            timeout_s=float(timeout_s),
        )

    _normalize_astlingen_input_paths(root_dir=root_dir)

    return AstlingenAssetBundle(
        root_dir=root_dir,
        input_file=root_dir / "Astlingen_SWMM.inp",
        rain_files=tuple(root_dir / f"{index}Astlingen_Erft{index}.txt" for index in range(1, 5)),
        control_rules_file=root_dir / "EFD_Control.txt",
        readme_file=root_dir / "Readme.txt",
        backdrop_image=root_dir / "astingen.jpg",
    )


def _download_astlingen_asset(
    *,
    filename: str,
    destination: Path,
    ref: str,
    timeout_s: float,
) -> None:
    """Download one upstream Astlingen asset into the requested destination."""

    request = Request(
        f"{_ASTLINGEN_UPSTREAM_RAW_REPO_URL}/{ref}/{filename}",
        headers={"User-Agent": "swmm_pilot/0.1.0"},
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            data = response.read()
    except URLError as exc:
        raise RuntimeError(
            "Failed to download Astlingen benchmark assets from "
            f"{ASTLINGEN_UPSTREAM_REPO_URL}. "
            f"Could not fetch {filename!r} into {destination}."
        ) from exc
    destination.write_bytes(data)


def _normalize_astlingen_input_paths(*, root_dir: Path) -> None:
    """Rewrite upstream absolute asset paths in the Astlingen INP to local file names."""

    input_file = root_dir / "Astlingen_SWMM.inp"
    if not input_file.exists():
        return

    lines = input_file.read_text(encoding="utf-8", errors="ignore").splitlines()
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
        input_file.write_text("\n".join(normalized) + "\n", encoding="utf-8")


__all__ = [
    "ASTLINGEN_UPSTREAM_FILENAMES",
    "ASTLINGEN_UPSTREAM_RAW_BASE_URL",
    "ASTLINGEN_UPSTREAM_REF",
    "ASTLINGEN_UPSTREAM_REPO_URL",
    "AstlingenAssetBundle",
    "ensure_astlingen_assets",
]
