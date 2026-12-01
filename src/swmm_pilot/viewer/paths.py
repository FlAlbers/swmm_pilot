"""Path resolution helpers for SWMM episode rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


def resolve_episode_paths(
    episode_dir: Optional[str] = None,
    inp: Optional[str] = None,
    out: Optional[str] = None,
) -> Tuple[Path, Path, Optional[Path]]:
    """Resolve INP/OUT paths from an episode directory or explicit paths."""
    if episode_dir:
        episode_path = Path(episode_dir)
        inp_path = episode_path / "model.inp"
        out_path = episode_path / "results.out"
        meta_path = episode_path / "episode_meta.json"
        if not inp_path.exists() or not out_path.exists():
            raise FileNotFoundError(
                "Episode directory must contain model.inp and results.out."
            )
        return inp_path, out_path, meta_path if meta_path.exists() else None

    if not inp or not out:
        raise ValueError("Provide either episode_dir or both inp and out paths.")

    inp_path = Path(inp)
    out_path = Path(out)
    if not inp_path.exists() or not out_path.exists():
        raise FileNotFoundError("INP or OUT path does not exist.")
    return inp_path, out_path, None
