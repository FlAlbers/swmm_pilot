"""Build frontend and copy compiled assets into packaged static directory."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_ROOT = REPO_ROOT / "frontend"
FRONTEND_DIST = FRONTEND_ROOT / "dist"
STATIC_ROOT = REPO_ROOT / "src" / "swmm_pilot" / "webui_static"
KEEP_FILENAMES = {"__init__.py", "README.md"}


def _npm_executable() -> str:
    env_override = os.environ.get("NPM_BIN")
    if env_override:
        return env_override
    python_dir = Path(sys.executable).resolve().parent
    candidates = [
        python_dir / ("npm.cmd" if os.name == "nt" else "npm"),
        python_dir / "Scripts" / ("npm.cmd" if os.name == "nt" else "npm"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "npm.cmd" if os.name == "nt" else "npm"


def _clean_static_root() -> None:
    for child in STATIC_ROOT.iterdir():
        if child.name in KEEP_FILENAMES:
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _copy_dist_tree() -> None:
    for child in FRONTEND_DIST.iterdir():
        target = STATIC_ROOT / child.name
        if child.is_dir():
            shutil.copytree(child, target, dirs_exist_ok=True)
        else:
            shutil.copy2(child, target)


def _build_env() -> dict[str, str]:
    env = dict(os.environ)
    python_dir = Path(sys.executable).resolve().parent
    path_parts = [str(python_dir)]
    scripts_dir = python_dir / "Scripts"
    if scripts_dir.exists():
        path_parts.append(str(scripts_dir))
    existing_path = env.get("PATH", "")
    if existing_path:
        path_parts.append(existing_path)
    env["PATH"] = os.pathsep.join(path_parts)
    return env


def main() -> None:
    """Build Vite frontend and stage compiled assets into Python package."""
    if not (FRONTEND_ROOT / "package.json").exists():
        raise FileNotFoundError(f"Missing frontend package.json under {FRONTEND_ROOT}")

    subprocess.run([_npm_executable(), "run", "build"], cwd=FRONTEND_ROOT, check=True, env=_build_env())

    if not FRONTEND_DIST.exists():
        raise FileNotFoundError(f"Frontend build output missing: {FRONTEND_DIST}")

    STATIC_ROOT.mkdir(parents=True, exist_ok=True)
    _clean_static_root()
    _copy_dist_tree()
    print(f"Built webui static assets into {STATIC_ROOT}")


if __name__ == "__main__":
    main()
