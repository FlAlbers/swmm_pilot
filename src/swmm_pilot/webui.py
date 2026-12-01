"""Run packaged SWMM Pilot web UI with integrated static frontend serving."""

from __future__ import annotations

import uvicorn


def main() -> None:
    """Run integrated web UI server."""
    uvicorn.run("swmm_pilot.webapi.app:build_packaged_app", factory=True, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
