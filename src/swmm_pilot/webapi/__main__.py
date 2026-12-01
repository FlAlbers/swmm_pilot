"""Run the SWMM-Pilot web API with Uvicorn."""

from __future__ import annotations

import uvicorn


def main() -> None:
    """Run the development web server."""
    uvicorn.run("swmm_pilot.webapi.app:build_app", factory=True, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
