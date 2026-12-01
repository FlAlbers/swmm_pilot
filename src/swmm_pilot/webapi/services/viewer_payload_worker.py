"""Subprocess worker for building viewer payloads safely.

The SWMM OUT reader backend keeps process-global native state, which makes
sequential OUT loads in the same process unreliable. This worker is invoked
per request by the web API parent process.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from swmm_pilot.webapi.services.viewer_payload import (
    load_custom_viewer_web_payload_local,
    load_viewer_web_payload_local,
)


def main() -> int:
    request = json.load(sys.stdin)
    kind = str(request.get("kind") or "").strip()
    if kind == "run":
        payload = load_viewer_web_payload_local(
            Path(str(request["run_root"])),
            str(request["artifact_id"]),
            mode=str(request.get("mode") or "hydraulics"),
            pollutant=(str(request["pollutant"]) if request.get("pollutant") is not None else None),
            selected_node_ids=(
                [str(item) for item in request.get("selected_node_ids", [])]
                if request.get("selected_node_ids") is not None
                else None
            ),
            selected_link_ids=(
                [str(item) for item in request.get("selected_link_ids", [])]
                if request.get("selected_link_ids") is not None
                else None
            ),
        )
    elif kind == "custom":
        payload = load_custom_viewer_web_payload_local(
            inp_path=str(request["inp_path"]),
            out_path=str(request["out_path"]),
            csv_path=(str(request["csv_path"]) if request.get("csv_path") is not None else None),
            mode=str(request.get("mode") or "hydraulics"),
            pollutant=(str(request["pollutant"]) if request.get("pollutant") is not None else None),
            selected_node_ids=(
                [str(item) for item in request.get("selected_node_ids", [])]
                if request.get("selected_node_ids") is not None
                else None
            ),
            selected_link_ids=(
                [str(item) for item in request.get("selected_link_ids", [])]
                if request.get("selected_link_ids") is not None
                else None
            ),
        )
    else:
        raise ValueError(f"Unsupported viewer payload request kind: {kind!r}")
    sys.stdout.write(payload.model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
