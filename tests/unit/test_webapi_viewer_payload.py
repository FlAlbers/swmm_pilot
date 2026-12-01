from __future__ import annotations

from pathlib import Path

from swmm_pilot.webapi.services.viewer_payload import load_custom_viewer_web_payload_local


def test_load_custom_viewer_web_payload_local_degrades_invalid_out_artifact(
    astlingen_inp,
    tmp_path: Path,
) -> None:
    inp_path = Path(astlingen_inp).resolve()
    out_path = tmp_path / "invalid_episode.out"
    csv_path = tmp_path / "invalid_episode.csv"

    out_path.write_bytes(b"stub out")
    csv_path.write_text("swmm_time,total_flood_vol\n", encoding="utf-8")

    payload = load_custom_viewer_web_payload_local(
        inp_path=str(inp_path),
        out_path=str(out_path),
        csv_path=str(csv_path),
        mode="hydraulics",
    )

    assert payload.data_available is False
    assert payload.warning_message is not None
    assert "map-only fallback" in payload.warning_message
