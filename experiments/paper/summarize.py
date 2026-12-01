"""Rebuild paper metrics from completed simulation logs without running SWMM."""

import argparse
import json
from pathlib import Path

from .execution import summarize_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="Standalone policy test or baseline run directory.")
    root = parser.parse_args().run_directory.resolve()
    try:
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
        metadata = manifest["metadata"]
        name = metadata["paper_preset"]
        provenance_path = root / "paper_provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}
        provenance.update(metadata, event_ids=manifest["selected_event_ids"], summary_source="saved_episode_logs")
        if metadata["control_mode"] == "checkpoint":
            provenance["checkpoint"] = manifest["backend_config"]["policy"]["checkpoint"]
            if metadata["split"] == "test" and not metadata["selected_on_validation"]:
                raise ValueError("The test run did not record a validation-selected checkpoint.")
        print(summarize_run(root, name, provenance))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not summarize {root}: {exc}\n")


if __name__ == "__main__":
    main()
