"""Download and verify study inputs without redistributing external data."""

import argparse
from collections.abc import Collection
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from .configuration import PAPER_ROOT, load_preset


_FILE_REFERENCE = re.compile(r'(\bFILE\s+)("[^"\r\n]*"|\S+)', re.IGNORECASE)


def sha256(path: Path) -> str:
    """Hash input files in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _local_file_references(text: str, *, names: Collection[str] | None = None) -> str:
    def normalize_file(match):
        filename = PureWindowsPath(match.group(2).strip('"')).name
        if names is not None and filename not in names:
            return match.group(0)
        return match.group(1) + '"' + filename + '"'

    return _FILE_REFERENCE.sub(normalize_file, text)


def canonical_input_hash(path: Path) -> str:
    """Ignore line endings, trailing whitespace, and locations of FILE references."""
    text = _local_file_references(path.read_text(encoding="utf-8-sig"))
    canonical = "\n".join(line.rstrip() for line in text.splitlines()) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _asset_reference(scenario: str) -> dict:
    return json.loads((PAPER_ROOT / "reference/assets.json").read_text(encoding="utf-8"))[scenario]


def verify_assets(preset: str, input_path: Path) -> None:
    """Fail before running a simulation if the audited inputs do not match."""
    scenario = load_preset(preset)["scenario"]
    reference = _asset_reference(scenario)
    if canonical_input_hash(input_path) != reference["canonical_input_sha256"]:
        raise ValueError(f"SWMM model differs from the audited paper input: {input_path}")
    for filename, expected in reference["files_sha256"].items():
        path = input_path.parent / filename
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or changed paper input file: {path}")


def prepare_bellinge_assets(target_dir: Path, *, archive: Path | None = None) -> Path:
    """Verify the required files from the versioned DTU archive before installing them."""
    reference = _asset_reference("bellinge")
    model = reference["input_filename"]
    names = (model, *reference["files_sha256"])
    target_dir = target_dir.resolve()
    input_path = target_dir / model
    if all((target_dir / name).is_file() for name in names):
        verify_assets("bellinge_ppo", input_path)
        return input_path
    if any((target_dir / name).exists() for name in names):
        raise ValueError(f"Incomplete Bellinge inputs in {target_dir}; use an empty directory.")

    target_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target_dir) as temporary:
        staging = Path(temporary)
        if archive is None:
            archive = staging / reference["source_archive"]
            try:
                with urlopen(reference["archive_url"], timeout=60) as response, archive.open("wb") as output:
                    copyfileobj(response, output)
            except OSError as exc:
                raise OSError(
                    f"Could not download {reference['source_archive']} from DTU. "
                    f"Download it from https://doi.org/{reference['source_doi']} and rerun with --archive."
                ) from exc
        with ZipFile(archive) as bundle:
            for name in names:
                entries = [item for item in bundle.infolist() if not item.is_dir() and PureWindowsPath(item.filename).name == name]
                if len(entries) != 1:
                    raise ValueError(f"Expected exactly one {name} in {archive.name}, found {len(entries)}.")
                with bundle.open(entries[0]) as source, (staging / name).open("wb") as output:
                    copyfileobj(source, output)
        staged_model = staging / model
        text = staged_model.read_text(encoding="utf-8-sig")
        localized = _local_file_references(text, names=reference["files_sha256"])
        if localized != text:
            staged_model.write_text(localized, encoding="utf-8")
        verify_assets("bellinge_ppo", staged_model)
        for name in names:
            (staging / name).replace(target_dir / name)
    return input_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("astlingen", "bellinge"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--download-astlingen", type=Path, metavar="DIRECTORY")
    source.add_argument("--download-bellinge", type=Path, metavar="DIRECTORY")
    parser.add_argument("--archive", type=Path, help="Extract a local 7_SWMM.zip instead of downloading it.")
    args = parser.parse_args()
    if args.archive is not None and args.download_bellinge is None:
        parser.error("--archive requires --download-bellinge.")
    if args.download_astlingen is not None and args.scenario != "astlingen":
        parser.error("--download-astlingen is only for Astlingen.")
    if args.download_bellinge is not None and args.scenario != "bellinge":
        parser.error("--download-bellinge is only for Bellinge.")

    input_path = args.input
    try:
        if args.download_bellinge is not None:
            input_path = prepare_bellinge_assets(args.download_bellinge, archive=args.archive)
        else:
            if args.download_astlingen is not None:
                from swmm_pilot.scenarios.astlingen_assets import ensure_astlingen_assets

                input_path = ensure_astlingen_assets(
                    target_dir=args.download_astlingen,
                    ref=_asset_reference("astlingen")["upstream_commit"],
                ).input_file
            verify_assets(f"{args.scenario}_ppo", input_path.resolve())
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Verified model, controls, and rainfall inputs: {input_path.resolve()}")


if __name__ == "__main__":
    main()
