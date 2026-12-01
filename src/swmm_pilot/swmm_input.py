"""Small helpers for supported SWMM input-file edits."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Mapping


_SUPPORTED_OVERRIDE_SECTIONS = {"options"}
_FILE_REFERENCE_PATTERN = re.compile(r'FILE\s+"([^"]+)"')
_RUNTIME_OUTPUT_SUFFIXES = {".out", ".rpt"}


def copy_input_bundle(source_input: Path, destination_dir: Path) -> Path:
    """Copy one SWMM input and sibling support files into a destination dir."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source_input.name
    if not destination.exists():
        shutil.copy2(source_input, destination)
    for sibling in source_input.parent.iterdir():
        if sibling.resolve() == source_input.resolve():
            continue
        if not sibling.is_file():
            continue
        if sibling.suffix.lower() in _RUNTIME_OUTPUT_SUFFIXES:
            continue
        sibling_destination = destination_dir / sibling.name
        if not sibling_destination.exists():
            shutil.copy2(sibling, sibling_destination)
    return destination


def render_supported_inp_overrides(source_text: str, overrides: Mapping[str, Any]) -> str:
    """Apply the narrow event override surface supported by swmm_pilot.

    Only simple SWMM ``[OPTIONS]`` entries are patched here. Broader INP edits
    should use a SWMM-aware parser before the input reaches the runtime.
    """
    validate_supported_inp_overrides(overrides)
    options = dict(overrides.get("options", {}))
    if not options:
        return source_text
    _synchronize_report_start_options(options)

    lines = source_text.splitlines()
    options_start = _find_section_start(lines, "[OPTIONS]")
    if options_start is None:
        lines.extend(["", "[OPTIONS]"])
        options_start = len(lines) - 1
    options_end = _find_section_end(lines, options_start)
    option_lines = lines[options_start + 1 : options_end]

    for option_name, option_value in options.items():
        prefix = f"{option_name}".ljust(20)
        replacement = f"{prefix}{option_value}"
        replaced = False
        for idx, line in enumerate(option_lines):
            if line.startswith(prefix):
                option_lines[idx] = replacement
                replaced = True
                break
        if not replaced:
            option_lines.append(replacement)

    rendered_lines = lines[: options_start + 1] + option_lines + lines[options_end:]
    return "\n".join(rendered_lines) + ("\n" if source_text.endswith("\n") else "")


def validate_supported_inp_overrides(overrides: Mapping[str, Any]) -> None:
    """Raise if an override mapping uses unsupported SWMM input sections."""
    unsupported_sections = sorted(set(overrides) - _SUPPORTED_OVERRIDE_SECTIONS)
    if unsupported_sections:
        raise ValueError(
            "Unsupported event override sections: "
            f"{unsupported_sections}. Only overrides['options'] is supported."
        )


def _synchronize_report_start_options(options: dict[str, Any]) -> None:
    """Keep report-start options aligned with event window options by default.

    SWMM inputs often carry fixed ``REPORT_START_DATE`` / ``REPORT_START_TIME`` values.
    When runtime event overrides move ``START_*``/``END_*`` to a narrower window, those
    stale report-start fields can become invalid and cause:

    ``ERROR 193: report start date comes after ending date.``

    Unless callers explicitly override the report-start fields themselves, align them to
    the overridden start window so runtime event windows stay internally consistent.
    """
    if "START_DATE" in options and "REPORT_START_DATE" not in options:
        options["REPORT_START_DATE"] = options["START_DATE"]
    if "START_TIME" in options and "REPORT_START_TIME" not in options:
        options["REPORT_START_TIME"] = options["START_TIME"]


def render_resolved_file_references(source_text: str, source_dir: Path) -> str:
    """Resolve relative SWMM ``FILE "..."`` references against the source input dir."""

    def _replace(match: re.Match[str]) -> str:
        referenced = Path(match.group(1))
        if referenced.is_absolute():
            return match.group(0)
        resolved = (source_dir / referenced).resolve()
        if not resolved.exists():
            return match.group(0)
        return f'FILE "{resolved.as_posix()}"'

    return _FILE_REFERENCE_PATTERN.sub(_replace, source_text)


def _find_section_start(lines: list[str], section_name: str) -> int | None:
    """Return the index of one SWMM section header."""
    target = section_name.upper()
    for index, line in enumerate(lines):
        if line.strip().upper() == target:
            return index
    return None


def _find_section_end(lines: list[str], section_start: int) -> int:
    """Return the first line index after one SWMM section."""
    for index in range(section_start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            return index
    return len(lines)
