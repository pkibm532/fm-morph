"""Plain-text report rendering.

Every artefact a command produces is written as plain text, so no report
introduces a Markdown file into the tree.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable, Mapping, Sequence

from fm_morph.utils.io import write_text_atomic

TITLE_RULE = "=" * 78


def _cell(value: object) -> str:
    if isinstance(value, float):
        if value != value:
            return "n/a"
        return f"{value:.4f}"
    return str(value)


def render_table(
    title: str, rows: Sequence[Mapping[str, object]], columns: list[str] | None = None
) -> str:
    """Render a list of records as an aligned plain-text table."""
    if not rows:
        return f"{title}\n{TITLE_RULE}\n(no rows)\n"
    names = columns if columns is not None else list(rows[0])
    widths = {
        name: max(len(name), *(len(_cell(row.get(name, ""))) for row in rows)) for name in names
    }
    lines = [title, TITLE_RULE, "  ".join(name.ljust(widths[name]) for name in names)]
    for row in rows:
        lines.append("  ".join(_cell(row.get(name, "")).ljust(widths[name]) for name in names))
    return "\n".join(lines) + "\n"


def render_mapping(title: str, mapping: Mapping[str, object]) -> str:
    """Render a flat mapping as key/value lines."""
    width = max((len(key) for key in mapping), default=1)
    lines = [title, TITLE_RULE]
    lines.extend(f"{key.ljust(width)} : {_cell(value)}" for key, value in mapping.items())
    return "\n".join(lines) + "\n"


def write_report(directory: pathlib.Path, name: str, sections: Iterable[str]) -> pathlib.Path:
    """Write a report into ``directory`` as plain text and return its path."""
    path = directory / name
    write_text_atomic(path, "\n".join(sections))
    return path


def provenance_block(
    experiment: str, seed: int, cohort: str, notes: Mapping[str, object] | None = None
) -> str:
    """A short provenance header that every report starts with."""
    lines = [
        f"experiment   : {experiment}",
        f"seed         : {seed}",
        f"cohort       : {cohort}",
    ]
    if notes:
        lines.extend(f"{key:<13}: {_cell(value)}" for key, value in notes.items())
    return "\n".join(lines)
