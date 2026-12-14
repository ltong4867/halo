"""Render held-out evaluation and calibration outputs into a static Hugging Face Space.

Run as ``python -m civic.publish.render_results``. Reads ``summary.csv``, ``compare.csv``,
``finalize_meta.json``, ``calibration.json``, and a markdown body template, then writes
``README.md`` and ``index.html`` into ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import math
import re
import string
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

ALL_CELL = "all"
DEFAULT_TITLE = "Civic Plain-Language Rewrite Results"
MINUS_SIGN = "\u2212"
EM_DASH = "\u2014"
_SAFE_YAML_PLAIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9 _./()-]*")
_YAML_KEYWORD_SCALARS: frozenset[str] = frozenset({"true", "false", "null", "yes", "no", "on", "off"})

SUMMARY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "judge_model",
    "target_lang",
    "jurisdiction",
    "n",
    "faithfulness_mean",
    "readability_mean",
    "policy_mean",
    "length_ratio_mean",
    "lang_share_mean",
    "policy_checked",
    "constraint_met_rate",
    "primary_metric",
    "invalid",
)
COMPARE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "candidate",
    "baseline",
    "target_lang",
    "jurisdiction",
    "policy_checked",
    "n_paired",
    "n_clusters",
    "baseline_primary",
    "candidate_primary",
    "difference",
    "ci_low",
    "ci_high",
)
FINALIZE_META_REQUIRED_KEYS: tuple[str, ...] = ("runs", "baseline", "common_prompts", "counts")
CALIBRATION_REQUIRED_KEYS: tuple[str, ...] = (
    "multipliers",
    "targets",
    "val_selection",
    "val_selection_base_mean",
    "candidates",
    "groups",
    "dropped",
)
BODY_PLACEHOLDERS: frozenset[str] = frozenset({"results_table", "lang_table", "calibration_table", "provenance"})

RESULTS_TABLE_HEADERS: tuple[str, ...] = (
    "model",
    "n",
    "faithfulness",
    "policy",
    "readability",
    "both constraints met",
    "primary metric",
    "Δ primary vs baseline [95% CI]",
    "pairs (docs)",
)

INLINE_CSS = """\
:root {
  color-scheme: light;
}
body {
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.55;
  color: #1f2328;
  background: #ffffff;
  margin: 0;
  padding: 2rem 1.25rem;
}
main {
  max-width: 64rem;
  margin: 0 auto;
}
h1, h2, h3 {
  line-height: 1.25;
  margin-top: 1.75rem;
}
table {
  border-collapse: collapse;
  width: 100%;
  margin: 1rem 0;
  font-size: 0.92rem;
  display: block;
  overflow-x: auto;
}
th, td {
  border: 1px solid #d0d7de;
  padding: 0.45rem 0.65rem;
  text-align: left;
  white-space: nowrap;
}
th {
  background: #f6f8fa;
  font-weight: 600;
}
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.9em;
}
"""


def _require_finite_float(value: object, source: str, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{source}: field {field!r} is not a finite number: {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{source}: field {field!r} is empty")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"{source}: field {field!r} is not a finite number: {value!r}") from exc
    else:
        raise ValueError(f"{source}: field {field!r} is not a finite number: {value!r}")
    if not math.isfinite(number):
        raise ValueError(f"{source}: field {field!r} is not finite: {value!r}")
    return number


def _require_int(value: object, source: str, field: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{source}: field {field!r} is not an integer: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{source}: field {field!r} is empty")
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"{source}: field {field!r} is not an integer: {value!r}") from exc
    raise ValueError(f"{source}: field {field!r} is not an integer: {value!r}")


def _format_float(value: float) -> str:
    rounded = round(value, 3)
    if rounded == 0.0:
        return "0.000"
    return f"{rounded:.3f}"


def _format_signed(value: float) -> str:
    rounded = round(value, 3)
    if rounded == 0.0:
        return "+0.000"
    sign = "+" if rounded > 0 else MINUS_SIGN
    return f"{sign}{abs(rounded):.3f}"


def _format_ci(difference: float, ci_low: float, ci_high: float) -> str:
    return f"{_format_signed(difference)} [{_format_signed(ci_low)}, {_format_signed(ci_high)}]"


def _escape_table_cell(text: str) -> str:
    return text.replace("|", r"\|")


def _build_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    header_line = "| " + " | ".join(_escape_table_cell(h) for h in headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(_escape_table_cell(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *body_lines])


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _format_yaml_scalar(text: str) -> str:
    if "\n" in text or "\r" in text:
        raise ValueError(f"title must be a single line, got {text!r}")
    if _SAFE_YAML_PLAIN_RE.fullmatch(text) and text == text.strip() and text.lower() not in _YAML_KEYWORD_SCALARS:
        return text
    return json.dumps(text, ensure_ascii=False)


def load_csv_table(path: Path, required_columns: Sequence[str]) -> list[dict[str, str]]:
    """Read a CSV file and require all ``required_columns`` and at least one data row."""
    if not path.is_file():
        raise FileNotFoundError(f"missing input file: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name}: table is empty (missing header)")
        missing = [col for col in required_columns if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path.name}: missing required columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path.name}: table has no rows")
    for idx, row in enumerate(rows, start=2):
        if None in row or any(val is None for val in row.values()):
            raise ValueError(f"{path.name}: malformed row at line {idx}")
    return rows


def load_json_object(path: Path, required_keys: Sequence[str]) -> dict[str, Any]:
    """Read a JSON object file and require all ``required_keys``."""
    if not path.is_file():
        raise FileNotFoundError(f"missing input file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: invalid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"{path.name}: missing required fields: {', '.join(missing)}")
    return data


def _require_runs_and_baseline(meta: Mapping[str, Any], source: str) -> tuple[list[str], str]:
    runs = meta["runs"]
    if not isinstance(runs, list) or not runs or not all(isinstance(r, str) and r for r in runs):
        raise ValueError(f"{source}: field 'runs' must be a non-empty list of model names")
    if len(set(runs)) != len(runs):
        raise ValueError(f"{source}: field 'runs' contains duplicate model names")
    baseline = meta["baseline"]
    if not isinstance(baseline, str) or baseline not in runs:
        raise ValueError(f"{source}: field 'baseline' ({baseline!r}) must be one of {runs}")
    return runs, baseline


def build_results_table(
    summary_rows: Sequence[Mapping[str, str]],
    compare_rows: Sequence[Mapping[str, str]],
    runs: Sequence[str],
    baseline: str,
    summary_name: str = "summary.csv",
    compare_name: str = "compare.csv",
) -> str:
    """Build the overall ``all/all`` markdown table ordered by ``runs``."""
    summary_all: dict[str, Mapping[str, str]] = {}
    for row in summary_rows:
        if row["target_lang"] == ALL_CELL and row["jurisdiction"] == ALL_CELL:
            model = row["model"]
            if model in summary_all:
                raise ValueError(f"{summary_name}: duplicate {ALL_CELL}/{ALL_CELL} row for model {model!r}")
            summary_all[model] = row

    compare_all: dict[str, Mapping[str, str]] = {}
    for row in compare_rows:
        if row["baseline"] == baseline and row["target_lang"] == ALL_CELL and row["jurisdiction"] == ALL_CELL:
            candidate = row["candidate"]
            if candidate in compare_all:
                raise ValueError(
                    f"{compare_name}: duplicate {ALL_CELL}/{ALL_CELL} row for candidate {candidate!r} vs {baseline!r}"
                )
            compare_all[candidate] = row

    rendered_rows: list[list[str]] = []
    for model in runs:
        if model not in summary_all:
            raise ValueError(f"{summary_name}: model {model!r} is missing an {ALL_CELL}/{ALL_CELL} row")
        srow = summary_all[model]
        n = _require_int(srow["n"], summary_name, "n")
        faithfulness = _require_finite_float(srow["faithfulness_mean"], summary_name, "faithfulness_mean")
        policy = _require_finite_float(srow["policy_mean"], summary_name, "policy_mean")
        readability = _require_finite_float(srow["readability_mean"], summary_name, "readability_mean")
        met_rate = _require_finite_float(srow["constraint_met_rate"], summary_name, "constraint_met_rate")
        primary = _require_finite_float(srow["primary_metric"], summary_name, "primary_metric")

        if model == baseline:
            delta_ci = EM_DASH
            pairs_docs = EM_DASH
        else:
            if model not in compare_all:
                raise ValueError(
                    f"{compare_name}: candidate {model!r} is missing an {ALL_CELL}/{ALL_CELL} row vs {baseline!r}"
                )
            crow = compare_all[model]
            diff = _require_finite_float(crow["difference"], compare_name, "difference")
            ci_low = _require_finite_float(crow["ci_low"], compare_name, "ci_low")
            ci_high = _require_finite_float(crow["ci_high"], compare_name, "ci_high")
            n_paired = _require_int(crow["n_paired"], compare_name, "n_paired")
            n_clusters = _require_int(crow["n_clusters"], compare_name, "n_clusters")
            delta_ci = _format_ci(diff, ci_low, ci_high)
            pairs_docs = f"{n_paired} ({n_clusters})"

        rendered_rows.append(
            [
                model,
                str(n),
                _format_float(faithfulness),
                _format_float(policy),
                _format_float(readability),
                _format_float(met_rate),
                _format_float(primary),
                delta_ci,
                pairs_docs,
            ]
        )
    return _build_markdown_table(RESULTS_TABLE_HEADERS, rendered_rows)


def build_lang_table(
    summary_rows: Sequence[Mapping[str, str]],
    runs: Sequence[str],
    summary_name: str = "summary.csv",
) -> str:
    """Build the per-``(target_lang, jurisdiction)`` primary metric table excluding ``all/all``."""
    run_set = set(runs)
    cells_by_key: dict[tuple[str, str, str], Mapping[str, str]] = {}
    cell_coords: set[tuple[str, str]] = set()
    for row in summary_rows:
        lang, jurisdiction = row["target_lang"], row["jurisdiction"]
        if lang == ALL_CELL and jurisdiction == ALL_CELL:
            continue
        model = row["model"]
        if model not in run_set:
            continue
        key = (model, lang, jurisdiction)
        if key in cells_by_key:
            raise ValueError(f"{summary_name}: duplicate cell ({lang!r}, {jurisdiction!r}) for model {model!r}")
        cells_by_key[key] = row
        cell_coords.add((lang, jurisdiction))

    if not cell_coords:
        raise ValueError(f"{summary_name}: no non-{ALL_CELL}/{ALL_CELL} rows found")

    headers = ["target_lang", "jurisdiction", "n", *runs]
    rendered_rows: list[list[str]] = []
    for lang, jurisdiction in sorted(cell_coords):
        primaries: list[str] = []
        cell_ns: list[int] = []
        for model in runs:
            row = cells_by_key.get((model, lang, jurisdiction))
            if row is None:
                raise ValueError(f"{summary_name}: model {model!r} is missing cell ({lang!r}, {jurisdiction!r})")
            cell_ns.append(_require_int(row["n"], summary_name, "n"))
            primary = _require_finite_float(row["primary_metric"], summary_name, "primary_metric")
            primaries.append(_format_float(primary))
        lo, hi = min(cell_ns), max(cell_ns)
        n_display = str(lo) if lo == hi else f"{lo}\u2013{hi}"
        rendered_rows.append([lang, jurisdiction, n_display, *primaries])
    return _build_markdown_table(headers, rendered_rows)


def _format_calibration_row(label: str, entry: object, terms: Sequence[str], source: str) -> list[str]:
    if not isinstance(entry, Mapping):
        raise ValueError(f"{source}: field {label!r} must be a JSON object")
    for field in ("gated_objective", "constraints_met_share", "means"):
        if field not in entry:
            raise ValueError(f"{source}: field '{label}.{field}' is missing")
    gated = _require_finite_float(entry["gated_objective"], source, f"{label}.gated_objective")
    met = _require_finite_float(entry["constraints_met_share"], source, f"{label}.constraints_met_share")
    means = entry["means"]
    if not isinstance(means, Mapping):
        raise ValueError(f"{source}: field '{label}.means' must be a JSON object")
    term_values: list[str] = []
    for term in terms:
        if term not in means:
            raise ValueError(f"{source}: field '{label}.means.{term}' is missing")
        term_values.append(_format_float(_require_finite_float(means[term], source, f"{label}.means.{term}")))
    return [label, _format_float(gated), _format_float(met), *term_values]


def build_calibration_table(calibration: Mapping[str, Any], source_name: str = "calibration.json") -> str:
    """Build the validation-selection markdown table plus the multipliers and targets summary line."""
    val_selection = calibration["val_selection"]
    if not isinstance(val_selection, Mapping) or not val_selection:
        raise ValueError(f"{source_name}: field 'val_selection' must be a non-empty JSON object")
    base_mean = calibration["val_selection_base_mean"]
    if not isinstance(base_mean, Mapping) or "means" not in base_mean or not isinstance(base_mean["means"], Mapping):
        raise ValueError(f"{source_name}: field 'val_selection_base_mean.means' must be a JSON object")
    terms = list(base_mean["means"].keys())
    if not terms:
        raise ValueError(f"{source_name}: field 'val_selection_base_mean.means' is empty")

    multipliers = calibration["multipliers"]
    targets = calibration["targets"]
    if not isinstance(multipliers, Mapping) or not multipliers:
        raise ValueError(f"{source_name}: field 'multipliers' must be a non-empty JSON object")
    if not isinstance(targets, Mapping) or not targets:
        raise ValueError(f"{source_name}: field 'targets' must be a non-empty JSON object")

    headers = ["arm", "gated objective", "both constraints met", *terms]
    rows = [_format_calibration_row(arm, entry, terms, source_name) for arm, entry in val_selection.items()]
    rows.append(_format_calibration_row("no selection", base_mean, terms, source_name))
    table = _build_markdown_table(headers, rows)

    mult_parts = [
        f"{term}={_format_float(_require_finite_float(val, source_name, f'multipliers.{term}'))}"
        for term, val in multipliers.items()
    ]
    target_parts = [
        f"{term}={_format_float(_require_finite_float(val, source_name, f'targets.{term}'))}"
        for term, val in targets.items()
    ]
    summary_line = f"Multipliers: {', '.join(mult_parts)}. Targets: {', '.join(target_parts)}."
    return f"{table}\n\n{summary_line}"


def build_provenance(entries: Sequence[tuple[Path, int | None]]) -> str:
    """Build a markdown bullet list with each input filename, 12-char sha256, and table row count."""
    lines: list[str] = []
    for path, row_count in entries:
        digest = _sha256_prefix(path)
        if row_count is not None:
            lines.append(f"- `{path.name}` (sha256: `{digest}`, {row_count} rows)")
        else:
            lines.append(f"- `{path.name}` (sha256: `{digest}`)")
    return "\n".join(lines)


def fill_body(template: str, fills: Mapping[str, str], source_name: str = "body") -> str:
    """Substitute the required placeholders into ``template``; raises ``ValueError`` on unknown or missing keys."""
    found = {field for _, field, _, _ in string.Formatter().parse(template) if field is not None}
    unknown = sorted(found - BODY_PLACEHOLDERS)
    if unknown:
        raise ValueError(f"{source_name}: unknown placeholders: {', '.join(unknown)}")
    missing = sorted(BODY_PLACEHOLDERS - found)
    if missing:
        raise ValueError(f"{source_name}: missing required placeholders: {', '.join(missing)}")
    return template.format_map(fills)


def build_space_readme(title: str, filled_body: str) -> str:
    """Prepend Hugging Face static Space YAML front matter to ``filled_body``."""
    yaml_title = _format_yaml_scalar(title)
    front_matter = f"---\ntitle: {yaml_title}\nsdk: static\npinned: false\ntags: [halo-competition]\n---\n\n"
    body = filled_body if filled_body.endswith("\n") else f"{filled_body}\n"
    return front_matter + body


def build_index_html(title: str, filled_body: str) -> str:
    """Render ``filled_body`` to a self-contained UTF-8 HTML page with inline styles and no scripts."""
    rendered = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image").render(filled_body)
    escaped_title = html.escape(title, quote=True)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escaped_title}</title>\n"
        "<style>\n"
        f"{INLINE_CSS}"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        f"{rendered}"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


def render_results(
    *,
    final_dir: Path,
    calibration_path: Path,
    body_path: Path,
    out_dir: Path,
    title: str = DEFAULT_TITLE,
) -> tuple[Path, Path]:
    """Validate all inputs, render ``README.md`` and ``index.html``, and write them to ``out_dir``."""
    summary_path = final_dir / "summary.csv"
    compare_path = final_dir / "compare.csv"
    meta_path = final_dir / "finalize_meta.json"

    summary_rows = load_csv_table(summary_path, SUMMARY_REQUIRED_COLUMNS)
    compare_rows = load_csv_table(compare_path, COMPARE_REQUIRED_COLUMNS)
    meta = load_json_object(meta_path, FINALIZE_META_REQUIRED_KEYS)
    calibration = load_json_object(calibration_path, CALIBRATION_REQUIRED_KEYS)
    if not body_path.is_file():
        raise FileNotFoundError(f"missing input file: {body_path}")
    body_template = body_path.read_text(encoding="utf-8")

    runs, baseline = _require_runs_and_baseline(meta, meta_path.name)
    fills = {
        "results_table": build_results_table(
            summary_rows,
            compare_rows,
            runs,
            baseline,
            summary_name=summary_path.name,
            compare_name=compare_path.name,
        ),
        "lang_table": build_lang_table(summary_rows, runs, summary_name=summary_path.name),
        "calibration_table": build_calibration_table(calibration, source_name=calibration_path.name),
        "provenance": build_provenance(
            [
                (summary_path, len(summary_rows)),
                (compare_path, len(compare_rows)),
                (meta_path, None),
                (calibration_path, None),
                (body_path, None),
            ]
        ),
    }

    filled_body = fill_body(body_template, fills, source_name=body_path.name)
    readme_text = build_space_readme(title, filled_body)
    html_text = build_index_html(title, filled_body)

    out_dir.mkdir(parents=True, exist_ok=True)
    readme_path = out_dir / "README.md"
    html_path = out_dir / "index.html"
    readme_path.write_text(readme_text, encoding="utf-8")
    html_path.write_text(html_text, encoding="utf-8")
    logger.info("wrote %s and %s", readme_path, html_path)
    return readme_path, html_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for rendering evaluation outputs into a static Space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final", required=True, type=Path, help="Directory holding summary.csv, compare.csv, finalize_meta.json"
    )
    parser.add_argument("--calibration", required=True, type=Path, help="Path to calibration.json")
    parser.add_argument("--body", required=True, type=Path, help="Markdown body template with placeholders")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for README.md and index.html")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="Space title for README front matter and HTML <title>")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    render_results(
        final_dir=args.final,
        calibration_path=args.calibration,
        body_path=args.body,
        out_dir=args.out,
        title=args.title,
    )


if __name__ == "__main__":
    main()
