"""Unit tests for civic.publish.render_results (CPU, no network)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from civic.publish.render_results import (
    COMPARE_REQUIRED_COLUMNS,
    EM_DASH,
    MINUS_SIGN,
    RESULTS_TABLE_HEADERS,
    SUMMARY_REQUIRED_COLUMNS,
    main,
    render_results,
)

BODY_TEMPLATE = """\
# Civic Evaluation

## Overall Results

{results_table}

## By Language and Jurisdiction

{lang_table}

## Calibration

{calibration_table}

## Provenance

{provenance}
"""


def _write_csv(path: Path, columns: tuple[str, ...] | list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _make_fixtures(
    tmp_path: Path,
    *,
    runs: list[str] | None = None,
    baseline: str = "base",
    arm_a: str = "lagrangian",
    arm_b: str = "ptn",
    summary_overrides: dict[tuple[str, str, str], dict[str, object]] | None = None,
    compare_overrides: dict[tuple[str, str, str], dict[str, object]] | None = None,
    calibration_overrides: dict[str, object] | None = None,
    body_text: str = BODY_TEMPLATE,
) -> tuple[Path, Path, Path, Path]:
    final_dir = tmp_path / "final"
    final_dir.mkdir()
    out_dir = tmp_path / "space_out"
    run_order = runs if runs is not None else [arm_a, baseline, arm_b]

    summary_rows: list[dict[str, object]] = [
        {
            "model": baseline,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "es",
            "jurisdiction": "federal",
            "n": 20,
            "faithfulness_mean": 0.910,
            "readability_mean": 0.720,
            "policy_mean": 0.985,
            "length_ratio_mean": 0.950,
            "lang_share_mean": 0.990,
            "policy_checked": "True",
            "constraint_met_rate": 0.850,
            "primary_metric": 0.612,
            "invalid": 0,
        },
        {
            "model": baseline,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "zh",
            "jurisdiction": "maryland",
            "n": 20,
            "faithfulness_mean": 0.900,
            "readability_mean": 0.700,
            "policy_mean": 0.980,
            "length_ratio_mean": 0.940,
            "lang_share_mean": 0.988,
            "policy_checked": "True",
            "constraint_met_rate": 0.800,
            "primary_metric": 0.560,
            "invalid": 1,
        },
        {
            "model": baseline,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "all",
            "jurisdiction": "all",
            "n": 40,
            "faithfulness_mean": 0.905,
            "readability_mean": 0.710,
            "policy_mean": 0.9825,
            "length_ratio_mean": 0.945,
            "lang_share_mean": 0.989,
            "policy_checked": "True",
            "constraint_met_rate": 0.825,
            "primary_metric": 0.586,
            "invalid": 1,
        },
        {
            "model": arm_a,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "es",
            "jurisdiction": "federal",
            "n": 20,
            "faithfulness_mean": 0.930,
            "readability_mean": 0.760,
            "policy_mean": 0.990,
            "length_ratio_mean": 0.920,
            "lang_share_mean": 0.995,
            "policy_checked": "True",
            "constraint_met_rate": 0.900,
            "primary_metric": 0.684,
            "invalid": 0,
        },
        {
            "model": arm_a,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "zh",
            "jurisdiction": "maryland",
            "n": 20,
            "faithfulness_mean": 0.920,
            "readability_mean": 0.740,
            "policy_mean": 0.988,
            "length_ratio_mean": 0.930,
            "lang_share_mean": 0.992,
            "policy_checked": "True",
            "constraint_met_rate": 0.875,
            "primary_metric": 0.648,
            "invalid": 0,
        },
        {
            "model": arm_a,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "all",
            "jurisdiction": "all",
            "n": 40,
            "faithfulness_mean": 0.925,
            "readability_mean": 0.750,
            "policy_mean": 0.989,
            "length_ratio_mean": 0.925,
            "lang_share_mean": 0.9935,
            "policy_checked": "True",
            "constraint_met_rate": 0.888,
            "primary_metric": 0.598,
            "invalid": 0,
        },
        {
            "model": arm_b,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "es",
            "jurisdiction": "federal",
            "n": 20,
            "faithfulness_mean": 0.895,
            "readability_mean": 0.735,
            "policy_mean": 0.975,
            "length_ratio_mean": 0.960,
            "lang_share_mean": 0.991,
            "policy_checked": "True",
            "constraint_met_rate": 0.810,
            "primary_metric": 0.595,
            "invalid": 0,
        },
        {
            "model": arm_b,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "zh",
            "jurisdiction": "maryland",
            "n": 20,
            "faithfulness_mean": 0.885,
            "readability_mean": 0.715,
            "policy_mean": 0.970,
            "length_ratio_mean": 0.955,
            "lang_share_mean": 0.985,
            "policy_checked": "True",
            "constraint_met_rate": 0.790,
            "primary_metric": 0.561,
            "invalid": 0,
        },
        {
            "model": arm_b,
            "judge_model": "claude-sonnet-5.5",
            "target_lang": "all",
            "jurisdiction": "all",
            "n": 40,
            "faithfulness_mean": 0.890,
            "readability_mean": 0.725,
            "policy_mean": 0.972,
            "length_ratio_mean": 0.958,
            "lang_share_mean": 0.988,
            "policy_checked": "True",
            "constraint_met_rate": 0.800,
            "primary_metric": 0.578,
            "invalid": 0,
        },
    ]
    if summary_overrides:
        for row in summary_rows:
            key = (str(row["model"]), str(row["target_lang"]), str(row["jurisdiction"]))
            if key in summary_overrides:
                row.update(summary_overrides[key])

    compare_rows: list[dict[str, object]] = [
        {
            "candidate": arm_a,
            "baseline": baseline,
            "target_lang": "es",
            "jurisdiction": "federal",
            "policy_checked": "True",
            "n_paired": 20,
            "n_clusters": 6,
            "baseline_primary": 0.612,
            "candidate_primary": 0.684,
            "difference": 0.072,
            "ci_low": 0.015,
            "ci_high": 0.129,
        },
        {
            "candidate": arm_a,
            "baseline": baseline,
            "target_lang": "all",
            "jurisdiction": "all",
            "policy_checked": "True",
            "n_paired": 40,
            "n_clusters": 12,
            "baseline_primary": 0.586,
            "candidate_primary": 0.598,
            "difference": 0.012,
            "ci_low": -0.004,
            "ci_high": 0.031,
        },
        {
            "candidate": arm_b,
            "baseline": baseline,
            "target_lang": "all",
            "jurisdiction": "all",
            "policy_checked": "True",
            "n_paired": 40,
            "n_clusters": 12,
            "baseline_primary": 0.586,
            "candidate_primary": 0.578,
            "difference": -0.008,
            "ci_low": -0.025,
            "ci_high": 0.009,
        },
    ]
    if compare_overrides:
        for row in compare_rows:
            key = (str(row["candidate"]), str(row["target_lang"]), str(row["jurisdiction"]))
            if key in compare_overrides:
                row.update(compare_overrides[key])

    _write_csv(final_dir / "summary.csv", SUMMARY_REQUIRED_COLUMNS, summary_rows)
    _write_csv(final_dir / "compare.csv", COMPARE_REQUIRED_COLUMNS, compare_rows)

    meta = {
        "runs": run_order,
        "baseline": baseline,
        "common_prompts": 40,
        "counts": {name: {"items": 40, "valid": 40} for name in run_order},
    }
    (final_dir / "finalize_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    calibration: dict[str, object] = {
        "multipliers": {"faithfulness": 1.5, "policy": 2.25},
        "targets": {"faithfulness": 0.90, "policy": 0.98},
        "val_selection": {
            arm_b: {
                "gated_objective": 0.640,
                "constraints_met_share": 0.810,
                "means": {"readability": 0.740, "faithfulness": 0.910, "policy": 0.975},
            },
            arm_a: {
                "gated_objective": 0.695,
                "constraints_met_share": 0.900,
                "means": {"readability": 0.770, "faithfulness": 0.935, "policy": 0.990},
            },
        },
        "val_selection_base_mean": {
            "gated_objective": 0.590,
            "constraints_met_share": 0.780,
            "means": {"readability": 0.710, "faithfulness": 0.900, "policy": 0.980},
        },
        "candidates": {"train": 160, "val": 40},
        "groups": {"train": 40, "val": 10},
        "dropped": {"train": 2, "val": 0},
    }
    if calibration_overrides:
        calibration.update(calibration_overrides)

    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    body_path = tmp_path / "body.md"
    body_path.write_text(body_text, encoding="utf-8")
    return final_dir, calibration_path, body_path, out_dir


def _extract_section_table(markdown: str, heading: str) -> list[str]:
    lines = markdown.splitlines()
    start = lines.index(heading) + 1
    table_lines: list[str] = []
    for line in lines[start:]:
        if line.startswith("|"):
            table_lines.append(line)
        elif table_lines:
            break
    return table_lines


def test_render_results_exact_tables_order_front_matter_and_html(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path)

    main(
        [
            "--final",
            str(final_dir),
            "--calibration",
            str(calibration_path),
            "--body",
            str(body_path),
            "--out",
            str(out_dir),
            "--title",
            "Halo Civic Results",
        ]
    )

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")

    # Front matter checks.
    assert readme.startswith(
        "---\ntitle: Halo Civic Results\nsdk: static\npinned: false\ntags: [halo-competition]\n---\n\n"
    )

    # Results table: exact headers, runs order (lagrangian, base, ptn), exact cells & signs.
    results_lines = _extract_section_table(readme, "## Overall Results")
    assert results_lines[0] == "| " + " | ".join(RESULTS_TABLE_HEADERS) + " |"
    assert results_lines[2:] == [
        f"| lagrangian | 40 | 0.925 | 0.989 | 0.750 | 0.888 | 0.598 | +0.012 [{MINUS_SIGN}0.004, +0.031] | 40 (12) |",
        f"| base | 40 | 0.905 | 0.983 | 0.710 | 0.825 | 0.586 | {EM_DASH} | {EM_DASH} |",
        f"| ptn | 40 | 0.890 | 0.972 | 0.725 | 0.800 | 0.578 | {MINUS_SIGN}0.008 [{MINUS_SIGN}0.025, +0.009] | 40 (12) |",
    ]

    # Lang table: excludes all/all, preserves runs column order, shows cell n and primary metrics.
    lang_lines = _extract_section_table(readme, "## By Language and Jurisdiction")
    assert lang_lines[0] == "| target_lang | jurisdiction | n | lagrangian | base | ptn |"
    assert lang_lines[2:] == [
        "| es | federal | 20 | 0.684 | 0.612 | 0.595 |",
        "| zh | maryland | 20 | 0.648 | 0.560 | 0.561 |",
    ]
    assert "| all |" not in "\n".join(lang_lines)

    # Calibration table: arms + "no selection" row + multipliers/targets line.
    cal_lines = _extract_section_table(readme, "## Calibration")
    assert cal_lines[0] == "| arm | gated objective | both constraints met | readability | faithfulness | policy |"
    assert cal_lines[2:] == [
        "| ptn | 0.640 | 0.810 | 0.740 | 0.910 | 0.975 |",
        "| lagrangian | 0.695 | 0.900 | 0.770 | 0.935 | 0.990 |",
        "| no selection | 0.590 | 0.780 | 0.710 | 0.900 | 0.980 |",
    ]
    assert "Multipliers: faithfulness=1.500, policy=2.250. Targets: faithfulness=0.900, policy=0.980." in readme

    # Provenance: sha256 prefixes and table row counts.
    summary_sha = hashlib.sha256((final_dir / "summary.csv").read_bytes()).hexdigest()[:12]
    compare_sha = hashlib.sha256((final_dir / "compare.csv").read_bytes()).hexdigest()[:12]
    cal_sha = hashlib.sha256(calibration_path.read_bytes()).hexdigest()[:12]
    assert f"- `summary.csv` (sha256: `{summary_sha}`, 9 rows)" in readme
    assert f"- `compare.csv` (sha256: `{compare_sha}`, 3 rows)" in readme
    assert f"- `calibration.json` (sha256: `{cal_sha}`)" in readme

    # HTML checks: UTF-8, inline style, rendered <table>, no <script>, no external resources.
    assert '<meta charset="utf-8">' in html_text
    assert "<title>Halo Civic Results</title>" in html_text
    assert "<style>" in html_text
    assert "<table>" in html_text
    assert "<script" not in html_text.lower()
    assert "http://" not in html_text
    assert "https://" not in html_text


def test_missing_csv_column_raises_naming_file_and_column(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path)
    summary_path = final_dir / "summary.csv"
    with summary_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    reduced_cols = [c for c in SUMMARY_REQUIRED_COLUMNS if c != "primary_metric"]
    _write_csv(summary_path, reduced_cols, [{c: r[c] for c in reduced_cols} for r in rows])

    with pytest.raises(ValueError) as exc_info:
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    message = str(exc_info.value)
    assert "summary.csv" in message
    assert "primary_metric" in message
    assert not out_dir.exists()


def test_empty_table_raises_naming_file(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path)
    _write_csv(final_dir / "compare.csv", COMPARE_REQUIRED_COLUMNS, [])

    with pytest.raises(ValueError, match="compare.csv"):
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    assert not out_dir.exists()


def test_model_without_all_row_raises_naming_file_and_model(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path)
    summary_path = final_dir / "summary.csv"
    with summary_path.open(encoding="utf-8", newline="") as handle:
        rows = [
            r
            for r in csv.DictReader(handle)
            if not (r["model"] == "ptn" and r["target_lang"] == "all" and r["jurisdiction"] == "all")
        ]
    _write_csv(summary_path, SUMMARY_REQUIRED_COLUMNS, rows)

    with pytest.raises(ValueError) as exc_info:
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    message = str(exc_info.value)
    assert "summary.csv" in message
    assert "ptn" in message


def test_nan_in_summary_raises_naming_file_and_field(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(
        tmp_path,
        summary_overrides={("lagrangian", "all", "all"): {"faithfulness_mean": "nan"}},
    )
    with pytest.raises(ValueError) as exc_info:
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    message = str(exc_info.value)
    assert "summary.csv" in message
    assert "faithfulness_mean" in message


def test_nan_in_compare_raises_naming_file_and_field(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(
        tmp_path,
        compare_overrides={("ptn", "all", "all"): {"ci_high": "NaN"}},
    )
    with pytest.raises(ValueError) as exc_info:
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    message = str(exc_info.value)
    assert "compare.csv" in message
    assert "ci_high" in message


def test_nan_in_calibration_raises_naming_file_and_field(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path)
    cal = json.loads(calibration_path.read_text(encoding="utf-8"))
    cal["val_selection"]["ptn"]["gated_objective"] = float("nan")
    calibration_path.write_text(json.dumps(cal, allow_nan=True), encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    message = str(exc_info.value)
    assert "calibration.json" in message
    assert "gated_objective" in message


def test_unknown_body_placeholder_raises_before_writing(tmp_path: Path):
    bad_body = BODY_TEMPLATE + "\n{extra_placeholder}\n"
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path, body_text=bad_body)

    with pytest.raises(ValueError) as exc_info:
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    assert "extra_placeholder" in str(exc_info.value)
    assert not out_dir.exists()


def test_missing_body_placeholder_raises_before_writing(tmp_path: Path):
    incomplete_body = "{results_table}\n{lang_table}\n{calibration_table}\n"
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path, body_text=incomplete_body)

    with pytest.raises(ValueError) as exc_info:
        render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)
    assert "provenance" in str(exc_info.value)
    assert not out_dir.exists()


def test_braces_in_filled_values_survive_verbatim(tmp_path: Path):
    braced_arm = "arm_{x}}}"
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(
        tmp_path,
        runs=[braced_arm, "base", "ptn"],
        arm_a=braced_arm,
    )
    render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert f"| {braced_arm} |" in readme
    assert f"<td>{braced_arm}</td>" in html_text


@pytest.mark.parametrize("special_title", ["@civic Results", "2026", "true"])
def test_special_yaml_titles_are_quoted_in_front_matter(tmp_path: Path, special_title: str):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(tmp_path)
    render_results(
        final_dir=final_dir,
        calibration_path=calibration_path,
        body_path=body_path,
        out_dir=out_dir,
        title=special_title,
    )
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert readme.startswith(f'---\ntitle: "{special_title}"\nsdk: static\n')


def test_pipe_in_run_name_is_escaped_in_tables(tmp_path: Path):
    piped_arm = "arm|v2"
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(
        tmp_path,
        runs=[piped_arm, "base", "ptn"],
        arm_a=piped_arm,
    )
    render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert r"| arm\|v2 |" in readme
    assert f"<td>{piped_arm}</td>" in html_text
    assert f"<th>{piped_arm}</th>" in html_text


def test_lang_table_shows_n_range_when_runs_differ(tmp_path: Path):
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(
        tmp_path,
        summary_overrides={("ptn", "es", "federal"): {"n": 18}},
    )
    render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    lang_lines = _extract_section_table(readme, "## By Language and Jurisdiction")
    assert lang_lines[2] == "| es | federal | 18\u201320 | 0.684 | 0.612 | 0.595 |"
    assert lang_lines[3] == "| zh | maryland | 20 | 0.648 | 0.560 | 0.561 |"


def test_raw_html_and_external_images_are_escaped_in_index_html(tmp_path: Path):
    unsafe_arm = 'fixed-s42<script>alert(1)</script><img src="https://example.com/a.png">'
    unsafe_body = (
        BODY_TEMPLATE
        + '\n<script>alert("body")</script>\n<img src="https://example.com/x.png">\n![ext](https://example.com/y.png)\n'
    )
    final_dir, calibration_path, body_path, out_dir = _make_fixtures(
        tmp_path,
        runs=[unsafe_arm, "base", "ptn"],
        arm_a=unsafe_arm,
        body_text=unsafe_body,
    )
    render_results(final_dir=final_dir, calibration_path=calibration_path, body_path=body_path, out_dir=out_dir)

    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "<script" not in html_text.lower()
    assert 'src="http' not in html_text.lower()
    assert "&lt;script&gt;" in html_text
