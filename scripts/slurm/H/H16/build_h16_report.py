#!/usr/bin/env python3

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.build_eval_report import build_report
from scripts.slurm.H.H16.h16_protocol import (
    H16_AVG5_DATASETS,
    H16_DEFAULT_DATASETS,
    H16_REPORT_EXTRA_DATASETS,
    H16_REPORT_EXTRA_SOURCE_ROOTS,
    H16_REPORT_METHODS,
)

OUT_HTML = Path("/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/reports/H16.html")
FULLRES_ROMAV2_OUT_HTML = Path("/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/reports/H16_FullResROMAv2.html")
TABLE_METHOD_PAIRS_CSV = REPO_ROOT / "paper/GGPT2_NIPS2026/results/table_method_pairs.csv"
H16_DATASETS = list(H16_DEFAULT_DATASETS) + list(H16_REPORT_EXTRA_DATASETS)


def _fullres_romav2_row_name(row: str) -> str:
    name = str(row)
    if "__SC_SP" in name:
        return name.replace("__SC_SP", "__FullResROMAv2")
    if name == "ggpt_post":
        return "ggpt_post__FullResROMAv2"
    return name


def _rows_for_protocol_variant(protocol_variant: str) -> list[str]:
    if str(protocol_variant) == "sc_sp":
        return list(H16_REPORT_METHODS)
    if str(protocol_variant) == "fullres_romav2":
        return [row for row, _section, _label in _fullres_romav2_main_table_entries()]
    raise ValueError(f"Unsupported protocol_variant={protocol_variant!r}")


def _fullres_romav2_main_table_entries() -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    with TABLE_METHOD_PAIRS_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for item in reader:
            if item.get("table") != "main":
                continue
            model_id = str(item.get("model_id", "")).strip()
            if not model_id:
                continue
            row = _fullres_romav2_row_name(model_id)
            section = str(item.get("section", "")).strip()
            row_label = str(item.get("row_label", "")).strip()
            key = (row, section, row_label)
            if key in seen:
                continue
            entries.append(key)
            seen.add(key)
    if not entries:
        raise ValueError(f"No main-table rows found in {TABLE_METHOD_PAIRS_CSV}")
    return entries


def _clean_table_row_label(row_label: str) -> str:
    label = str(row_label)
    label = re.sub(r"\\rowcolor\{[^}]+\}\s*", "", label)
    label = re.sub(r"~?\\cite\{[^}]+\}", "", label)
    label = re.sub(r"\\textsuperscript\{[^}]+\}", "", label)
    label = label.replace("~", " ")
    label = label.replace("$^\\dagger$", "^dagger")
    label = label.replace("\\&", "&")
    return re.sub(r"\s+", " ", label).strip()


def _fullres_romav2_main_table_display_config() -> tuple[list[str], dict[str, str]]:
    entries = _fullres_romav2_main_table_entries()
    sections_by_clean_label: dict[str, set[str]] = collections.defaultdict(set)
    for _row, section, row_label in entries:
        sections_by_clean_label[_clean_table_row_label(row_label)].add(section)
    rename_map: dict[str, str] = {}
    row_order: list[str] = []
    seen_order: set[str] = set()
    for row, section, row_label in entries:
        clean_label = _clean_table_row_label(row_label)
        display_label = clean_label
        if len(sections_by_clean_label[clean_label]) > 1 and section:
            display_label = f"{section}: {clean_label}"
        old = rename_map.get(row)
        if old is not None and old != display_label:
            raise ValueError(
                f"FullResROMAv2 report row {row!r} maps to both {old!r} and {display_label!r}; "
                f"disambiguate {TABLE_METHOD_PAIRS_CSV}"
            )
        rename_map[row] = display_label
        if display_label not in seen_order:
            row_order.append(display_label)
            seen_order.add(display_label)
    return row_order, rename_map


def _row_order_for_protocol_variant(protocol_variant: str, rows: list[str]) -> list[str]:
    if str(protocol_variant) == "fullres_romav2":
        row_order, _rename_map = _fullres_romav2_main_table_display_config()
        return row_order
    return rows


def _row_rename_map_for_protocol_variant(protocol_variant: str) -> dict[str, str] | None:
    if str(protocol_variant) == "fullres_romav2":
        _row_order, rename_map = _fullres_romav2_main_table_display_config()
        return rename_map
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the isolated H16 H10v4_11 reproduction report.")
    parser.add_argument(
        "--source_root",
        action="append",
        required=True,
        help="Eval output root(s) to include. Pass once per root.",
    )
    parser.add_argument("--protocol_variant", choices=["sc_sp", "fullres_romav2"], default="sc_sp")
    parser.add_argument("--html", type=Path, default=None)
    args = parser.parse_args()

    requested_source_roots = [Path(x).resolve() for x in args.source_root if str(x).strip()]
    source_roots: list[Path] = []
    seen: set[Path] = set()
    extra_source_roots = [] if str(args.protocol_variant) == "fullres_romav2" else [
        Path(x).resolve() for x in H16_REPORT_EXTRA_SOURCE_ROOTS
    ]
    for raw_path in requested_source_roots + extra_source_roots:
        if raw_path in seen:
            continue
        if not raw_path.exists():
            continue
        source_roots.append(raw_path)
        seen.add(raw_path)
    if len(source_roots) == 0:
        raise ValueError("At least one --source_root is required.")

    rows = _rows_for_protocol_variant(str(args.protocol_variant))
    row_order = _row_order_for_protocol_variant(str(args.protocol_variant), rows)
    row_rename_map = _row_rename_map_for_protocol_variant(str(args.protocol_variant))
    row_include_patterns = [rf"^{re.escape(row)}$" for row in rows]
    out_html = args.html
    if out_html is None:
        out_html = FULLRES_ROMAV2_OUT_HTML if str(args.protocol_variant) == "fullres_romav2" else OUT_HTML

    out_html.parent.mkdir(parents=True, exist_ok=True)
    build_report(
        out_path=out_html,
        title="GGPT Evaluation Report (H16 FullResROMAv2)" if str(args.protocol_variant) == "fullres_romav2" else "GGPT Evaluation Report (H16)",
        protocol="H16 H10v4_11 __FullResROMAv2 reruns" if str(args.protocol_variant) == "fullres_romav2" else "H16 H10v4_11 __SC_SP reruns",
        source_roots=source_roots,
        pairwise_eval_source_roots=source_roots,
        datasets=list(H16_DATASETS),
        pairwise_logs={},
        collapse_iter=True,
        ggpt_ndigits=1,
        pair_ndigits=2,
        eth3d_subset_labels_json=None,
        eth3d_subset_dataset="eth3d_4",
        eth3d_subset_methods_extra=[],
        tandt_subset_labels_json=None,
        tandt_subset_dataset="tandt_4",
        tandt_subset_methods_extra=[],
        ckpt_curve_methods=[],
        ckpt_curve_datasets=[],
        ckpt_curve_metric="auc10",
        row_include_patterns=row_include_patterns,
        row_exclude_patterns=None,
        row_rename_map=row_rename_map,
        row_order=row_order,
        include_source_notes=False,
        sortable_metric_tables=True,
        metric_summary_datasets=H16_AVG5_DATASETS,
        metric_summary_label="avg5",
        per_sequence_datasets=H16_AVG5_DATASETS,
    )
    print(f"Wrote {out_html}")


if __name__ == "__main__":
    main()
