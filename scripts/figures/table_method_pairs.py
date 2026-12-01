#!/usr/bin/env python3
"""Write the dataset/method sources used by the paper tables.

The paper tables are generated from short table scripts with explicit row
configs. This audit file imports those configs directly, avoiding fragile parsing
of rendered LaTeX or human-readable audit logs.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import camera_table
import dataset_support_table
import fullres_romav2_table
import gt_scaffold_table
import main_table
import method_ablation_table
import pipeline_ablation_table
import pi3x_finetune_table
import point_budget_table
import pow3r_ablation_table
import supplemental_camera_table
import supplemental_table
import table_utils
import view_count_table


DEFAULT_LOCAL_SOURCE_ROOT = REPO_ROOT / "logs/jsons/h16_main_table_min"
DEFAULT_OUTPUT = REPO_ROOT / "paper/GGPT2_NIPS2026/results/table_method_pairs.csv"
REMOTE_EVAL_ROOT = Path("/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano")


def _source_roots() -> list[Path]:
    if DEFAULT_LOCAL_SOURCE_ROOT.exists():
        local_roots = [
            DEFAULT_LOCAL_SOURCE_ROOT / Path(p).as_posix().lstrip("/")
            for p in table_utils.SOURCE_ROOTS
        ]
        existing = [p for p in local_roots if p.exists()]
        if existing:
            return existing
    return [Path(p) for p in table_utils.SOURCE_ROOTS]


def _rel(path: Path | None) -> str:
    if path is None:
        return "MISSING"
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _label(label: str) -> str:
    return " ".join(label.split())


def _write_row(
    out: list[list[str]],
    *,
    table: str,
    section: str,
    dataset: str,
    row_label: str,
    model_id: str,
    json_path: Path | None,
) -> None:
    out.append([table, section, dataset, _label(row_label), model_id, _rel(json_path)])


def _emit_eval_record_table(
    out: list[list[str]],
    *,
    table: str,
    rows: list[table_utils.Row],
    datasets: list[str],
    records: dict[tuple[str, str], table_utils.EvalRecord],
) -> None:
    section = ""
    for row in rows:
        if row.section:
            section = _label(row.label)
            continue
        for dataset in datasets:
            method = table_utils.method_for(row, dataset)
            record = records.get((method or "", dataset))
            _write_row(
                out,
                table=table,
                section=section,
                dataset=dataset,
                row_label=row.label,
                model_id=method or "",
                json_path=None if record is None else record.json_path,
            )


def _emit_main_table(out: list[list[str]], source_roots: list[Path]) -> None:
    cells = main_table._load_cells(source_roots)
    section = ""
    for row in main_table.ROWS:
        if row.section:
            section = _label(row.label)
            continue
        for dataset in main_table.DATASETS:
            method = main_table._method_for(row, dataset)
            cell = cells.get((method or "", dataset))
            _write_row(
                out,
                table="main",
                section=section,
                dataset=dataset,
                row_label=row.label,
                model_id=method or "",
                json_path=None if cell is None else cell.json_path,
            )


def _emit_dataset_support_table(out: list[list[str]], source_roots: list[Path]) -> None:
    records = dataset_support_table._load_ratio_records(source_roots)
    for dataset in table_utils.SUPPORT_DATASETS:
        method = (
            table_utils.SUPPORT_RATIO_SOURCE_BY_DATASET.get(dataset)
            or table_utils.SUPPORT_SCAFFOLD_BY_DATASET.get(dataset)
            or ""
        )
        record = records.get((method, dataset))
        _write_row(
            out,
            table="dataset_support",
            section="Coverage",
            dataset=dataset,
            row_label="SfM-support ratio source",
            model_id=method,
            json_path=None if record is None else record.json_path,
        )


def _model_ablation_json_path(root: str, run_base: str, dataset: str) -> Path:
    run_dir = f"{run_base}__{dataset}"
    if root.startswith("selected_sources_"):
        filename = f"{run_base}_{dataset}.json"
    else:
        filename = f"iter_02_{dataset}.json"
    remote = REMOTE_EVAL_ROOT / root / run_dir / "ggpt" / filename
    local = DEFAULT_LOCAL_SOURCE_ROOT / remote.as_posix().lstrip("/")
    if local.exists():
        return local
    return remote


def _h16_style_json_path(root: str, method: str, dataset: str) -> Path:
    remote = REMOTE_EVAL_ROOT / root / f"ggpt_{dataset}" / f"{method}_{dataset}.json"
    local = DEFAULT_LOCAL_SOURCE_ROOT / remote.as_posix().lstrip("/")
    if local.exists():
        return local
    return remote


def _flat_json_path(root: str, method: str, dataset: str) -> Path:
    remote = REMOTE_EVAL_ROOT / root / f"{method}_{dataset}.json"
    local = DEFAULT_LOCAL_SOURCE_ROOT / remote.as_posix().lstrip("/")
    if local.exists():
        return local
    return remote


def _emit_model_development_ablation_table(out: list[list[str]]) -> None:
    for section, rows in method_ablation_table.SECTIONS:
        for row in rows:
            for _dataset_label, dataset in method_ablation_table.DATASETS:
                if "/" in row.source:
                    root, run_base = [part.strip() for part in row.source.split("/", 1)]
                    model_id = f"{root}/{run_base}"
                    json_path = _model_ablation_json_path(root, run_base, dataset)
                else:
                    model_id = row.source
                    json_path = None
                _write_row(
                    out,
                    table="model_development_ablation",
                    section=section,
                    dataset=dataset,
                    row_label=row.label,
                    model_id=model_id,
                    json_path=json_path,
                )


def _emit_fullres_romav2_table(out: list[list[str]]) -> None:
    section = ""
    for row in fullres_romav2_table.ROWS:
        if row.section:
            section = _label(row.label)
            continue
        for dataset in table_utils.DATASETS:
            method = fullres_romav2_table._method(row.fullres, dataset)
            path = fullres_romav2_table.FULLRES_ROOT / f"{method}_{dataset}.json"
            _write_row(
                out,
                table="fullres_romav2",
                section=section,
                dataset=dataset,
                row_label=row.label,
                model_id=method,
                json_path=path,
            )


def _emit_gt_scaffold_table(out: list[list[str]], source_roots: list[Path]) -> None:
    gt_root, tmpdir = gt_scaffold_table._gt_scaffold_root()
    try:
        methods = gt_scaffold_table._needed_methods()
        gt_records = table_utils.load_records([gt_root], table_utils.DATASETS, methods)
        baseline_records = table_utils.load_records(source_roots, table_utils.DATASETS, methods)

        section = ""
        for row in gt_scaffold_table.ROWS:
            if row.section:
                section = _label(row.label)
                continue
            for dataset in table_utils.DATASETS:
                gt_method = gt_scaffold_table._method(row.gt_scaffold, dataset)
                gt_record = gt_records.get((gt_method, dataset))
                _write_row(
                    out,
                    table="gt_scaffold",
                    section=section,
                    dataset=dataset,
                    row_label=f"{row.label} [GT scaffold]",
                    model_id=gt_method,
                    json_path=(
                        None
                        if gt_record is None
                        else gt_scaffold_table.GT_SCAFFOLD_ROOT / f"{gt_method}_{dataset}.json"
                    ),
                )

                baseline_method = gt_scaffold_table._method(row.baseline, dataset)
                baseline_record = baseline_records.get((baseline_method, dataset))
                _write_row(
                    out,
                    table="gt_scaffold",
                    section=section,
                    dataset=dataset,
                    row_label=f"{row.label} [estimated scaffold]",
                    model_id=baseline_method,
                    json_path=None if baseline_record is None else baseline_record.json_path,
                )
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()


def _emit_point_budget_table(out: list[list[str]]) -> None:
    try:
        root = point_budget_table._root()
    except FileNotFoundError:
        root = point_budget_table.POINT_BUDGET_ROOTS[0]

    for budget, budget_label in point_budget_table.BUDGETS:
        for dataset, _dataset_label in point_budget_table.DATASETS:
            method_prefix = point_budget_table.METHOD_PREFIX_BY_DATASET[dataset]
            method = f"{method_prefix}__{budget}_points"
            path = root / f"ggpt_{dataset}" / f"{method}_{dataset}.json"
            _write_row(
                out,
                table="point_budget",
                section="Subsampled SfM scaffold observations",
                dataset=dataset,
                row_label=budget_label,
                model_id=method,
                json_path=path if path.exists() else None,
            )

    for row_key, _row_label, audit_label in point_budget_table.EXTRA_ROWS:
        for dataset, _dataset_label in point_budget_table.DATASETS:
            method_prefix = point_budget_table.METHOD_PREFIX_BY_DATASET[dataset]
            method = f"{method_prefix}__{row_key}_points"
            path = root / f"ggpt_{dataset}" / f"{method}_{dataset}.json"
            _write_row(
                out,
                table="point_budget",
                section="BA tracks only, no DLT triangulation",
                dataset=dataset,
                row_label=audit_label,
                model_id=method,
                json_path=path if path.exists() else None,
            )


def _emit_pow3r_conditioning_table(out: list[list[str]]) -> None:
    source_roots = _source_roots()
    for section, rows in pow3r_ablation_table.SECTIONS:
        for row in rows:
            for _dataset_label, dataset in pow3r_ablation_table.DATASETS:
                source = pow3r_ablation_table.source_for(row, dataset)
                if "/" in source:
                    root, method = [part.strip() for part in source.split("/", 1)]
                    model_id = f"{root}/{method}"
                    if root == "h17_06_pow3r_official_complete_20260521":
                        path = _flat_json_path(root, method, dataset)
                    else:
                        path = _h16_style_json_path(root, method, dataset)
                    if not path.exists():
                        records = table_utils.load_records(source_roots, [dataset], {method})
                        record = records.get((method, dataset))
                        if record is not None and record.json_path is not None:
                            path = record.json_path
                else:
                    model_id = source
                    path = None
                _write_row(
                    out,
                    table="pow3r_conditioning",
                    section=section,
                    dataset=dataset,
                    row_label=row.label,
                    model_id=model_id,
                    json_path=path if path is not None and path.exists() else None,
                )


def _emit_pi3x_finetune_table(out: list[list[str]], source_roots: list[Path]) -> None:
    records = pi3x_finetune_table.load_table_records(source_roots)
    for section, rows in pi3x_finetune_table.SECTIONS:
        for row in rows:
            for dataset in table_utils.DATASETS:
                for mode, mode_label in pi3x_finetune_table.MODES:
                    method = pi3x_finetune_table.method_for(row, dataset, mode)
                    record = records[(method, dataset)]
                    _write_row(
                        out,
                        table="pi3x_finetune",
                        section=section,
                        dataset=dataset,
                        row_label=f"{row.label} [{mode_label}]",
                        model_id=method,
                        json_path=record.json_path,
                    )


def main() -> None:
    source_roots = _source_roots()
    out = [["table", "section", "dataset", "row_label", "model_id", "json_path"]]

    _emit_main_table(out, source_roots)

    records = table_utils.load_records(
        source_roots,
        table_utils.DATASETS,
        table_utils.needed_methods(pipeline_ablation_table.ROWS, table_utils.DATASETS),
    )
    _emit_eval_record_table(
        out,
        table="pipeline_ablation",
        rows=pipeline_ablation_table.ROWS,
        datasets=table_utils.DATASETS,
        records=records,
    )

    records = table_utils.load_records(
        source_roots,
        table_utils.VIEW_COUNT_DATASETS,
        table_utils.needed_methods(view_count_table.ROWS, table_utils.VIEW_COUNT_DATASETS),
    )
    _emit_eval_record_table(
        out,
        table="view_count",
        rows=view_count_table.ROWS,
        datasets=table_utils.VIEW_COUNT_DATASETS,
        records=records,
    )

    records = table_utils.load_records(
        source_roots,
        table_utils.DATASETS,
        table_utils.needed_methods(camera_table.ROWS, table_utils.DATASETS),
    )
    _emit_eval_record_table(
        out,
        table="camera",
        rows=camera_table.ROWS,
        datasets=table_utils.DATASETS,
        records=records,
    )

    records = table_utils.load_records(
        source_roots,
        table_utils.SUPPLEMENTAL_DATASETS,
        table_utils.needed_methods(supplemental_table.ROWS, table_utils.SUPPLEMENTAL_DATASETS),
    )
    _emit_eval_record_table(
        out,
        table="supplemental",
        rows=supplemental_table.ROWS,
        datasets=table_utils.SUPPLEMENTAL_DATASETS,
        records=records,
    )

    records = table_utils.load_records(
        source_roots,
        table_utils.SUPPLEMENTAL_DATASETS,
        table_utils.needed_methods(supplemental_camera_table.ROWS, table_utils.SUPPLEMENTAL_DATASETS),
    )
    _emit_eval_record_table(
        out,
        table="supplemental_camera",
        rows=supplemental_camera_table.ROWS,
        datasets=table_utils.SUPPLEMENTAL_DATASETS,
        records=records,
    )

    _emit_dataset_support_table(out, source_roots)
    _emit_model_development_ablation_table(out)
    _emit_fullres_romav2_table(out)
    _emit_gt_scaffold_table(out, source_roots)
    _emit_point_budget_table(out)
    _emit_pow3r_conditioning_table(out)
    _emit_pi3x_finetune_table(out, source_roots)

    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_OUTPUT.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(out)
    print(DEFAULT_OUTPUT)


if __name__ == "__main__":
    main()
