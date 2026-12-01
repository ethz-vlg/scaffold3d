#!/usr/bin/env python3

import argparse
import datetime as dt
import html
import json
import os
import re
from pathlib import Path
from typing import Any


DEFAULT_DATASETS = ["scannetpp_4", "eth3d_4", "tandt_4", "4ddress", "mvdvrk"]
MISSING_CELL = "X"
PRECOMPUTED_OVERLAP_COVERAGE_JSON = Path(__file__).with_name("overlap_dataset_coverage_use_mast3r_res1.json")
ENABLE_DM_GEOMETRY_REPORT = False  # flip to True to restore 1/5/10dm geometry rendering
OVERLAP_BIN_REPORT_SPECS = [
    ("1", "1"),
    ("2p", "2+"),
    ("2", "2"),
    ("3", "3"),
    ("4", "4"),
    ("4p", "4+"),
]
OVERLAP_DLT_SPLIT_REPORT_SPECS = [
    ("nodlt", "nodlt"),
    ("dlt", "dlt"),
]
OVERLAP_THRESHOLD_REPORT_SPECS = [
    ("auc1", "AUC@1cm", "1"),
    ("auc10", "AUC@10cm", "10"),
]
if ENABLE_DM_GEOMETRY_REPORT:
    OVERLAP_THRESHOLD_REPORT_SPECS.append(("auc10dm", "AUC@10dm", "10dm"))

GEOMETRY_KEYS = [("auc1", "auc1"), ("auc5", "auc5"), ("auc10", "auc10")]
GEOMETRY_TITLE = "Geometry (AUC@1/5/10cm)"
GEOMETRY_SUBTITLE = (
    "Cell format: <code>auc1/auc5/auc10</code>. "
    "Background color is scaled by auc10. The <code>auc10</code> curve integrates thresholds 1..10cm."
)
PAIRWISE_GEOMETRY_SUBTITLE = (
    "Cell format: <code>auc1/auc5/auc10</code>. "
    "The <code>auc10</code> curve integrates thresholds 1..10cm."
)
if ENABLE_DM_GEOMETRY_REPORT:
    GEOMETRY_KEYS.extend([("auc1dm", "auc1dm"), ("auc5dm", "auc5dm"), ("auc10dm", "auc10dm")])
    GEOMETRY_TITLE = "Geometry (AUC@1/5/10cm and 1/5/10dm)"
    GEOMETRY_SUBTITLE = (
        "Cell format: <code>auc1/auc5/auc10/auc1dm/auc5dm/auc10dm</code>. "
        "Background color is scaled by auc10. The <code>auc10</code> curve integrates thresholds 1..10cm, "
        "and <code>auc10dm</code> integrates thresholds 1..10dm."
    )
    PAIRWISE_GEOMETRY_SUBTITLE = (
        "Cell format: <code>auc1/auc5/auc10/auc1dm/auc5dm/auc10dm</code>. "
        "The <code>auc10</code> curve integrates thresholds 1..10cm, and <code>auc10dm</code> integrates thresholds 1..10dm."
    )


def _fmt(v: Any, ndigits: int) -> str:
    if v is None:
        return MISSING_CELL
    if isinstance(v, (int, float)):
        return f"{v:.{ndigits}f}"
    return html.escape(str(v))


def _fmt_best(v: Any, best: Any, ndigits: int) -> str:
    if not isinstance(v, (int, float)):
        return MISSING_CELL
    txt = _fmt(v, ndigits)
    if isinstance(best, (int, float)):
        best_txt = _fmt(best, ndigits)
        if txt == best_txt:
            return f"<span class=\"best\">{txt}</span>"
    return txt


def _fmt_with_scene_count(cell_html: str, rec: dict[str, Any] | None) -> str:
    if rec is None:
        return cell_html
    n = rec.get("scene_count")
    if not isinstance(n, int):
        return cell_html
    if n < 0:
        return cell_html
    ok = rec.get("scene_success_count")
    if isinstance(ok, int) and 0 <= ok < n:
        return f"<span class=\"nseq\">[{ok:02d}/{n:02d}]</span> {cell_html}"
    return f"<span class=\"nseq\">[{n:02d}]</span> {cell_html}"


def _color_for(t: float) -> str:
    u = max(0.0, min(1.0, float(t)))
    c0 = (223, 140, 130)
    c1 = (230, 205, 125)
    c2 = (142, 197, 145)
    if u <= 0.5:
        a = u / 0.5
        rgb = (
            round(c0[0] + (c1[0] - c0[0]) * a),
            round(c0[1] + (c1[1] - c0[1]) * a),
            round(c0[2] + (c1[2] - c0[2]) * a),
        )
    else:
        b = (u - 0.5) / 0.5
        rgb = (
            round(c1[0] + (c2[0] - c1[0]) * b),
            round(c1[1] + (c2[1] - c1[1]) * b),
            round(c1[2] + (c2[2] - c1[2]) * b),
        )
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def _safe_rel(base_dir: Path, target_path: Path) -> str:
    return os.path.relpath(target_path.resolve(), base_dir.resolve()).replace("\\", "/")


def _write_text_atomic(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    # Write into the same directory so the final rename stays atomic on the
    # target filesystem and readers never observe a half-written report.
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _display_dataset(ds: str) -> str:
    if ds == "mvdvrk":
        return "mvdvrk (in mm)"
    return ds


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _split_repro_suffix(name: str) -> tuple[str, int]:
    if name.endswith("_RR"):
        return name[:-3], 2
    if name.endswith("_R"):
        return name[:-2], 1
    return name, 0


def _rrd_matches_dataset(rrd_path: Path, dataset: str) -> bool:
    name = rrd_path.name
    if f"_{dataset}_" in name:
        return True
    if f"_{dataset}." in name:
        return True
    if f"__{dataset}_" in name:
        return True
    if f"__{dataset}." in name:
        return True
    return False


def _looks_like_ggpt_payload(data: dict[str, Any]) -> bool:
    if not isinstance(data, dict):
        return False
    if not isinstance(data.get("average"), dict):
        return False
    if not isinstance(data.get("dataset"), str):
        return False
    if not isinstance(data.get("model"), str):
        return False
    return True


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_precomputed_overlap_coverage() -> dict[str, dict[str, Any]]:
    if PRECOMPUTED_OVERLAP_COVERAGE_JSON.is_file() is False:
        return {}
    data = _read_json(PRECOMPUTED_OVERLAP_COVERAGE_JSON)
    datasets = data.get("datasets")
    if isinstance(datasets, dict) is False:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for ds, rec in datasets.items():
        if isinstance(ds, str) and isinstance(rec, dict):
            out[ds] = rec
    return out


def _extract_points_auc(avg: dict[str, Any], unit: str | None, *, exact: bool = False) -> tuple[Any, Any, Any]:
    if unit:
        k1 = f"points/auc@01{unit}(%)"
        k5 = f"points/auc@05{unit}(%)"
        k10 = f"points/auc@10{unit}(%)"
        if k1 in avg and k5 in avg and k10 in avg:
            return avg.get(k1), avg.get(k5), avg.get(k10)
        if exact:
            return None, None, None

    def _find(pattern: str):
        for k, v in avg.items():
            if re.fullmatch(pattern, k):
                return v
        return None

    a1 = _find(r"points/auc@01.*\(%\)")
    a5 = _find(r"points/auc@05.*\(%\)")
    a10 = _find(r"points/auc@10.*\(%\)")
    return a1, a5, a10


def _extract_prefixed_points_auc(
    avg: dict[str, Any],
    prefix: str,
    unit: str | None,
    *,
    exact: bool = False,
) -> tuple[Any, Any, Any]:
    if unit:
        k1 = f"{prefix}points/auc@01{unit}(%)"
        k5 = f"{prefix}points/auc@05{unit}(%)"
        k10 = f"{prefix}points/auc@10{unit}(%)"
        if k1 in avg and k5 in avg and k10 in avg:
            return avg.get(k1), avg.get(k5), avg.get(k10)
        if exact:
            return None, None, None

    def _find(pattern: str):
        for k, v in avg.items():
            if re.fullmatch(pattern, k):
                return v
        return None

    a1 = _find(re.escape(prefix) + r"points/auc@01.*\(%\)")
    a5 = _find(re.escape(prefix) + r"points/auc@05.*\(%\)")
    a10 = _find(re.escape(prefix) + r"points/auc@10.*\(%\)")
    return a1, a5, a10


def _average_successful_per_scene(per_scene: Any, unit: str | None) -> tuple[dict[str, float], int]:
    if isinstance(per_scene, dict) is False:
        return {}, 0

    vals_by_key: dict[str, list[float]] = {}
    success_count = 0
    for scene_metrics in per_scene.values():
        if isinstance(scene_metrics, dict) is False:
            continue
        a1, a5, a10 = _extract_points_auc(scene_metrics, unit, exact=True)
        if not all(isinstance(v, (int, float)) for v in (a1, a5, a10)):
            continue
        success_count += 1
        for key, value in scene_metrics.items():
            if isinstance(value, (int, float)) and value == value:
                vals_by_key.setdefault(key, []).append(float(value))

    avg = {key: sum(vals) / len(vals) for key, vals in vals_by_key.items() if len(vals) > 0}
    return avg, success_count


def _infer_method_and_run_dir(source_root: Path, json_path: Path, dataset: str, model: str) -> tuple[str, Path]:
    try:
        rel = json_path.relative_to(source_root)
    except ValueError:
        return model, json_path.parent

    parts = list(rel.parts)
    if "ggpt" in parts:
        idx = parts.index("ggpt")
        if idx > 0:
            run_dir = source_root.joinpath(*parts[:idx])
            run_name = parts[idx - 1]
            method = run_name
            suffix = f"__{dataset}"
            if run_name.endswith(suffix):
                method = run_name[: -len(suffix)]
            return method, run_dir
        # source_root can itself be a single run dir (rel path like ggpt/*.json)
        run_dir = source_root
        run_name = source_root.name
        method = run_name
        suffix = f"__{dataset}"
        if run_name.endswith(suffix):
            method = run_name[: -len(suffix)]
        return method, run_dir

    if len(parts) >= 2:
        parent = parts[0]
        run_dir = source_root / parent
        # Some local compare roots group canonical model rows under helper directory
        # names like h10_init/ or pi3_post/. For reports, keep the JSON model name as
        # the row identity instead of leaking the helper dir into synthetic labels.
        if re.fullmatch(r"(h10|pi3|pi3x)_(init|dlt|dummy|post|our)", parent):
            return model, run_dir
        for prefix in (
            f"core__{dataset}__",
            f"h10__{dataset}__",
            f"ggpt__{dataset}__",
            f"h10only__{dataset}__",
        ):
            if parent.startswith(prefix):
                # Independent overnight overlap jobs are stored as
                # kind__dataset__method/<model>_<dataset>.json. Treat those as
                # normal method rows rather than leaking the job-dir prefix
                # into synthetic row labels.
                return model, run_dir
        if parent in (f"ggpt_{dataset}", f"h10_{dataset}"):
            # Some compare roots store per-dataset JSONs in directories like
            # ggpt_<dataset>/ or h10_<dataset>/ and the real method identity is
            # only present in the JSON filename/model field.
            return model, run_dir
        suffix = f"__{dataset}"
        if parent.endswith(suffix):
            return parent[: -len(suffix)], run_dir
        return parent, run_dir

    return model, json_path.parent


def _row_label(method: str, model: str, collapse_iter: bool) -> str:
    if collapse_iter:
        if model == method:
            return method
        if model == "mpsfm" and method.startswith("mpsfm-original"):
            return method
        if model.startswith("iter_"):
            return f"{method}:{model}"
        return f"{method}:{model}"
    return method


def _normalize_sharded_method_name(method: str, model: str) -> str:
    m = re.fullmatch(r"(.+)_g\d+", method)
    if m is None:
        return method
    base = m.group(1)
    if model == base:
        return base
    if isinstance(model, str) and model.startswith("iter_"):
        return base
    return method


def _gather_candidate_jsons(source_root: Path) -> list[Path]:
    if source_root.is_file():
        return [source_root]
    files = set()
    # Keep discovery shallow first. Most active eval roots store payload JSONs as:
    #   <root>/<run_dir>/*.json
    # or
    #   <root>/<dataset_dir>/ggpt/*.json
    # Full recursive walks over large scratch roots can take minutes and leave
    # report pages effectively stale while new JSONs already exist.
    for p in source_root.glob("*.json"):
        files.add(p)
    for p in source_root.glob("*/*.json"):
        files.add(p)
    for p in source_root.glob("*/ggpt/*.json"):
        files.add(p)
    if len(files) == 0:
        for p in source_root.rglob("ggpt/*.json"):
            files.add(p)
    return sorted(files)


def _collect_records(
    source_roots: list[Path],
    datasets: list[str],
    collapse_iter: bool,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]], list[str]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    artifacts: dict[tuple[str, str, str], dict[str, Any]] = {}
    source_notes: list[str] = []

    for src in source_roots:
        if src.exists() is False:
            raise FileNotFoundError(f"source root not found: {src}")
        candidates = _gather_candidate_jsons(src)
        source_notes.append(f"{src} ({len(candidates)} candidates)")
        for p in candidates:
            try:
                data = _read_json(p)
            except Exception:
                continue
            if _looks_like_ggpt_payload(data) is False:
                continue
            dataset = data.get("dataset")
            if dataset not in datasets:
                continue
            model = data.get("model")
            unit = data.get("unit")
            metric_unit = unit if isinstance(unit, str) and unit else "cm"
            avg_raw = data.get("average", {})
            avg = dict(avg_raw) if isinstance(avg_raw, dict) else {}
            per_scene = data.get("per_scene", {})
            if isinstance(per_scene, dict):
                scene_count = len(per_scene)
            else:
                scene_count = 0
            derived_avg, scene_success_count = _average_successful_per_scene(per_scene, metric_unit)
            for avg_key, avg_value in derived_avg.items():
                avg.setdefault(avg_key, avg_value)
            if scene_count > scene_success_count:
                avg.setdefault("scene_failures", float(scene_count - scene_success_count))
            method, run_dir = _infer_method_and_run_dir(src, p, dataset, model)
            method = _normalize_sharded_method_name(method, model)
            row = _row_label(method, model, collapse_iter=collapse_iter)
            a1, a5, a10 = _extract_points_auc(avg, metric_unit, exact=True)
            a1dm, a5dm, a10dm = _extract_points_auc(avg, "dm", exact=True)

            rec = {
                "row": row,
                "method": method,
                "model": model,
                "dataset": dataset,
                "unit": unit,
                "auc1": a1,
                "auc5": a5,
                "auc10": a10,
                "auc1dm": a1dm,
                "auc5dm": a5dm,
                "auc10dm": a10dm,
                "pose_auc1": avg.get("extrinsics/auc@01(%)"),
                "pose_auc3": avg.get("extrinsics/auc@03(%)"),
                "pose_auc5": avg.get("extrinsics/auc@05(%)"),
                "pose_auc10": avg.get("extrinsics/auc@10(%)"),
                "fovx": avg.get("fovx_error_mean(deg)"),
                "fovy": avg.get("fovy_error_mean(deg)"),
                "fov": avg.get("fov_error_mean(deg)"),
                "inl1": avg.get("gt_inl1"),
                "inl2": avg.get("gt_inl2"),
                "inl5": avg.get("gt_inl5"),
                "inl10": avg.get("gt_inl10"),
                "cov5": avg.get("gt_cov_inl5"),
                "depth_scale_rel": avg.get("depth_scale_rel"),
                "depth_scale_tau101": avg.get("depth_scale_tau101"),
                "depth_scale_tau103": avg.get("depth_scale_tau103"),
                "depth_scale_tau110": avg.get("depth_scale_tau110"),
                "depth_scale_shift_rel": avg.get("depth_scale_shift_rel"),
                "depth_scale_shift_tau101": avg.get("depth_scale_shift_tau101"),
                "depth_scale_shift_tau103": avg.get("depth_scale_shift_tau103"),
                "depth_scale_shift_tau110": avg.get("depth_scale_shift_tau110"),
                "depth_umeyama_rel": avg.get("depth_umeyama_rel"),
                "depth_umeyama_tau101": avg.get("depth_umeyama_tau101"),
                "depth_umeyama_tau103": avg.get("depth_umeyama_tau103"),
                "depth_umeyama_tau110": avg.get("depth_umeyama_tau110"),
                "eval_points_used": avg.get("eval_points_used"),
                "scene_count": scene_count,
                "scene_success_count": scene_success_count,
                "scene_failures": avg.get("scene_failures"),
                "json_path": p,
                "run_dir": run_dir,
            }
            for bin_tag, _bin_label in OVERLAP_BIN_REPORT_SPECS:
                prefix = f"overlap@{bin_tag}/"
                oa1, oa5, oa10 = _extract_prefixed_points_auc(avg, prefix, metric_unit, exact=True)
                oa1dm, oa5dm, oa10dm = _extract_prefixed_points_auc(avg, prefix, "dm", exact=True)
                rec[f"overlap_{bin_tag}_auc1"] = oa1
                rec[f"overlap_{bin_tag}_auc5"] = oa5
                rec[f"overlap_{bin_tag}_auc10"] = oa10
                rec[f"overlap_{bin_tag}_auc1dm"] = oa1dm
                rec[f"overlap_{bin_tag}_auc5dm"] = oa5dm
                rec[f"overlap_{bin_tag}_auc10dm"] = oa10dm
            for split_tag, _split_label in OVERLAP_DLT_SPLIT_REPORT_SPECS:
                prefix = f"overlap@{split_tag}/"
                oa1, oa5, oa10 = _extract_prefixed_points_auc(avg, prefix, metric_unit, exact=True)
                oa1dm, oa5dm, oa10dm = _extract_prefixed_points_auc(avg, prefix, "dm", exact=True)
                rec[f"overlap_{split_tag}_auc1"] = oa1
                rec[f"overlap_{split_tag}_auc5"] = oa5
                rec[f"overlap_{split_tag}_auc10"] = oa10
                rec[f"overlap_{split_tag}_auc1dm"] = oa1dm
                rec[f"overlap_{split_tag}_auc5dm"] = oa5dm
                rec[f"overlap_{split_tag}_auc10dm"] = oa10dm
            rec["overlap_dlt_ratio"] = avg.get("overlap@dlt/ratio(%)")

            key = (row, dataset)
            old = records.get(key)
            if old is None:
                records[key] = rec
            else:
                old_scene_count = int(old.get("scene_count", 0))
                new_scene_count = int(scene_count)
                if new_scene_count > old_scene_count:
                    records[key] = rec
                elif new_scene_count == old_scene_count:
                    old_mtime = old["json_path"].stat().st_mtime
                    new_mtime = p.stat().st_mtime
                    if new_mtime >= old_mtime:
                        records[key] = rec

            art_key = (row, dataset, str(run_dir.resolve()))
            art = artifacts.get(art_key)
            if art is None:
                artifacts[art_key] = {
                    "row": row,
                    "dataset": dataset,
                    "run_dir": run_dir,
                    "json_paths": [p],
                }
            else:
                art["json_paths"].append(p)

    return records, artifacts, source_notes


def _filter_partial_records_by_dataset_scene_count(
    records: dict[tuple[str, str], dict[str, Any]],
    artifacts: dict[tuple[str, str, str], dict[str, Any]],
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str, str], dict[str, Any]],
    list[tuple[str, str, int, int, str]],
]:
    max_scene_count_by_dataset: dict[str, int] = {}
    for (_row, dataset), rec in records.items():
        sc = rec.get("scene_count")
        if isinstance(sc, (int, float)):
            max_scene_count_by_dataset[dataset] = max(max_scene_count_by_dataset.get(dataset, 0), int(sc))

    filtered_records: dict[tuple[str, str], dict[str, Any]] = {}
    visible_keys: set[tuple[str, str]] = set()
    dropped: list[tuple[str, str, int, int, str]] = []
    for key, rec in records.items():
        row, dataset = key
        max_sc = int(max_scene_count_by_dataset.get(dataset, 0))
        sc_raw = rec.get("scene_count")
        sc = int(sc_raw) if isinstance(sc_raw, (int, float)) else 0
        success_raw = rec.get("scene_success_count")
        success = int(success_raw) if isinstance(success_raw, (int, float)) else sc
        failures_raw = rec.get("scene_failures")
        failures = float(failures_raw) if isinstance(failures_raw, (int, float)) else 0.0
        if (max_sc > 0 and sc < max_sc) or success < sc or failures > 0.0:
            json_path = rec.get("json_path")
            dropped.append((row, dataset, sc, max_sc, "" if isinstance(json_path, Path) is False else str(json_path)))
            continue
        filtered_records[key] = rec
        visible_keys.add(key)

    filtered_artifacts: dict[tuple[str, str, str], dict[str, Any]] = {}
    for art_key, item in artifacts.items():
        row, dataset, _run_dir = art_key
        if (row, dataset) not in visible_keys:
            continue
        filtered_artifacts[art_key] = item

    return filtered_records, filtered_artifacts, dropped


def _filter_records_by_row_patterns(
    records: dict[tuple[str, str], dict[str, Any]],
    artifacts: dict[tuple[str, str, str], dict[str, Any]],
    include_patterns: list[str] | None,
    exclude_patterns: list[str] | None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    include_res = [re.compile(p) for p in (include_patterns or []) if str(p).strip()]
    exclude_res = [re.compile(p) for p in (exclude_patterns or []) if str(p).strip()]

    def _keep(row: str) -> bool:
        if include_res and not any(rx.fullmatch(row) for rx in include_res):
            return False
        if exclude_res and any(rx.fullmatch(row) for rx in exclude_res):
            return False
        return True

    filtered_records: dict[tuple[str, str], dict[str, Any]] = {}
    visible_rows: set[str] = set()
    for key, rec in records.items():
        row, _dataset = key
        if not _keep(row):
            continue
        filtered_records[key] = rec
        visible_rows.add(row)

    filtered_artifacts: dict[tuple[str, str, str], dict[str, Any]] = {}
    for art_key, item in artifacts.items():
        row, _dataset, _run_dir = art_key
        if row not in visible_rows:
            continue
        filtered_artifacts[art_key] = item

    return filtered_records, filtered_artifacts


def _rename_rows(
    records: dict[tuple[str, str], dict[str, Any]],
    artifacts: dict[tuple[str, str, str], dict[str, Any]],
    rename_map: dict[str, str] | None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    if not rename_map:
        return records, artifacts

    out_records: dict[tuple[str, str], dict[str, Any]] = {}
    for (row, dataset), rec in records.items():
        new_row = rename_map.get(row, row)
        new_rec = dict(rec)
        new_rec["row"] = new_row
        out_records[(new_row, dataset)] = new_rec

    out_artifacts: dict[tuple[str, str, str], dict[str, Any]] = {}
    for (row, dataset, run_dir), item in artifacts.items():
        new_row = rename_map.get(row, row)
        out_artifacts[(new_row, dataset, run_dir)] = item

    return out_records, out_artifacts


def _sorted_rows(rows: set[str], row_order: list[str] | None = None) -> list[str]:
    order_map = {row: idx for idx, row in enumerate(row_order or [])}
    return sorted(
        rows,
        key=lambda row: (0, order_map[row]) if row in order_map else (1, _sort_row_label(row)),
    )


def _sort_row_label(label: str):
    def _split_method_mode(method_name: str) -> tuple[str, int]:
        m = re.match(r"^(.*)_it00$", method_name)
        if m is not None:
            return m.group(1), 0
        m = re.match(r"^(.*)_it00(_n\d+)$", method_name)
        if m is not None:
            return f"{m.group(1)}{m.group(2)}", 0
        m = re.match(r"^(.*)_mpsfm_i(\d+)$", method_name)
        if m is not None:
            return m.group(1), 10 + int(m.group(2))
        m = re.match(r"^(.*)_mpsfm_i(\d+)(_n\d+)$", method_name)
        if m is not None:
            return f"{m.group(1)}{m.group(3)}", 10 + int(m.group(2))
        m = re.match(r"^(.*)_mpsfm2_i(\d+)$", method_name)
        if m is not None:
            return m.group(1), 10 + int(m.group(2))
        m = re.match(r"^(.*)_mpsfm2_i(\d+)(_n\d+)$", method_name)
        if m is not None:
            return f"{m.group(1)}{m.group(3)}", 10 + int(m.group(2))
        m = re.match(r"^(.*)_mpsfm-predintrs_i(\d+)$", method_name)
        if m is not None:
            return m.group(1), 10 + int(m.group(2))
        m = re.match(r"^(.*)_mpsfm-predintrs_i(\d+)(_n\d+)$", method_name)
        if m is not None:
            return f"{m.group(1)}{m.group(3)}", 10 + int(m.group(2))
        m = re.match(r"^(.*)_mpsfm2-predintrs_i(\d+)$", method_name)
        if m is not None:
            return m.group(1), 10 + int(m.group(2))
        m = re.match(r"^(.*)_mpsfm2-predintrs_i(\d+)(_n\d+)$", method_name)
        if m is not None:
            return f"{m.group(1)}{m.group(3)}", 10 + int(m.group(2))
        m = re.match(r"^(.*)_GT(?:_i(\d+))?$", method_name)
        if m is not None:
            k = int(m.group(2)) if m.group(2) is not None else 0
            return m.group(1), 90 + k
        return method_name, 50

    priority = 1
    if label.startswith("mast3r_base"):
        priority = 0

    method = label
    if ":" in label:
        method = label.split(":", 1)[0]
    method_no_repro, repro_rank = _split_repro_suffix(method)

    # Explicit ordering for MP-SfM rows used in quick ablations.
    custom_method_order = {
        "_vggt": -30,
        "da3": -29,
        "mast3rsfm": -28,
        "ggpt_init": -27,
        "ggpt_dlt": -26,
        "ggpt_dummy": -25,
        "ggpt_post": -24,
        "ggpt_init_da3": -23,
        "ggpt_dlt_da3": -22,
        "ggpt_dummy_da3": -21,
        "ggpt_post_da3": -20,
        "ggpt_init_mast3rsfm": -19,
        "ggpt_dlt_mast3rsfm": -18,
        "ggpt_dummy_mast3rsfm": -17,
        "ggpt_post_mast3rsfm": -16,
        "ggpt_init_pi3": -15,
        "ggpt_dlt_pi3": -14,
        "ggpt_dummy_pi3": -13,
        "ggpt_post_pi3": -12,
        "ggpt_init_pi3x": -11,
        "ggpt_dlt_pi3x": -10,
        "ggpt_dummy_pi3x": -9,
        "ggpt_post_pi3x": -8,
        "pi3x_with_pi3x_dlt": -7.15,
        "pi3x_with_dlt_cams_and_points": -7.15,
        "pi3x_with_pi3x_dlt_cams": -7.14,
        "pi3x_with_pi3x_dlt_cams_SC_SP": -7.13,
        "ggpt_dlt_pi3x_with_pi3x_dlt_cams_SC_SP": -7.125,
        "ggpt_post_pi3x_with_pi3x_dlt_cams_SC_SP": -7.124,
        "mvsanywhere_ggptdlt_pi3x": -7.1,
        "mvsanywhere_gt": -7.0,
        "ggpt_init_mast3r": -6.8,
        "ggpt_dlt_mast3r": -6.7,
        "ggpt_post_mast3r": -6.6,
        "ggpt_init_h10dga": -6.5,
        "ggpt_dlt_h10dga": -6.4,
        "ggpt_post_h10dga": -6.3,
        "H10v4_00b_ggptsfm_dlt_nomapillary.002_our_dlt_and_DGA_dltanchorw3_i01_n131072": -6.2,
        "H10v4_00b_ggptsfm_dlt_nomapillary.002_it00": -5,
        "H10v4_00b_ggptsfm_dlt_nomapillary.002_it00_and_DGA_i00_n131072": -4,
        "H10v4_00b_ggptsfm_dlt_nomapillary.002_ggptsfm_dlt_and_intrs_i01_n131072": -3,
        "H10v4_00b_ggptsfm_dlt_nomapillary.002_ggptsfm_dlt_and_DGA_dltanchorw3_i01_n131072": -2,
        "mpsfm-original": 0,
        "mpsfm-original-predintrs": 1,
        "mpsfm": 2,
        "mpsfm-predintrs": 3,
    }
    custom_rank = custom_method_order.get(method_no_repro, 999)

    def _h10_tag_rank(tag: str) -> int:
        m = re.match(r"^(\d+)([a-z]?)$", str(tag))
        if m is None:
            return 999
        rank = int(m.group(1)) * 10
        if m.group(2):
            rank += ord(m.group(2)) - ord("a") + 1
        return rank

    m_h10dga_ckpt = re.match(r"^(ggpt_(?:init|dlt|post)_h10dga)_(\d+[a-z]?)$", method_no_repro)
    m_h10dga_base = re.match(r"^(ggpt_(?:init|dlt|post)_h10dga)$", method_no_repro)
    m_our_ckpt = re.match(
        r"^(H10v4_(\d+[a-z]?)_[^:]+_our_dlt_and_DGA_dltanchorw3_i01_n\d+)$",
        method_no_repro,
    )
    m_our_base = re.match(
        r"^(H10v4_00b_ggptsfm_dlt_nomapillary\.002_our_dlt_and_DGA_dltanchorw3_i01_n\d+)$",
        method_no_repro,
    )
    m_h05dga_ckpt = re.match(r"^(ggpt_(?:init|dlt|post)_h05dga)_(\d+[a-z]?)$", method_no_repro)
    m_our_h05_ckpt = re.match(
        r"^(H05v4_(\d+[a-z]?)_[^:]+_our_dlt_and_DGA_dltanchorw3_i01_n\d+)$",
        method_no_repro,
    )
    m_our_firstpass_h10 = re.match(r"^ours_h10dga_(\d+[a-z]?)__firstpass$", method_no_repro)
    m_our_firstpass_h05 = re.match(r"^ours_h05dga_(\d+[a-z]?)__firstpass$", method_no_repro)
    if (
        m_h10dga_ckpt is not None
        or m_h10dga_base is not None
        or m_our_ckpt is not None
        or m_our_base is not None
        or m_h05dga_ckpt is not None
        or m_our_h05_ckpt is not None
        or m_our_firstpass_h10 is not None
        or m_our_firstpass_h05 is not None
    ):
        custom_rank = -6.1

    method_base = method
    method_stem, mode_rank = _split_method_mode(method_no_repro)
    gt_group = 1 if mode_rank >= 90 else 0

    # Keep H-runs grouped with all non-GT rows first, then GT rows.
    # This avoids interleaving "...:iter_01" and "..._GT:iter_02" row-by-row.
    h_group = 1
    if re.match(r"^H\d", method_stem) is not None:
        h_group = 0
    if re.match(r"^A\d{2}[a-z]?_", method_stem) is not None:
        h_group = 2
    if (
        m_h10dga_ckpt is not None
        or m_h10dga_base is not None
        or m_our_ckpt is not None
        or m_our_base is not None
        or m_h05dga_ckpt is not None
        or m_our_h05_ckpt is not None
        or m_our_firstpass_h10 is not None
        or m_our_firstpass_h05 is not None
    ):
        h_group = 0

    method_family = method_stem
    n_variant = -1
    ggpt_variant_order = {
        "ggpt_init": 0,
        "ggpt_dlt": 1,
        "ggpt_dummy": 2,
        "ggpt_post": 3,
        "ggpt_post_no_gt_input_filters": 4,
    }
    if method_no_repro in ggpt_variant_order:
        method_family = "ggpt"
        mode_rank = ggpt_variant_order[method_no_repro]
    m_n = re.match(r"^(.*_n)(\d+)(_.+)$", method_stem)
    if m_n is not None:
        method_family = f"{m_n.group(1)}{m_n.group(3)}"
        n_variant = int(m_n.group(2))
    if m_h10dga_ckpt is not None:
        # Group the H10 checkpoint sweep by family first so the report reads as
        # init 01..10, then dlt 01..10, then post 01..10, then our rows 01..10.
        n_variant = _h10_tag_rank(m_h10dga_ckpt.group(2))
        mode_rank = {
            "ggpt_init_h10dga": 0,
            "ggpt_dlt_h10dga": 1,
            "ggpt_post_h10dga": 2,
        }[m_h10dga_ckpt.group(1)]
        method_family = f"h10dga_ckpt_sweep_{mode_rank}"
    if m_h10dga_base is not None:
        mode_rank = {
            "ggpt_init_h10dga": 0,
            "ggpt_dlt_h10dga": 1,
            "ggpt_post_h10dga": 2,
        }[m_h10dga_base.group(1)]
        method_family = f"h10dga_ckpt_sweep_{mode_rank}"
        n_variant = 0
    if m_our_ckpt is not None:
        mode_rank = 3
        method_family = f"h10dga_ckpt_sweep_{mode_rank}"
        n_variant = _h10_tag_rank(m_our_ckpt.group(2))
    if m_our_base is not None:
        mode_rank = 3
        method_family = f"h10dga_ckpt_sweep_{mode_rank}"
        n_variant = 0
    if m_h05dga_ckpt is not None:
        # Keep the legacy H05DGA add-on rows as one contiguous quartet
        # directly after the H10 00b/01..10 sweep, ordered
        # init -> dlt -> post -> ours.
        n_variant = 100 + _h10_tag_rank(m_h05dga_ckpt.group(2))
        mode_rank = {
            "ggpt_init_h05dga": 0,
            "ggpt_dlt_h05dga": 1,
            "ggpt_post_h05dga": 2,
        }[m_h05dga_ckpt.group(1)]
        method_family = "h10dga_ckpt_sweep_h05"
    if m_our_h05_ckpt is not None:
        mode_rank = 3
        method_family = "h10dga_ckpt_sweep_h05"
        n_variant = 100 + _h10_tag_rank(m_our_h05_ckpt.group(2))
    if m_our_firstpass_h10 is not None:
        mode_rank = 2.5
        method_family = "h10dga_ckpt_sweep_3"
        n_variant = _h10_tag_rank(m_our_firstpass_h10.group(1))
    if m_our_firstpass_h05 is not None:
        mode_rank = 2.5
        method_family = "h10dga_ckpt_sweep_h05"
        n_variant = 100 + _h10_tag_rank(m_our_firstpass_h05.group(1))

    if ":iter_" in label:
        _method, it = label.split(":", 1)
        try:
            n = int(it.split("_", 1)[1])
        except Exception:
            n = 999
        return (
            priority,
            custom_rank,
            h_group,
            gt_group,
            method_family,
            n_variant,
            mode_rank,
            repro_rank,
            method_no_repro,
            0,
            n,
            label,
        )
    return (
        priority,
        custom_rank,
        h_group,
        gt_group,
        method_family,
        n_variant,
        mode_rank,
        repro_rank,
        method_no_repro,
        1,
        0,
        label,
    )


def _row_label_classes(row: str) -> list[str]:
    classes: list[str] = []
    if _is_gt_row(row):
        classes.append("row-gt")
    row_l = row.lower()
    if "our" in row_l:
        classes.append("row-our")
    elif "post" in row_l:
        classes.append("row-post")
    elif "ggpt_dlt" in row_l:
        classes.append("row-dlt")
    elif "init" in row_l or row_l.startswith("pi3x_with_"):
        classes.append("row-init")
    return classes


def _row_label_html(row: str) -> str:
    txt = html.escape(row)
    classes = _row_label_classes(row)
    if len(classes) == 0:
        return txt
    return f"<span class=\"{' '.join(classes)}\">{txt}</span>"


def _row_filter_attrs(row: str) -> str:
    return f' data-method="{html.escape(row)}"'


def _render_method_filter_panel(lines: list[str], rows: list[str]) -> None:
    if len(rows) == 0:
        return
    lines.append("<section class=\"group group-ggpt\">")
    lines.append("<h2>Method Filter</h2>")
    lines.append("<p class=\"sub\">Show only the selected methods. Useful for cleaner screenshots.</p>")
    lines.append("<section class=\"card\">")
    lines.append("<div class=\"method-filter-toolbar\">")
    lines.append("<div class=\"method-filter-actions\">")
    lines.append("<button type=\"button\" class=\"metric-btn\" data-method-filter-select-all=\"1\">select all</button>")
    lines.append("<button type=\"button\" class=\"metric-btn\" data-method-filter-deselect-all=\"1\">deselect all</button>")
    lines.append("<button type=\"button\" class=\"metric-btn\" data-method-filter-reset-saved=\"1\">reset saved</button>")
    lines.append("</div>")
    lines.append("<div class=\"method-filter-status\"><span id=\"method-filter-count\"></span></div>")
    lines.append("</div>")
    lines.append("<div class=\"method-filter-grid\">")
    for row in rows:
        lines.append(
            "<label class=\"method-filter-item\">"
            f"<input type=\"checkbox\" class=\"method-filter-toggle\" value=\"{html.escape(row)}\" checked> "
            f"{_row_label_html(row)}"
            "</label>"
        )
    lines.append("</div>")
    lines.append("</section>")
    lines.append("</section>")


def _is_gt_row(row: str) -> bool:
    return re.search(r"(?:^|_)GT(?:$|[_:-])", row) is not None


def _maybe_dim_gt_cell(row: str, cell_html: str) -> str:
    if _is_gt_row(row):
        cell_html = re.sub(r"<span class=\"best\">(.*?)</span>", r"\1", cell_html)
        return f"<span class=\"cell-gt\">{cell_html}</span>"
    return cell_html


def _iter_num_from_row_label(label: str) -> int | None:
    m = re.search(r":iter_?(\d+)$", label)
    if m is None:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _row_method_name(label: str) -> str:
    return label.split(":", 1)[0]


def _is_pairwise_eligible_method(method: str) -> bool:
    if method in {"mast3r_base", "mast3rsfm", "mast3rsfm_yutong"}:
        return True
    if method.startswith("mast3r_base"):
        return True
    if re.fullmatch(r"[A-Za-z]\d{2}[A-Za-z0-9_\-]*\.\d+", method) is not None:
        return True
    return False


def _filter_pairwise_records(
    records: dict[tuple[str, str], dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (row, ds), rec in records.items():
        method = _row_method_name(row)
        if _is_pairwise_eligible_method(method) is False:
            continue
        it = _iter_num_from_row_label(row)
        if it is not None and it != 1:
            continue
        out[(row, ds)] = rec
    return out


def _resolve_method_to_row(method: str, available_rows: list[str]) -> str | None:
    exact = [r for r in available_rows if r == method]
    if len(exact) > 0:
        return exact[0]

    pref_iter1 = [r for r in available_rows if r == f"{method}:iter_01" or r == f"{method}:iter01"]
    if len(pref_iter1) > 0:
        return sorted(pref_iter1, key=_sort_row_label)[0]

    pref = [r for r in available_rows if r.startswith(f"{method}:")]
    if len(pref) == 0:
        return None

    with_iter = [(r, _iter_num_from_row_label(r)) for r in pref]
    with_iter = [(r, n) for r, n in with_iter if n is not None]
    if len(with_iter) > 0:
        with_iter.sort(key=lambda x: (x[1], x[0]))
        return with_iter[-1][0]

    return sorted(pref, key=_sort_row_label)[-1]


def _mean_or_none(vals: list[float]) -> float | None:
    if len(vals) == 0:
        return None
    return float(sum(vals) / len(vals))


def _extract_labels_payload(labels_json: Path) -> dict[str, str]:
    data = _read_json(labels_json)
    if isinstance(data, dict) and isinstance(data.get("labels"), dict):
        labels = data["labels"]
    elif isinstance(data, dict) and all(isinstance(k, str) for k in data.keys()):
        labels = data
    else:
        raise ValueError(f"invalid labels payload: {labels_json}")
    out: dict[str, str] = {}
    for sid, lab in labels.items():
        if isinstance(sid, str) is False:
            raise ValueError(f"non-string scene id in {labels_json}: {sid}")
        if isinstance(lab, str) is False:
            raise ValueError(f"non-string label in {labels_json}: {sid} -> {lab}")
        out[sid] = lab
    return out


def _load_subset_columns(labels_json: Path, dataset: str) -> list[tuple[str, str, list[str]]]:
    labels = _extract_labels_payload(labels_json)
    if dataset == "eth3d_4":
        order = [
            ("office", "office"),
            ("other_indoor", "other_indoor"),
            ("outdoor", "outdoor"),
        ]
    elif dataset == "tandt_4":
        order = [
            ("indoor_other", "indoor_other"),
            ("outdoor_other", "outdoor_other"),
            ("outdoor_building", "outdoor_building"),
            ("vehicle", "outdoor_vehicle"),
        ]
    else:
        uniq = sorted(set(labels.values()))
        order = [(u, u) for u in uniq]

    by_label: dict[str, list[str]] = {k: [] for k, _ in order}
    dynamic_mode = dataset not in {"eth3d_4", "tandt_4"}
    for sid, lab in sorted(labels.items()):
        if lab not in by_label:
            if dynamic_mode:
                by_label[lab] = []
                order.append((lab, lab))
            else:
                raise ValueError(f"unsupported label for {dataset} in {labels_json}: {sid} -> {lab}")
        by_label[lab].append(sid)

    all_ids = sorted([sid for sid, _lab in labels.items()])
    cols: list[tuple[str, str, list[str]]] = [("all", "all", all_ids)]
    for lid, disp in order:
        cols.append((lid, disp, sorted(by_label.get(lid, []))))
    return cols


def _dataset_subset_title(dataset: str) -> str:
    if dataset == "eth3d_4":
        return "ETH3D Scene-Type Subsets"
    if dataset == "tandt_4":
        return "T&T Scene-Type Subsets"
    return f"{dataset} Scene-Type Subsets"


def _label_overrides_for_dataset(dataset: str) -> dict[str, str]:
    if dataset == "tandt_4":
        return {"vehicle": "outdoor_vehicle"}
    return {}


def _resolve_methods_extra(methods_extra: list[str], available_rows: list[str], default_method_order: list[str]) -> list[str]:
    merged: list[str] = []
    seen = set()
    for m in default_method_order:
        if m not in seen:
            merged.append(m)
            seen.add(m)
    for m in methods_extra:
        if m not in seen:
            merged.append(m)
            seen.add(m)

    out = []
    used = set()
    for method in merged:
        resolved = _resolve_method_to_row(method, available_rows)
        if resolved is None:
            resolved = method
        if resolved not in used:
            out.append(resolved)
            used.add(resolved)
    return out


def _compute_subset_metrics_from_json(json_path: Path, scene_ids: list[str]) -> dict[str, Any]:
    payload = _read_json(json_path)
    per_scene = payload.get("per_scene", {})
    unit = payload.get("unit")
    if isinstance(per_scene, dict) is False:
        return {}

    auc1_vals: list[float] = []
    auc5_vals: list[float] = []
    auc10_vals: list[float] = []
    auc1dm_vals: list[float] = []
    auc5dm_vals: list[float] = []
    auc10dm_vals: list[float] = []
    pose1_vals: list[float] = []
    pose3_vals: list[float] = []
    pose5_vals: list[float] = []
    pose10_vals: list[float] = []
    fovx_vals: list[float] = []
    fovy_vals: list[float] = []
    fov_vals: list[float] = []
    inl1_vals: list[float] = []
    inl2_vals: list[float] = []
    inl5_vals: list[float] = []
    inl10_vals: list[float] = []
    cov5_vals: list[float] = []
    depth_scale_rel_vals: list[float] = []
    depth_scale_tau101_vals: list[float] = []
    depth_scale_tau103_vals: list[float] = []
    depth_scale_tau110_vals: list[float] = []
    depth_scale_shift_rel_vals: list[float] = []
    depth_scale_shift_tau101_vals: list[float] = []
    depth_scale_shift_tau103_vals: list[float] = []
    depth_scale_shift_tau110_vals: list[float] = []
    depth_umeyama_rel_vals: list[float] = []
    depth_umeyama_tau101_vals: list[float] = []
    depth_umeyama_tau103_vals: list[float] = []
    depth_umeyama_tau110_vals: list[float] = []
    n_present = 0

    for sid in scene_ids:
        sm = per_scene.get(sid)
        if isinstance(sm, dict) is False:
            continue
        n_present += 1
        a1, a5, a10 = _extract_points_auc(sm, unit)
        a1dm, a5dm, a10dm = _extract_points_auc(sm, "dm", exact=True)
        if isinstance(a1, (int, float)):
            auc1_vals.append(float(a1))
        if isinstance(a5, (int, float)):
            auc5_vals.append(float(a5))
        if isinstance(a10, (int, float)):
            auc10_vals.append(float(a10))
        if isinstance(a1dm, (int, float)):
            auc1dm_vals.append(float(a1dm))
        if isinstance(a5dm, (int, float)):
            auc5dm_vals.append(float(a5dm))
        if isinstance(a10dm, (int, float)):
            auc10dm_vals.append(float(a10dm))

        for key, vals in (
            ("extrinsics/auc@01(%)", pose1_vals),
            ("extrinsics/auc@03(%)", pose3_vals),
            ("extrinsics/auc@05(%)", pose5_vals),
            ("extrinsics/auc@10(%)", pose10_vals),
            ("fovx_error_mean(deg)", fovx_vals),
            ("fovy_error_mean(deg)", fovy_vals),
            ("fov_error_mean(deg)", fov_vals),
            ("gt_inl1", inl1_vals),
            ("gt_inl2", inl2_vals),
            ("gt_inl5", inl5_vals),
            ("gt_inl10", inl10_vals),
            ("gt_cov_inl5", cov5_vals),
            ("depth_scale_rel", depth_scale_rel_vals),
            ("depth_scale_tau101", depth_scale_tau101_vals),
            ("depth_scale_tau103", depth_scale_tau103_vals),
            ("depth_scale_tau110", depth_scale_tau110_vals),
            ("depth_scale_shift_rel", depth_scale_shift_rel_vals),
            ("depth_scale_shift_tau101", depth_scale_shift_tau101_vals),
            ("depth_scale_shift_tau103", depth_scale_shift_tau103_vals),
            ("depth_scale_shift_tau110", depth_scale_shift_tau110_vals),
            ("depth_umeyama_rel", depth_umeyama_rel_vals),
            ("depth_umeyama_tau101", depth_umeyama_tau101_vals),
            ("depth_umeyama_tau103", depth_umeyama_tau103_vals),
            ("depth_umeyama_tau110", depth_umeyama_tau110_vals),
        ):
            v = sm.get(key)
            if isinstance(v, (int, float)):
                vals.append(float(v))

    return {
        "n_present": n_present,
        "auc1": _mean_or_none(auc1_vals),
        "auc5": _mean_or_none(auc5_vals),
        "auc10": _mean_or_none(auc10_vals),
        "auc1dm": _mean_or_none(auc1dm_vals),
        "auc5dm": _mean_or_none(auc5dm_vals),
        "auc10dm": _mean_or_none(auc10dm_vals),
        "pose_auc1": _mean_or_none(pose1_vals),
        "pose_auc3": _mean_or_none(pose3_vals),
        "pose_auc5": _mean_or_none(pose5_vals),
        "pose_auc10": _mean_or_none(pose10_vals),
        "fovx": _mean_or_none(fovx_vals),
        "fovy": _mean_or_none(fovy_vals),
        "fov": _mean_or_none(fov_vals),
        "inl1": _mean_or_none(inl1_vals),
        "inl2": _mean_or_none(inl2_vals),
        "inl5": _mean_or_none(inl5_vals),
        "inl10": _mean_or_none(inl10_vals),
        "cov5": _mean_or_none(cov5_vals),
        "depth_scale_rel": _mean_or_none(depth_scale_rel_vals),
        "depth_scale_tau101": _mean_or_none(depth_scale_tau101_vals),
        "depth_scale_tau103": _mean_or_none(depth_scale_tau103_vals),
        "depth_scale_tau110": _mean_or_none(depth_scale_tau110_vals),
        "depth_scale_shift_rel": _mean_or_none(depth_scale_shift_rel_vals),
        "depth_scale_shift_tau101": _mean_or_none(depth_scale_shift_tau101_vals),
        "depth_scale_shift_tau103": _mean_or_none(depth_scale_shift_tau103_vals),
        "depth_scale_shift_tau110": _mean_or_none(depth_scale_shift_tau110_vals),
        "depth_umeyama_rel": _mean_or_none(depth_umeyama_rel_vals),
        "depth_umeyama_tau101": _mean_or_none(depth_umeyama_tau101_vals),
        "depth_umeyama_tau103": _mean_or_none(depth_umeyama_tau103_vals),
        "depth_umeyama_tau110": _mean_or_none(depth_umeyama_tau110_vals),
    }


def _extract_per_sequence_auc10_from_json(json_path: Path) -> tuple[list[str], dict[str, float | None]]:
    payload = _read_json(json_path)
    per_scene = payload.get("per_scene", {})
    unit = payload.get("unit")
    if isinstance(per_scene, dict) is False:
        return [], {}

    ordered_scene_ids: list[str] = []
    auc10_by_scene: dict[str, float | None] = {}
    for sid, sm in per_scene.items():
        if isinstance(sid, str) is False or isinstance(sm, dict) is False:
            continue
        ordered_scene_ids.append(sid)
        _a1, _a5, a10 = _extract_points_auc(sm, unit)
        auc10_by_scene[sid] = float(a10) if isinstance(a10, (int, float)) else None
    return ordered_scene_ids, auc10_by_scene


def _best_by_dataset(
    rows: list[str],
    datasets: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    metric_key: str,
    mode: str,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for ds in datasets:
        vals = []
        for row in rows:
            if _is_gt_row(row):
                continue
            v = records.get((row, ds), {}).get(metric_key)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        if len(vals) == 0:
            out[ds] = None
            continue
        if mode == "max":
            out[ds] = max(vals)
        elif mode == "min":
            out[ds] = min(vals)
        else:
            raise ValueError(f"unknown mode: {mode}")
    return out


def _range_for_metric(
    rows: list[str],
    datasets: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    metric_key: str,
) -> tuple[float, float]:
    vals = []
    for row in rows:
        for ds in datasets:
            v = records.get((row, ds), {}).get(metric_key)
            if isinstance(v, (int, float)):
                vals.append(float(v))
    if len(vals) == 0:
        return 0.0, 1.0
    return min(vals), max(vals)


def _metric_table_summary_by_row(
    row: str,
    datasets: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    keys: list[tuple[str, str]],
) -> dict[str, float] | None:
    out: dict[str, float] = {}
    for key, _label in keys:
        vals: list[float] = []
        for ds in datasets:
            rec = records.get((row, ds))
            if rec is None:
                return None
            v = rec.get(key)
            if isinstance(v, (int, float)) is False:
                return None
            vals.append(float(v))
        out[key] = _mean_or_none(vals)
    return out


def _render_metric_table(
    lines: list[str],
    title: str,
    subtitle: str,
    rows: list[str],
    datasets: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    keys: list[tuple[str, str]],
    ndigits: int,
    mode: str,
    heat_key: str | None = None,
    allow_partial_missing: bool = False,
    extra_html_before_table: str | None = None,
    sortable: bool = False,
    summary_datasets: list[str] | None = None,
    summary_label: str = "avg",
):
    bests = {}
    for key, _label in keys:
        bests[key] = _best_by_dataset(rows, datasets, records, key, mode=mode)

    heat_min, heat_max = (0.0, 1.0)
    if heat_key is not None:
        heat_min, heat_max = _range_for_metric(rows, datasets, records, heat_key)

    lines.append("<section class=\"card\">")
    lines.append(f"<h3 style=\"margin:0 0 8px\">{html.escape(title)}</h3>")
    lines.append(f"<p class=\"sub\">{subtitle}</p>")
    if extra_html_before_table:
        lines.append(extra_html_before_table)
    table_idx = sum(1 for line in lines if "tbl-sortable" in line)
    table_id = f"tblsort_{table_idx}"
    default_metric_key = heat_key if isinstance(heat_key, str) and any(k == heat_key for k, _ in keys) else keys[-1][0]
    if sortable:
        lines.append("<div class=\"sortbar\">")
        lines.append(f"<span class=\"sortbar-label\">Sort metric:</span>")
        for key, label in keys:
            active_cls = " metric-btn-active" if key == default_metric_key else ""
            lines.append(
                f"<button type=\"button\" class=\"metric-btn{active_cls}\" "
                f"data-sort-table=\"{html.escape(table_id)}\" data-sort-metric=\"{html.escape(key)}\">"
                f"{html.escape(label)}</button>"
            )
        lines.append(
            f"<button type=\"button\" class=\"metric-btn\" data-sort-table=\"{html.escape(table_id)}\" "
            f"data-sort-reset=\"1\">reset</button>"
        )
        lines.append("</div>")
    lines.append("<div class=\"table-wrap\">")
    table_cls = "tbl tbl-sortable" if sortable else "tbl"
    lines.append(f"<table class=\"{table_cls}\" id=\"{html.escape(table_id)}\" data-default-metric=\"{html.escape(default_metric_key)}\">")
    lines.append("<thead><tr>")
    lines.append("<th data-sort-kind=\"method\">method</th>")
    if summary_datasets:
        lines.append(
            f"<th data-sort-kind=\"summary\">{html.escape(summary_label)}</th>"
        )
    for ds in datasets:
        sort_attr = f' data-sort-kind="dataset" data-sort-dataset="{html.escape(ds)}"' if sortable else ""
        lines.append(f"<th{sort_attr}>{html.escape(_display_dataset(ds))}</th>")
    lines.append("</tr></thead><tbody>")

    for row_idx, row in enumerate(rows):
        lines.append(f"<tr data-row-index=\"{row_idx}\"{_row_filter_attrs(row)}>")
        lines.append(f"<td>{_row_label_html(row)}</td>")
        if summary_datasets:
            summary_vals = _metric_table_summary_by_row(row, summary_datasets, records, keys)
            if summary_vals is None:
                lines.append("<td class=\"metric-summary\">X</td>")
            else:
                parts = []
                attrs = []
                for key, _label in keys:
                    v = summary_vals.get(key)
                    txt = _fmt(v, ndigits) if isinstance(v, (int, float)) else MISSING_CELL
                    parts.append((key, txt))
                    if isinstance(v, (int, float)):
                        attrs.append(f'data-sort-{html.escape(key)}="{float(v):.12g}"')
                    attrs.append(f'data-disp-{html.escape(key)}="{html.escape(txt)}"')
                disp = next((txt for key, txt in parts if key == default_metric_key), parts[-1][1])
                attr_txt = " ".join(attrs)
                lines.append(f"<td class=\"metric-summary\" {attr_txt}>{disp}</td>")
        for ds in datasets:
            rec = records.get((row, ds))
            if rec is None:
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            vals = []
            for key, _ in keys:
                v = rec.get(key)
                if isinstance(v, (int, float)):
                    vals.append(v)
                else:
                    vals.append(None)
            if allow_partial_missing is False and any(v is None for v in vals):
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            if allow_partial_missing and all(v is None for v in vals):
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue

            bg = ""
            if heat_key is not None:
                hv = rec.get(heat_key)
                if isinstance(hv, (int, float)):
                    if abs(heat_max - heat_min) <= 1e-9:
                        t = 1.0
                    else:
                        t = (float(hv) - float(heat_min)) / float(heat_max - heat_min)
                    if mode == "min":
                        t = 1.0 - t
                    bg = f" style=\"background:{_color_for(t)}\""

            parts = []
            sort_attrs = []
            for (key, _), v in zip(keys, vals):
                if v is None:
                    parts.append(MISSING_CELL)
                else:
                    parts.append(_fmt_best(v, bests[key][ds], ndigits))
                    sort_attrs.append(f'data-sort-{html.escape(key)}="{float(v):.12g}"')
            cell = "<span class=\"sep\">/</span>".join(parts)
            cell = _fmt_with_scene_count(cell, rec)
            cell = _maybe_dim_gt_cell(row, cell)
            attr_txt = ""
            if sortable and len(sort_attrs) > 0:
                attr_txt = " " + " ".join(sort_attrs)
            lines.append(f"<td{bg}{attr_txt}>{cell}</td>")
        lines.append("</tr>")

    lines.append("</tbody></table>")
    lines.append("</div>")
    lines.append("</section>")


def _render_depth_quality_table(
    lines: list[str],
    rows: list[str],
    datasets: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    ndigits: int,
):
    mode_specs = [
        ("depth_scale", "s"),
        ("depth_scale_shift", "ss"),
        ("depth_umeyama", "u"),
    ]
    metric_specs = [
        ("rel", "min"),
        ("tau101", "max"),
        ("tau103", "max"),
        ("tau110", "max"),
    ]
    bests: dict[str, dict[str, Any]] = {}
    for prefix, _label in mode_specs:
        for metric_name, mode in metric_specs:
            key = f"{prefix}_{metric_name}"
            bests[key] = _best_by_dataset(rows, datasets, records, key, mode=mode)

    heat_key = "depth_scale_tau103"
    heat_min, heat_max = _range_for_metric(rows, datasets, records, heat_key)

    lines.append("<section class=\"card\">")
    lines.append("<h3 style=\"margin:0 0 8px\">Depth Quality</h3>")
    lines.append(
        "<p class=\"sub\">"
        "Scene-level depth quality using three alignment modes. "
        "<code>s</code> = single scene scale, "
        "<code>ss</code> = scene scale + shift, "
        "<code>u</code> = the usual Umeyama point alignment used by the geometry eval. "
        "Each group is <code>rel%/t1.01%/t1.03%/t1.10%</code>. "
        "Background color is scaled by <code>s:t1.03</code>."
        "</p>"
    )
    lines.append("<div class=\"table-wrap\">")
    lines.append("<table class=\"tbl\">")
    lines.append("<thead><tr><th>method</th>")
    for ds in datasets:
        lines.append(f"<th>{html.escape(_display_dataset(ds))}</th>")
    lines.append("</tr></thead><tbody>")

    for row in rows:
        lines.append(f"<tr{_row_filter_attrs(row)}>")
        lines.append(f"<td>{_row_label_html(row)}</td>")
        for ds in datasets:
            rec = records.get((row, ds))
            if rec is None:
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            has_any = False
            for prefix, _label in mode_specs:
                if isinstance(rec.get(f"{prefix}_rel"), (int, float)):
                    has_any = True
                    break
            if has_any is False:
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue

            bg = ""
            hv = rec.get(heat_key)
            if isinstance(hv, (int, float)):
                if abs(heat_max - heat_min) <= 1e-9:
                    t = 1.0
                else:
                    t = (float(hv) - float(heat_min)) / float(heat_max - heat_min)
                bg = f" style=\"background:{_color_for(t)}\""

            group_parts = []
            for prefix, short_label in mode_specs:
                vals = []
                for metric_name, _mode in metric_specs:
                    key = f"{prefix}_{metric_name}"
                    v = rec.get(key)
                    if isinstance(v, (int, float)):
                        vals.append(_fmt_best(v, bests[key][ds], ndigits))
                    else:
                        vals.append(MISSING_CELL)
                group_parts.append(
                    f"<code>{html.escape(short_label)}</code>: "
                    + "<span class=\"sep\">/</span>".join(vals)
                )
            cell = " <span class=\"sep\">|</span> ".join(group_parts)
            cell = _fmt_with_scene_count(cell, rec)
            cell = _maybe_dim_gt_cell(row, cell)
            lines.append(f"<td{bg}>{cell}</td>")
        lines.append("</tr>")

    lines.append("</tbody></table>")
    lines.append("</div>")
    lines.append("</section>")


def _render_per_sequence_auc10_section(
    lines: list[str],
    rows: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    datasets: list[str],
    ndigits: int,
) -> None:
    target_datasets = [ds for ds in datasets if any((row, ds) in records for row in rows)]
    if len(target_datasets) == 0:
        return

    json_cache: dict[Path, tuple[list[str], dict[str, float | None]]] = {}

    def _load_json_payload(json_path: Path) -> tuple[list[str], dict[str, float | None]]:
        resolved = json_path.resolve()
        cached = json_cache.get(resolved)
        if cached is not None:
            return cached
        payload = _extract_per_sequence_auc10_from_json(resolved)
        json_cache[resolved] = payload
        return payload

    lines.append("<section class=\"card\">")
    lines.append("<h3 style=\"margin:0 0 8px\">Geometry (AUC@10cm) per Sequence</h3>")
    lines.append(
        "<p class=\"sub\">"
        "The first metric column is the dataset average for complete rows only. "
        "Remaining columns are sequence ordinals in source-JSON order. "
        "Hover a column header to see the scene id. "
        "Cells show <code>AUC@10cm</code> only, without <code>[NN]</code> prefixes."
        "</p>"
    )

    for ds in target_datasets:
        max_scene_count = 0
        for row in rows:
            rec = records.get((row, ds))
            if rec is None:
                continue
            sc = rec.get("scene_count")
            if isinstance(sc, (int, float)):
                max_scene_count = max(max_scene_count, int(sc))
        if max_scene_count <= 0:
            continue

        scene_ids: list[str] = []
        for row in rows:
            rec = records.get((row, ds))
            if rec is None:
                continue
            sc = rec.get("scene_count")
            json_path = rec.get("json_path")
            if not isinstance(sc, (int, float)) or int(sc) != max_scene_count or isinstance(json_path, Path) is False:
                continue
            scene_ids, _vals = _load_json_payload(json_path)
            if len(scene_ids) > 0:
                break
        if len(scene_ids) == 0:
            continue

        row_values: dict[str, dict[str, float | None]] = {}
        avg_by_row: dict[str, float | None] = {}
        all_vals: list[float] = []
        best_by_scene: dict[str, float | None] = {}
        best_avg: float | None = None
        for row in rows:
            rec = records.get((row, ds))
            vals: dict[str, float | None] = {}
            if rec is not None:
                json_path = rec.get("json_path")
                if isinstance(json_path, Path):
                    _ordered, vals = _load_json_payload(json_path)
            row_values[row] = vals
            full_vals: list[float] = []
            for sid in scene_ids:
                v = vals.get(sid)
                if isinstance(v, (int, float)):
                    full_vals.append(float(v))
                    all_vals.append(float(v))
                    if _is_gt_row(row) is False:
                        prev = best_by_scene.get(sid)
                        best_by_scene[sid] = float(v) if prev is None else max(prev, float(v))
            row_avg = _mean_or_none(full_vals) if len(full_vals) == len(scene_ids) else None
            avg_by_row[row] = row_avg
            if isinstance(row_avg, (int, float)) and _is_gt_row(row) is False:
                best_avg = row_avg if best_avg is None else max(best_avg, float(row_avg))

        if len(all_vals) == 0:
            continue
        vmin = min(all_vals)
        vmax = max(all_vals)

        lines.append(
            f"<h4 style=\"margin:14px 0 8px\">{html.escape(_display_dataset(ds))} "
            f"<span style=\"color:var(--muted);font-weight:600\">({len(scene_ids)} seq)</span></h4>"
        )
        lines.append("<div class=\"table-wrap\"><table class=\"tbl tbl-seq\">")
        lines.append("<thead><tr><th>method</th><th>avg</th>")
        for idx, sid in enumerate(scene_ids):
            lines.append(f"<th title=\"{html.escape(sid)}\">{idx:02d}</th>")
        lines.append("</tr></thead><tbody>")

        for row in rows:
            lines.append(f"<tr{_row_filter_attrs(row)}>")
            lines.append(f"<td>{_row_label_html(row)}</td>")
            row_avg = avg_by_row.get(row)
            if isinstance(row_avg, (int, float)):
                if abs(vmax - vmin) <= 1e-9:
                    t = 1.0
                else:
                    t = (float(row_avg) - vmin) / (vmax - vmin)
                cell = _fmt_best(row_avg, best_avg, ndigits)
                cell = _maybe_dim_gt_cell(row, cell)
                lines.append(f"<td style=\"background:{_color_for(t)}\">{cell}</td>")
            else:
                lines.append(f"<td>{MISSING_CELL}</td>")
            vals = row_values.get(row, {})
            for sid in scene_ids:
                v = vals.get(sid)
                if not isinstance(v, (int, float)):
                    lines.append(f"<td>{MISSING_CELL}</td>")
                    continue
                if abs(vmax - vmin) <= 1e-9:
                    t = 1.0
                else:
                    t = (float(v) - vmin) / (vmax - vmin)
                cell = _fmt_best(v, best_by_scene.get(sid), ndigits)
                cell = _maybe_dim_gt_cell(row, cell)
                lines.append(f"<td style=\"background:{_color_for(t)}\">{cell}</td>")
            lines.append("</tr>")

        lines.append("</tbody></table></div>")

    lines.append("</section>")


def _render_overlap_geometry_sections(
    lines: list[str],
    rows: list[str],
    datasets: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    ndigits: int,
    overlap_coverage: dict[str, dict[str, Any]] | None = None,
):
    coverage = overlap_coverage or {}
    for metric_key, metric_label, metric_short in OVERLAP_THRESHOLD_REPORT_SPECS:
        extra_html = None
        if metric_key == "auc10" and len(coverage) > 0:
            coverage_lines = []
            coverage_lines.append(
                "<p class=\"sub\" style=\"margin-top:-4px\">"
                "Dataset GT overlap coverage under the current overlap policy: "
                "<code>valid</code> is <code>% of eval pixels</code>, while "
                "<code>all/1/2+/2/3/4/4+</code> are <code>% of valid GT pixels</code>."
                "</p>"
            )
            coverage_lines.append("<div class=\"table-wrap table-wrap-compact\">")
            coverage_lines.append("<table class=\"tbl tbl-overlap-coverage\">")
            coverage_lines.append(
                "<thead><tr>"
                "<th>dataset</th><th>valid</th><th>all</th><th>1</th><th>2+</th><th>2</th><th>3</th><th>4</th><th>4+</th>"
                "</tr></thead><tbody>"
            )
            for ds in datasets:
                rec = coverage.get(ds)
                cells = []
                for key in ("valid", "all", "1", "2+", "2", "3", "4", "4+"):
                    value = rec.get(key) if rec is not None else None
                    txt = _fmt(value, ndigits)
                    if isinstance(value, (int, float)):
                        bg = _color_for(float(value) / 100.0)
                        cells.append(f"<td style=\"background:{bg}\">{txt}</td>")
                    else:
                        cells.append(f"<td>{txt}</td>")
                coverage_lines.append(
                    "<tr>"
                    f"<td>{html.escape(_display_dataset(ds))}</td>"
                    + "".join(cells)
                    +
                    "</tr>"
                )
            coverage_lines.append("</tbody></table></div>")
            extra_html = "".join(coverage_lines)
        _render_metric_table(
            lines,
            title=f"Geometry by GT Overlap ({metric_label})",
            subtitle=(
                "Cell format: <code>all/nodlt/dlt/1/2+/2/3/4+/dlt_ratio</code>. "
                f"Each cell reports <code>{html.escape(metric_label)}</code>. "
                "<code>nodlt/dlt</code> uses the evaluated method's own dense DLT support mask when available; "
                "methods without native DLT support show <code>X</code> there. "
                "<code>dlt_ratio</code> is the average per-scene <code>% of eval pixels</code> covered by that DLT mask. "
                "The remaining bins are split by GT overlap count. "
                "Background color is scaled by the <code>nodlt</code> column."
            ),
            rows=rows,
            datasets=datasets,
            records=records,
            keys=[
                (metric_key, "all"),
                (f"overlap_nodlt_{metric_key}", "nodlt"),
                (f"overlap_dlt_{metric_key}", "dlt"),
                (f"overlap_1_{metric_key}", "1"),
                (f"overlap_2p_{metric_key}", "2+"),
                (f"overlap_2_{metric_key}", "2"),
                (f"overlap_3_{metric_key}", "3"),
                (f"overlap_4p_{metric_key}", "4+"),
                ("overlap_dlt_ratio", "dlt_ratio"),
            ],
            ndigits=ndigits,
            mode="max",
            heat_key=f"overlap_nodlt_{metric_key}",
            allow_partial_missing=True,
            extra_html_before_table=extra_html,
        )


def _parse_pairwise_logs(pairwise_logs_arg: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not pairwise_logs_arg:
        return out
    for entry in _split_csv(pairwise_logs_arg):
        if "=" not in entry:
            raise ValueError(f"invalid --pairwise_logs entry: {entry}")
        method, path_str = entry.split("=", 1)
        p = Path(path_str)
        if p.is_file() is False:
            raise FileNotFoundError(f"pairwise log not found: {p}")
        out[method.strip()] = p
    return out


def _collect_pairwise_losses(
    pairwise_logs: dict[str, Path],
    datasets: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for method, path in sorted(pairwise_logs.items()):
        with path.open("r", encoding="utf-8") as f:
            line = f.readline().strip()
        if not line:
            raise RuntimeError(f"empty pairwise log: {path}")
        payload = json.loads(line)
        for ds in datasets:
            prefix = f"PrecomputedDataset::test_epoch0_{ds}_"
            out[(method, ds)] = {
                "loss": payload.get(prefix + "loss_avg"),
                "regr1": payload.get(prefix + "Regr3D_pts3d_1_avg"),
                "regr2": payload.get(prefix + "Regr3D_pts3d_2_avg"),
                "match": payload.get(prefix + "MatchingLoss_avg"),
                "path": path,
            }
    return out


def _render_pairwise_loss_table(
    lines: list[str],
    datasets: list[str],
    pair_loss: dict[tuple[str, str], dict[str, Any]],
    ndigits: int,
):
    methods = sorted({m for (m, _ds) in pair_loss.keys()})
    if len(methods) == 0:
        return

    best_loss = {}
    best_regr1 = {}
    best_regr2 = {}
    best_match = {}
    for ds in datasets:
        vals_loss = []
        vals_r1 = []
        vals_r2 = []
        vals_m = []
        for m in methods:
            if _is_gt_row(m):
                continue
            rec = pair_loss.get((m, ds), {})
            for vals, key in ((vals_loss, "loss"), (vals_r1, "regr1"), (vals_r2, "regr2"), (vals_m, "match")):
                v = rec.get(key)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
        best_loss[ds] = min(vals_loss) if vals_loss else None
        best_regr1[ds] = min(vals_r1) if vals_r1 else None
        best_regr2[ds] = min(vals_r2) if vals_r2 else None
        best_match[ds] = min(vals_m) if vals_m else None

    lines.append("<section class=\"group group-pair\">")
    lines.append("<h2>Pairwise Training Loss</h2>")
    lines.append("<p class=\"sub\">Cell format: <code>loss/regr1/regr2/match</code> from provided train log JSON files.</p>")
    lines.append("<section class=\"card\">")
    lines.append("<div class=\"table-wrap\"><table class=\"tbl tbl-pairwise\">")
    lines.append("<thead><tr><th>method</th>")
    for ds in datasets:
        lines.append(f"<th>{html.escape(_display_dataset(ds))}</th>")
    lines.append("</tr></thead><tbody>")

    for method in methods:
        lines.append(f"<tr{_row_filter_attrs(method)}>")
        lines.append(f"<td>{_row_label_html(method)}</td>")
        for ds in datasets:
            rec = pair_loss.get((method, ds))
            if rec is None:
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            loss = rec.get("loss")
            r1 = rec.get("regr1")
            r2 = rec.get("regr2")
            m = rec.get("match")
            if not all(isinstance(x, (int, float)) for x in (loss, r1, r2, m)):
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            txt = (
                f"{_fmt_best(loss, best_loss[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(r1, best_regr1[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(r2, best_regr2[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(m, best_match[ds], ndigits)}"
            )
            txt = _fmt_with_scene_count(txt, rec)
            txt = _maybe_dim_gt_cell(method, txt)
            lines.append(f"<td>{txt}</td>")
        lines.append("</tr>")

    lines.append("</tbody></table></div>")
    lines.append("</section>")
    lines.append("</section>")


def _render_pairwise_eval_tables(
    lines: list[str],
    datasets: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    pairwise_rows: list[str],
    ndigits: int,
):
    if len(pairwise_rows) == 0:
        lines.append("<section class=\"group group-pair\">")
        lines.append("<h2>Pairwise Eval</h2>")
        lines.append(
            "<p class=\"sub\">No valid pairwise-eval rows available after filtering "
            "(MASt3R-family + iter_01 + non-overlap with GGPT JSONs).</p>"
        )
        lines.append("</section>")
        return

    rows = pairwise_rows

    best_auc1 = _best_by_dataset(rows, datasets, records, "auc1", mode="max")
    best_auc5 = _best_by_dataset(rows, datasets, records, "auc5", mode="max")
    best_auc10 = _best_by_dataset(rows, datasets, records, "auc10", mode="max")
    if ENABLE_DM_GEOMETRY_REPORT:
        best_auc1dm = _best_by_dataset(rows, datasets, records, "auc1dm", mode="max")
        best_auc5dm = _best_by_dataset(rows, datasets, records, "auc5dm", mode="max")
        best_auc10dm = _best_by_dataset(rows, datasets, records, "auc10dm", mode="max")

    best_pose1 = _best_by_dataset(rows, datasets, records, "pose_auc1", mode="max")
    best_pose3 = _best_by_dataset(rows, datasets, records, "pose_auc3", mode="max")
    best_pose5 = _best_by_dataset(rows, datasets, records, "pose_auc5", mode="max")
    best_pose10 = _best_by_dataset(rows, datasets, records, "pose_auc10", mode="max")

    best_inl1 = _best_by_dataset(rows, datasets, records, "inl1", mode="max")
    best_inl2 = _best_by_dataset(rows, datasets, records, "inl2", mode="max")
    best_inl5 = _best_by_dataset(rows, datasets, records, "inl5", mode="max")
    best_inl10 = _best_by_dataset(rows, datasets, records, "inl10", mode="max")
    best_cov5 = _best_by_dataset(rows, datasets, records, "cov5", mode="max")

    lines.append("<section class=\"group group-pair\">")
    lines.append("<h2>Pairwise Eval</h2>")
    lines.append("<p class=\"sub\">Built from <code>--pairwise_eval_sources</code> (target is dedicated iter_01 pairwise-style runs).</p>")

    lines.append("<section class=\"card\">")
    lines.append(f"<h3 style=\"margin:0 0 8px\">{html.escape(GEOMETRY_TITLE)}</h3>")
    lines.append(f"<p class=\"sub\">{PAIRWISE_GEOMETRY_SUBTITLE}</p>")
    lines.append("<div class=\"table-wrap\"><table class=\"tbl tbl-pairwise\">")
    lines.append("<thead><tr><th>method</th>")
    for ds in datasets:
        lines.append(f"<th>{html.escape(_display_dataset(ds))}</th>")
    lines.append("</tr></thead><tbody>")
    for row in rows:
        lines.append(f"<tr{_row_filter_attrs(row)}>")
        lines.append(f"<td>{_row_label_html(row)}</td>")
        for ds in datasets:
            rec = records.get((row, ds))
            if rec is None:
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            a1 = rec.get("auc1")
            a5 = rec.get("auc5")
            a10 = rec.get("auc10")
            if ENABLE_DM_GEOMETRY_REPORT:
                a1dm = rec.get("auc1dm")
                a5dm = rec.get("auc5dm")
                a10dm = rec.get("auc10dm")
                vals = [a1, a5, a10, a1dm, a5dm, a10dm]
            else:
                vals = [a1, a5, a10]
            if not any(isinstance(v, (int, float)) for v in vals):
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            parts = []
            best_pairs = [
                (a1, best_auc1[ds]),
                (a5, best_auc5[ds]),
                (a10, best_auc10[ds]),
            ]
            if ENABLE_DM_GEOMETRY_REPORT:
                best_pairs.extend([
                    (a1dm, best_auc1dm[ds]),
                    (a5dm, best_auc5dm[ds]),
                    (a10dm, best_auc10dm[ds]),
                ])
            for v, best in best_pairs:
                if isinstance(v, (int, float)):
                    parts.append(_fmt_best(v, best, ndigits))
                else:
                    parts.append(MISSING_CELL)
            txt = "<span class=\"sep\">/</span>".join(parts)
            txt = _fmt_with_scene_count(txt, rec)
            txt = _maybe_dim_gt_cell(row, txt)
            lines.append(f"<td>{txt}</td>")
        lines.append("</tr>")
    lines.append("</tbody></table></div>")
    lines.append("</section>")

    _render_depth_quality_table(
        lines=lines,
        rows=rows,
        datasets=datasets,
        records=records,
        ndigits=ndigits,
    )

    lines.append("<section class=\"card\">")
    lines.append("<h3 style=\"margin:0 0 8px\">Camera Pose (AUC@1/3/5/10)</h3>")
    lines.append("<p class=\"sub\">Cell format: <code>pose_auc1/pose_auc3/pose_auc5/pose_auc10</code>.</p>")
    lines.append("<div class=\"table-wrap\"><table class=\"tbl tbl-pairwise\">")
    lines.append("<thead><tr><th>method</th>")
    for ds in datasets:
        lines.append(f"<th>{html.escape(_display_dataset(ds))}</th>")
    lines.append("</tr></thead><tbody>")
    for row in rows:
        lines.append(f"<tr{_row_filter_attrs(row)}>")
        lines.append(f"<td>{_row_label_html(row)}</td>")
        for ds in datasets:
            rec = records.get((row, ds))
            if rec is None:
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            p1 = rec.get("pose_auc1")
            p3 = rec.get("pose_auc3")
            p5 = rec.get("pose_auc5")
            p10 = rec.get("pose_auc10")
            if not isinstance(p1, (int, float)) or not isinstance(p3, (int, float)) or not isinstance(p5, (int, float)) or not isinstance(p10, (int, float)):
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            txt = (
                f"{_fmt_best(p1, best_pose1[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(p3, best_pose3[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(p5, best_pose5[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(p10, best_pose10[ds], ndigits)}"
            )
            txt = _fmt_with_scene_count(txt, rec)
            txt = _maybe_dim_gt_cell(row, txt)
            lines.append(f"<td>{txt}</td>")
        lines.append("</tr>")
    lines.append("</tbody></table></div>")
    lines.append("</section>")

    lines.append("<section class=\"card\">")
    lines.append("<h3 style=\"margin:0 0 8px\">Matching (inl1/2/5/10/cov5)</h3>")
    lines.append("<p class=\"sub\">Cell format: <code>inl1/inl2/inl5/inl10/cov5</code>.</p>")
    lines.append("<div class=\"table-wrap\"><table class=\"tbl tbl-pairwise\">")
    lines.append("<thead><tr><th>method</th>")
    for ds in datasets:
        lines.append(f"<th>{html.escape(_display_dataset(ds))}</th>")
    lines.append("</tr></thead><tbody>")
    for row in rows:
        lines.append(f"<tr{_row_filter_attrs(row)}>")
        lines.append(f"<td>{_row_label_html(row)}</td>")
        for ds in datasets:
            rec = records.get((row, ds))
            if rec is None:
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            i1 = rec.get("inl1")
            i2 = rec.get("inl2")
            i5 = rec.get("inl5")
            i10 = rec.get("inl10")
            c5 = rec.get("cov5")
            if not isinstance(i1, (int, float)) or not isinstance(i2, (int, float)) or not isinstance(i5, (int, float)) or not isinstance(i10, (int, float)) or not isinstance(c5, (int, float)):
                lines.append(f"<td>{MISSING_CELL}</td>")
                continue
            txt = (
                f"{_fmt_best(i1, best_inl1[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(i2, best_inl2[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(i5, best_inl5[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(i10, best_inl10[ds], ndigits)}<span class=\"sep\">/</span>"
                f"{_fmt_best(c5, best_cov5[ds], ndigits)}"
            )
            txt = _maybe_dim_gt_cell(row, txt)
            lines.append(f"<td>{txt}</td>")
        lines.append("</tr>")
    lines.append("</tbody></table></div>")
    lines.append("</section>")
    lines.append("</section>")


def _render_artifacts_table(
    lines: list[str],
    out_path: Path,
    artifacts: dict[tuple[str, str, str], dict[str, Any]],
):
    if len(artifacts) == 0:
        return

    lines.append("<section class=\"group group-art\">")
    lines.append("<h2>Run Artifacts</h2>")
    lines.append("<p class=\"sub\">Direct links to run dirs, GGPT JSON files, and rerun <code>.rrd</code> files (if any).</p>")
    lines.append("<section class=\"card\">")
    lines.append("<div class=\"table-wrap\"><table class=\"tbl tbl-artifacts\">")
    lines.append("<thead><tr><th>method</th><th>dataset</th><th>run_dir</th><th>json</th><th>log</th><th>rerun</th></tr></thead><tbody>")

    def _is_rrd_scan_skip_dir(name: str) -> bool:
        # Eval roots may contain large method/cache payloads next to the actual
        # report artifacts. RRD discovery is only for links in the HTML table, so
        # skip cache-like directories instead of recursively walking millions of
        # non-report files.
        return name in {"__pycache__", ".git", "cache"} or name.endswith("_cache")

    def _find_rrd_files(run_dir: Path) -> list[Path]:
        rrd_paths: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(run_dir):
            dirnames[:] = [d for d in dirnames if not _is_rrd_scan_skip_dir(d)]
            root = Path(dirpath)
            for filename in filenames:
                if filename.endswith(".rrd"):
                    rrd_paths.append(root / filename)
        return sorted(rrd_paths)

    rrd_cache: dict[str, list[Path]] = {}
    rows = sorted(
        artifacts.values(),
        key=lambda x: (_sort_row_label(str(x["row"])), str(x["dataset"]), str(x["run_dir"])),
    )
    for item in rows:
        row = item["row"]
        ds = item["dataset"]
        run_dir = item["run_dir"]
        json_paths = sorted(item["json_paths"])  # oldest->newest path order not critical

        run_rel = _safe_rel(out_path.parent, run_dir)
        run_cell = f"<a href=\"{html.escape(run_rel)}\">open</a>"

        json_links = []
        for i, p in enumerate(json_paths[:3], start=1):
            rel = _safe_rel(out_path.parent, p)
            label = "json" if len(json_paths) == 1 else f"json{i}"
            json_links.append(f"<a href=\"{html.escape(rel)}\">{label}</a>")
        if len(json_paths) > 3:
            json_links.append(f"+{len(json_paths)-3} more")
        json_cell = " ".join(json_links) if json_links else MISSING_CELL

        log_path = run_dir / "log.txt"
        if log_path.is_file():
            log_rel = _safe_rel(out_path.parent, log_path)
            log_cell = f"<a href=\"{html.escape(log_rel)}\">open</a>"
        else:
            log_cell = MISSING_CELL

        run_key = str(run_dir.resolve())
        if run_key not in rrd_cache:
            rrd_cache[run_key] = _find_rrd_files(run_dir)
        rrd_paths_all = rrd_cache[run_key]
        merged_ds = None
        merged_name = f"merged_{ds}.rrd"
        for p in rrd_paths_all:
            if p.name == merged_name:
                merged_ds = p
                break
        if merged_ds is not None:
            rel = _safe_rel(out_path.parent, merged_ds)
            rrd_cell = f"<a href=\"{html.escape(rel)}\" download>merged</a>"
            lines.append(
                f"<tr{_row_filter_attrs(row)}>"
                f"<td>{_row_label_html(row)}</td>"
                f"<td>{html.escape(_display_dataset(ds))}</td>"
                f"<td>{run_cell}</td>"
                f"<td>{json_cell}</td>"
                f"<td>{log_cell}</td>"
                f"<td>{rrd_cell}</td>"
                "</tr>"
            )
            continue

        merged_global = None
        for p in rrd_paths_all:
            if p.name == "merged.rrd":
                merged_global = p
                break
        if merged_global is not None:
            rel = _safe_rel(out_path.parent, merged_global)
            rrd_cell = f"<a href=\"{html.escape(rel)}\" download>merged</a>"
            lines.append(
                f"<tr{_row_filter_attrs(row)}>"
                f"<td>{_row_label_html(row)}</td>"
                f"<td>{html.escape(_display_dataset(ds))}</td>"
                f"<td>{run_cell}</td>"
                f"<td>{json_cell}</td>"
                f"<td>{log_cell}</td>"
                f"<td>{rrd_cell}</td>"
                "</tr>"
            )
            continue

        rrd_paths = [p for p in rrd_paths_all if _rrd_matches_dataset(p, ds)]
        if len(rrd_paths) == 0:
            rrd_paths = rrd_paths_all
        if len(rrd_paths) == 0:
            rrd_cell = MISSING_CELL
        else:
            merged_path = None
            for p in rrd_paths:
                if p.name == "merged.rrd":
                    merged_path = p
                    break

            if merged_path is not None:
                rel = _safe_rel(out_path.parent, merged_path)
                rrd_cell = f"<a href=\"{html.escape(rel)}\" download>merged</a>"
            else:
                rrd_cell = MISSING_CELL

        lines.append(
            f"<tr{_row_filter_attrs(row)}>"
            f"<td>{_row_label_html(row)}</td>"
            f"<td>{html.escape(_display_dataset(ds))}</td>"
            f"<td>{run_cell}</td>"
            f"<td>{json_cell}</td>"
            f"<td>{log_cell}</td>"
            f"<td>{rrd_cell}</td>"
            "</tr>"
        )

    lines.append("</tbody></table></div>")
    lines.append("</section>")
    lines.append("</section>")


def _render_dataset_subset_section(
    lines: list[str],
    out_path: Path,
    records: dict[tuple[str, str], dict[str, Any]],
    report_rows: list[str],
    dataset: str,
    labels_json: Path | None,
    methods_extra: list[str],
    ndigits: int,
):
    if labels_json is None:
        return
    if labels_json.is_file() is False:
        raise FileNotFoundError(f"subset labels not found: {labels_json}")

    subset_columns = _load_subset_columns(labels_json, dataset=dataset)
    label_overrides = _label_overrides_for_dataset(dataset)
    subset_cols: list[str] = []
    subset_ids_by_col: dict[str, list[str]] = {}
    for lid, disp, ids in subset_columns:
        disp_final = label_overrides.get(lid, disp)
        col = f"{disp_final} ({len(ids)})"
        subset_cols.append(col)
        subset_ids_by_col[col] = ids

    available_rows = sorted({r for (r, ds) in records.keys() if ds == dataset}, key=_sort_row_label)
    subset_rows = _resolve_methods_extra(
        methods_extra=methods_extra,
        available_rows=available_rows,
        default_method_order=report_rows,
    )

    subset_records: dict[tuple[str, str], dict[str, Any]] = {}
    row_json_paths: dict[str, Path] = {}
    row_present_counts: dict[str, dict[str, int]] = {}

    for row in subset_rows:
        rec = records.get((row, dataset))
        if rec is None:
            continue
        json_path = rec.get("json_path")
        if isinstance(json_path, Path) is False:
            continue
        row_json_paths[row] = json_path
        row_present_counts[row] = {}
        for col in subset_cols:
            m = _compute_subset_metrics_from_json(json_path, subset_ids_by_col[col])
            subset_records[(row, col)] = m
            n_present = m.get("n_present")
            if isinstance(n_present, int):
                row_present_counts[row][col] = n_present

    lines.append("<section class=\"group group-eth3d\">")
    lines.append(f"<h2>{html.escape(_dataset_subset_title(dataset))}</h2>")
    lines.append(
        "<p class=\"sub\">"
        f"Dataset: <code>{html.escape(dataset)}</code> | "
        f"Labels: <code>{html.escape(str(labels_json))}</code>. "
        "Metrics are averaged over subset scene IDs using per-scene GGPT JSON dumps."
        "</p>"
    )

    if len(methods_extra) > 0:
        lines.append("<p class=\"sub\">Extra requested methods: " + ", ".join(f"<code>{html.escape(x)}</code>" for x in methods_extra) + "</p>")

    _render_metric_table(
        lines,
        title=GEOMETRY_TITLE,
        subtitle=GEOMETRY_SUBTITLE,
        rows=subset_rows,
        datasets=subset_cols,
        records=subset_records,
        keys=GEOMETRY_KEYS,
        ndigits=ndigits,
        mode="max",
        heat_key="auc10",
        allow_partial_missing=True,
    )

    _render_depth_quality_table(
        lines=lines,
        rows=subset_rows,
        datasets=subset_cols,
        records=subset_records,
        ndigits=ndigits,
    )

    _render_metric_table(
        lines,
        title="Camera Pose (AUC@1/3/5/10)",
        subtitle="Cell format: <code>pose_auc1/pose_auc3/pose_auc5/pose_auc10</code>.",
        rows=subset_rows,
        datasets=subset_cols,
        records=subset_records,
        keys=[("pose_auc1", "p1"), ("pose_auc3", "p3"), ("pose_auc5", "p5"), ("pose_auc10", "p10")],
        ndigits=ndigits,
        mode="max",
        heat_key="pose_auc10",
    )

    _render_metric_table(
        lines,
        title="Matching (inl1/2/5/10/cov5)",
        subtitle="Cell format: <code>inl1/inl2/inl5/inl10/cov5</code>. Background color is scaled by inl5.",
        rows=subset_rows,
        datasets=subset_cols,
        records=subset_records,
        keys=[("inl1", "inl1"), ("inl2", "inl2"), ("inl5", "inl5"), ("inl10", "inl10"), ("cov5", "cov5")],
        ndigits=ndigits,
        mode="max",
        heat_key="inl5",
    )

    lines.append("<section class=\"card\">")
    lines.append("<h3 style=\"margin:0 0 8px\">Subset Source JSONs</h3>")
    lines.append("<p class=\"sub\">Row-level JSON used for subset aggregation and matched scene counts (<code>present/target</code>).</p>")
    lines.append("<div class=\"table-wrap\"><table class=\"tbl tbl-artifacts\">")
    lines.append("<thead><tr><th>row</th><th>source_json</th>")
    for col in subset_cols:
        lines.append(f"<th>{html.escape(col)}</th>")
    lines.append("</tr></thead><tbody>")
    for row in subset_rows:
        jp = row_json_paths.get(row)
        if jp is None:
            src_cell = MISSING_CELL
            cells = [MISSING_CELL for _ in subset_cols]
        else:
            rel = _safe_rel(out_path.parent, jp)
            src_cell = f"<a href=\"{html.escape(rel)}\">json</a>"
            counts = row_present_counts.get(row, {})
            cells = []
            for col in subset_cols:
                cells.append(f"{counts.get(col, 0)}/{len(subset_ids_by_col[col])}")

        lines.append(f"<tr{_row_filter_attrs(row)}>")
        lines.append(f"<td>{_row_label_html(row)}</td>")
        lines.append(f"<td>{src_cell}</td>")
        for c in cells:
            lines.append(f"<td>{html.escape(c)}</td>")
        lines.append("</tr>")
    lines.append("</tbody></table></div>")
    lines.append("</section>")

    lines.append("</section>")


def _parse_ckpt_curve_row(row: str) -> tuple[str | None, str | None, int | None]:
    base = row.split(":", 1)[0]

    if "__ckpt" in base:
        method, suffix = base.split("__", 1)
        m = re.fullmatch(r"ckpt0*([0-9]+)", suffix)
        if m is not None:
            return method, "ckpt", int(m.group(1))

    if base.endswith("__last"):
        return base[: -len("__last")], "last", None

    if base.endswith("__orig"):
        return base[: -len("__orig")], "orig", None

    return None, None, None


def _infer_method_max_ckpt_from_logs(method: str) -> int | None:
    logs_root = Path("logs/mast3r")
    if logs_root.is_dir() is False:
        return None

    def _max_epoch_in_log(d: Path) -> int | None:
        p = d / "log.txt"
        if p.is_file() is False:
            return None
        max_epoch: int | None = None
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if len(line) == 0:
                    continue
                if line[0] != "{":
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict) is False:
                    continue
                epoch = obj.get("epoch")
                if isinstance(epoch, (int, float)) is False:
                    continue
                e = int(epoch)
                if max_epoch is None or e > max_epoch:
                    max_epoch = e
        return max_epoch

    def _max_ckpt_in_dir(d: Path) -> int | None:
        steps: list[int] = []
        for p in d.glob("checkpoint-*.pth"):
            m = re.fullmatch(r"checkpoint-0*([0-9]+)\.pth", p.name)
            if m is None:
                continue
            steps.append(int(m.group(1)))
        if len(steps) == 0:
            return _max_epoch_in_log(d)
        return max(steps)

    exact = logs_root / method
    if exact.is_dir():
        max_ckpt = _max_ckpt_in_dir(exact)
        if max_ckpt is not None:
            return max_ckpt

    m = re.fullmatch(r"([A-Za-z]+\d+)\.(\d+)", method)
    if m is None:
        return None
    tag = m.group(1)
    run_id = m.group(2)

    candidates: list[tuple[Path, int]] = []
    for d in logs_root.glob(f"{tag}*.{run_id}"):
        if d.is_dir() is False:
            continue
        max_ckpt = _max_ckpt_in_dir(d)
        if max_ckpt is None:
            continue
        candidates.append((d, max_ckpt))

    if len(candidates) == 0:
        return None
    if len(candidates) > 1:
        names = ", ".join(sorted(str(p) for p, _ in candidates))
        raise AssertionError(f"Ambiguous training dirs for {method}: {names}")
    return candidates[0][1]


def _metric_name_for_curve(metric_key: str) -> str:
    if metric_key == "auc10":
        return "AUC@10"
    if metric_key == "auc5":
        return "AUC@5"
    if metric_key == "auc1":
        return "AUC@1"
    if metric_key == "pose_auc10":
        return "Pose AUC@10"
    if metric_key == "inl5":
        return "inl5"
    return metric_key


def _render_ckpt_curve_section(
    lines: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    datasets: list[str],
    methods: list[str],
    metric_key: str,
):
    if len(methods) == 0 or len(datasets) == 0:
        return

    available_rows = sorted({r for (r, _ds) in records.keys()}, key=_sort_row_label)
    method_set = set(methods)
    methods_no_base = [m for m in methods if m != "mast3r_base"]

    method_step_hint: dict[str, int] = {}
    method_has_last: dict[str, bool] = {m: False for m in methods_no_base}
    for row in available_rows:
        method, kind, step = _parse_ckpt_curve_row(row)
        if method is None or kind is None:
            continue
        if method not in method_set:
            continue
        if kind == "ckpt" and step is not None:
            prev = method_step_hint.get(method)
            if prev is None or step > prev:
                method_step_hint[method] = int(step)
            continue
        if kind == "last":
            method_has_last[method] = True

    for method in methods_no_base:
        if method in method_step_hint:
            continue
        if method_has_last.get(method) is False:
            continue
        inferred = _infer_method_max_ckpt_from_logs(method)
        assert inferred is not None, (
            f"Cannot place checkpoint-curve point for {method}__last: "
            "no method-specific ckpt rows and no resolvable training step "
            "from logs/mast3r (checkpoint files or log.txt epochs)."
        )
        method_step_hint[method] = int(inferred)

    colors = [
        "#2563eb",
        "#dc2626",
        "#059669",
        "#7c3aed",
        "#ea580c",
        "#0891b2",
    ]
    color_by_method = {m: colors[i % len(colors)] for i, m in enumerate(methods)}

    lines.append("<section class=\"group group-ggpt\">")
    lines.append("<h2>Checkpoint Curves</h2>")
    lines.append(
        "<p class=\"sub\">"
        f"Metric: <code>{html.escape(_metric_name_for_curve(metric_key))}</code>. "
        "x-axis is raw checkpoint number. "
        "Point labels are metric values. "
        "Dashed line is original MASt3R baseline when available."
        "</p>"
    )

    for ds in datasets:
        by_method_steps: dict[str, list[tuple[int, float]]] = {}
        by_method_last: dict[str, float] = {}
        baseline = None

        for row in available_rows:
            rec = records.get((row, ds))
            if rec is None:
                continue
            v = rec.get(metric_key)
            if isinstance(v, (int, float)) is False:
                continue
            method, kind, step = _parse_ckpt_curve_row(row)
            if method is None or kind is None or method not in method_set:
                continue

            val = float(v)
            if kind == "ckpt" and step is not None:
                if method not in by_method_steps:
                    by_method_steps[method] = []
                by_method_steps[method].append((int(step), val))
            elif kind == "last":
                by_method_last[method] = val
            elif kind == "orig" and method == "mast3r_base":
                baseline = val

        series: dict[str, list[tuple[float, float]]] = {}
        all_vals: list[float] = []
        all_x: list[float] = []
        for method in methods_no_base:
            pts: list[tuple[float, float]] = []
            steps = sorted(by_method_steps.get(method, []), key=lambda x: x[0])
            if len(steps) > 0:
                for s, y in steps:
                    pts.append((float(s), float(y)))
            elif method in by_method_last:
                step_hint = method_step_hint.get(method)
                assert step_hint is not None, (
                    f"Missing step hint for {method}__last in checkpoint curves. "
                    "Provide method-specific ckpt rows or checkpoint files."
                )
                pts.append((float(step_hint), float(by_method_last[method])))
            if len(pts) > 0:
                series[method] = pts
                all_vals.extend([y for _x, y in pts])
                all_x.extend([x for x, _y in pts])

        if baseline is not None:
            all_vals.append(float(baseline))

        lines.append("<section class=\"card\">")
        lines.append(f"<h3 style=\"margin:0 0 8px\">{html.escape(_display_dataset(ds))}</h3>")
        if len(all_vals) == 0:
            lines.append(f"<p class=\"sub\">{MISSING_CELL}</p>")
            lines.append("</section>")
            continue

        y_min = min(all_vals)
        y_max = max(all_vals)
        if abs(y_max - y_min) < 1e-9:
            y_min -= 1.0
            y_max += 1.0
        y_pad = 0.08 * (y_max - y_min)
        y0 = y_min - y_pad
        y1 = y_max + y_pad

        x_min = min(all_x)
        x_max = max(all_x)
        if abs(x_max - x_min) < 1e-9:
            x_min -= 1.0
            x_max += 1.0
        x_pad = 0.04 * (x_max - x_min)
        x0 = x_min - x_pad
        x1 = x_max + x_pad

        W = 760.0
        H = 240.0
        left = 56.0
        right = 16.0
        top = 16.0
        bottom = 34.0
        pw = W - left - right
        ph = H - top - bottom

        def sx(x: float) -> float:
            t = (x - x0) / (x1 - x0)
            t = max(0.0, min(1.0, t))
            return left + pw * t

        def sy(y: float) -> float:
            t = (y - y0) / (y1 - y0)
            t = max(0.0, min(1.0, t))
            return top + ph * (1.0 - t)

        def _fmt_x_tick(x: float) -> str:
            if abs(x - round(x)) < 1e-6:
                return str(int(round(x)))
            return f"{x:.1f}"

        lines.append("<div class=\"table-wrap\">")
        lines.append(
            f"<svg width=\"{int(W)}\" height=\"{int(H)}\" viewBox=\"0 0 {int(W)} {int(H)}\" "
            f"role=\"img\" aria-label=\"checkpoint curve {html.escape(_display_dataset(ds))}\">"
        )
        lines.append(f"<rect x=\"{left}\" y=\"{top}\" width=\"{pw}\" height=\"{ph}\" fill=\"#ffffff\" stroke=\"#dbe5f1\"/>")

        x_ticks = sorted({round(x, 6) for x in all_x})
        if len(x_ticks) > 8:
            idxs = [round(i * (len(x_ticks) - 1) / 7.0) for i in range(8)]
            x_ticks = [x_ticks[int(i)] for i in sorted(set(idxs))]
        for xv in x_ticks:
            x = sx(float(xv))
            lines.append(f"<line x1=\"{x:.1f}\" y1=\"{top}\" x2=\"{x:.1f}\" y2=\"{top+ph}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>")
            lines.append(
                f"<text x=\"{x:.1f}\" y=\"{top+ph+16:.1f}\" text-anchor=\"middle\" font-size=\"11\" fill=\"#475569\">"
                f"{html.escape(_fmt_x_tick(float(xv)))}</text>"
            )

        for frac in [0.0, 0.5, 1.0]:
            y = top + ph * (1.0 - frac)
            yy = y0 + (y1 - y0) * frac
            lines.append(f"<line x1=\"{left}\" y1=\"{y:.1f}\" x2=\"{left+pw}\" y2=\"{y:.1f}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>")
            lines.append(f"<text x=\"{left-6:.1f}\" y=\"{y+4:.1f}\" text-anchor=\"end\" font-size=\"11\" fill=\"#475569\">{yy:.1f}</text>")

        if baseline is not None:
            yb = sy(float(baseline))
            lines.append(f"<line x1=\"{left}\" y1=\"{yb:.1f}\" x2=\"{left+pw}\" y2=\"{yb:.1f}\" stroke=\"#111827\" stroke-width=\"1.5\" stroke-dasharray=\"6 4\"/>")
            lines.append(
                f"<text x=\"{left+pw-4:.1f}\" y=\"{yb-4:.1f}\" text-anchor=\"end\" font-size=\"11\" fill=\"#111827\">"
                f"mast3r_base {float(baseline):.1f}</text>"
            )

        legend_y = top + 14
        legend_x = left + 10
        for method in methods_no_base:
            pts = series.get(method)
            if pts is None:
                continue
            color = color_by_method[method]
            if len(pts) >= 2:
                poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
                lines.append(f"<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"2.5\" points=\"{poly}\"/>")
            for x, y in pts:
                px = sx(x)
                py = sy(y)
                lines.append(f"<circle cx=\"{px:.1f}\" cy=\"{py:.1f}\" r=\"3.6\" fill=\"{color}\"/>")
                lines.append(
                    f"<text x=\"{px:.1f}\" y=\"{py-6:.1f}\" text-anchor=\"middle\" font-size=\"10\" fill=\"{color}\">"
                    f"{y:.1f}</text>"
                )

            lines.append(f"<line x1=\"{legend_x:.1f}\" y1=\"{legend_y:.1f}\" x2=\"{legend_x+16:.1f}\" y2=\"{legend_y:.1f}\" stroke=\"{color}\" stroke-width=\"2.5\"/>")
            lines.append(f"<text x=\"{legend_x+22:.1f}\" y=\"{legend_y+4:.1f}\" font-size=\"12\" fill=\"#0f172a\">{html.escape(method)}</text>")
            legend_y += 16

        lines.append("</svg>")
        lines.append("</div>")
        lines.append("</section>")

    lines.append("</section>")


def build_report(
    out_path: Path,
    title: str,
    protocol: str,
    source_roots: list[Path],
    pairwise_eval_source_roots: list[Path],
    datasets: list[str],
    pairwise_logs: dict[str, Path],
    collapse_iter: bool,
    ggpt_ndigits: int,
    pair_ndigits: int,
    eth3d_subset_labels_json: Path | None,
    eth3d_subset_dataset: str,
    eth3d_subset_methods_extra: list[str],
    tandt_subset_labels_json: Path | None,
    tandt_subset_dataset: str,
    tandt_subset_methods_extra: list[str],
    ckpt_curve_methods: list[str],
    ckpt_curve_datasets: list[str],
    ckpt_curve_metric: str,
    row_include_patterns: list[str] | None = None,
    row_exclude_patterns: list[str] | None = None,
    row_rename_map: dict[str, str] | None = None,
    row_order: list[str] | None = None,
    include_source_notes: bool = True,
    sortable_metric_tables: bool = False,
    metric_summary_datasets: list[str] | None = None,
    metric_summary_label: str = "avg",
    per_sequence_datasets: list[str] | None = None,
):
    records_raw, artifacts_raw, source_notes = _collect_records(source_roots, datasets, collapse_iter=collapse_iter)
    records, artifacts, partial_dropped = _filter_partial_records_by_dataset_scene_count(records_raw, artifacts_raw)
    records, artifacts = _filter_records_by_row_patterns(records, artifacts, row_include_patterns, row_exclude_patterns)
    records, artifacts = _rename_rows(records, artifacts, row_rename_map)
    overlap_coverage = _load_precomputed_overlap_coverage()
    pairwise_records_raw, _pairwise_artifacts_unused, pairwise_source_notes = _collect_records(
        pairwise_eval_source_roots,
        datasets,
        collapse_iter=collapse_iter,
    )
    pairwise_overlap_same_json = []
    pairwise_overlap_keys: set[tuple[str, str]] = set()
    for key, prec in pairwise_records_raw.items():
        grec = records.get(key)
        if grec is None:
            continue
        p_g = grec.get("json_path")
        p_p = prec.get("json_path")
        if isinstance(p_g, Path) is False or isinstance(p_p, Path) is False:
            continue
        if p_g.resolve() == p_p.resolve():
            pairwise_overlap_same_json.append((key[0], key[1], str(p_g)))
            pairwise_overlap_keys.add(key)
    pairwise_records = {}
    for key, rec in _filter_pairwise_records(pairwise_records_raw).items():
        if key in pairwise_overlap_keys:
            continue
        pairwise_records[key] = rec
    pairwise_records, _pairwise_artifacts_filtered_unused, pairwise_partial_dropped = _filter_partial_records_by_dataset_scene_count(
        pairwise_records,
        {},
    )
    pairwise_records, _pairwise_artifacts_unused2 = _filter_records_by_row_patterns(
        pairwise_records,
        {},
        row_include_patterns,
        row_exclude_patterns,
    )
    pairwise_records, _pairwise_artifacts_unused3 = _rename_rows(pairwise_records, {}, row_rename_map)
    rows = _sorted_rows({k[0] for k in records.keys()}, row_order)
    if len(rows) == 0:
        raise RuntimeError("No GGPT JSON records found in provided sources.")
    pairwise_rows = _sorted_rows({k[0] for k in pairwise_records.keys()}, row_order)
    method_filter_rows = _sorted_rows(set(rows).union(pairwise_rows), row_order)

    missing = 0
    for row in rows:
        for ds in datasets:
            rec = records.get((row, ds))
            if rec is None:
                missing += 1

    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = []
    lines.append("<!doctype html>")
    lines.append("<html lang=\"en\"><head>")
    lines.append("<meta charset=\"utf-8\">")
    lines.append("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">")
    lines.append(f"<title>{html.escape(title)}</title>")
    lines.append("<style>")
    lines.append(":root{--bg:#f8fafc;--card:#ffffff;--text:#0f172a;--muted:#475569;--line:#dbe5f1;--head:#eef4fb;}")
    lines.append("*{box-sizing:border-box}")
    lines.append("body{margin:0;background:var(--bg);color:var(--text);font-family:\"IBM Plex Sans\",\"Segoe UI\",sans-serif}")
    lines.append(".wrap{width:100%;max-width:calc(100vw - 24px);margin:24px auto;padding:0 12px;overflow-x:hidden}")
    lines.append("h1{margin:0 0 8px;font-size:24px}")
    lines.append(".sub{margin:0 0 10px;color:var(--muted);font-size:13px}")
    lines.append(".group{margin:0 0 20px;padding:12px;border:1px solid var(--line);border-radius:12px}")
    lines.append(".group h2{margin:0 0 10px;font-size:19px}")
    lines.append(".group-ggpt{background:#eef6ff;border-color:#c8ddf3}")
    lines.append(".group-ggpt>h2{color:#155e95}")
    lines.append(".group-pair{background:#eefaf2;border-color:#c8e8d0}")
    lines.append(".group-pair>h2{color:#166534}")
    lines.append(".group-art{background:#f7f1ff;border-color:#dccdf7}")
    lines.append(".group-art>h2{color:#6b21a8}")
    lines.append(".group-eth3d{background:#fff8eb;border-color:#f2d7a7}")
    lines.append(".group-eth3d>h2{color:#92400e}")
    lines.append(".card{display:inline-block;width:auto;max-width:100%;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 14px 10px;margin:0 0 18px;box-shadow:0 2px 8px rgba(15,23,42,.04);overflow:hidden;vertical-align:top}")
    lines.append(".table-wrap{max-width:100%;overflow-x:auto;overflow-y:hidden;padding-bottom:2px}")
    lines.append(".table-wrap-compact{display:inline-block;max-width:100%;overflow-x:auto;overflow-y:hidden;padding-bottom:2px}")
    lines.append(".tbl{border-collapse:collapse;table-layout:fixed;width:max-content;min-width:100%}")
    lines.append(".tbl th,.tbl td{border:1px solid var(--line);padding:8px 10px;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:left}")
    lines.append(".nseq{display:inline-block;min-width:34px;color:#334155;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}")
    lines.append(".tbl-pairwise th,.tbl-pairwise td{white-space:normal;overflow:visible;text-overflow:clip;word-break:keep-all}")
    lines.append(".tbl th{background:var(--head);font-weight:700;text-align:center}")
    lines.append(".tbl tbody td:first-child,.tbl thead tr:first-child th:first-child{text-align:left;font-weight:600;background:#f8fbff;min-width:520px;max-width:980px;white-space:normal;overflow:visible;text-overflow:clip;overflow-wrap:anywhere;word-break:break-word}")
    lines.append(".tbl-seq{table-layout:auto;width:max-content;min-width:100%}")
    lines.append(".tbl-seq th,.tbl-seq td{text-align:center;font-size:12px;padding:4px 6px}")
    lines.append(".tbl-seq th:not(:first-child),.tbl-seq td:not(:first-child){min-width:54px;max-width:54px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}")
    lines.append(".tbl-seq thead th{overflow:visible;text-overflow:clip}")
    lines.append(".tbl-overlap-coverage{table-layout:auto;width:auto;min-width:0}")
    lines.append(".tbl-overlap-coverage th,.tbl-overlap-coverage td{overflow:visible;text-overflow:clip}")
    lines.append(".tbl-overlap-coverage thead tr:first-child th:first-child,.tbl-overlap-coverage tbody td:first-child{min-width:110px;max-width:180px;text-align:left}")
    lines.append(".tbl-overlap-coverage th:not(:first-child),.tbl-overlap-coverage td:not(:first-child){min-width:56px;text-align:center}")
    lines.append(".tbl-artifacts{table-layout:auto;width:100%;min-width:0}")
    lines.append(".tbl-artifacts th,.tbl-artifacts td{white-space:normal;overflow:visible;text-overflow:clip;overflow-wrap:anywhere;word-break:break-word}")
    lines.append(".sortbar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 0 10px}")
    lines.append(".sortbar-label{font-size:12px;color:var(--muted);font-weight:700}")
    lines.append(".metric-btn{appearance:none;border:1px solid var(--line);background:#fff;padding:4px 8px;border-radius:999px;font-size:12px;color:#334155;cursor:pointer}")
    lines.append(".metric-btn:hover{background:#f8fafc}")
    lines.append(".metric-btn-active{background:#e0f2fe;border-color:#7dd3fc;color:#075985;font-weight:700}")
    lines.append(".method-filter-toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin:0 0 10px}")
    lines.append(".method-filter-actions{display:flex;flex-wrap:wrap;gap:6px;align-items:center}")
    lines.append(".method-filter-status{font-size:12px;color:var(--muted);font-weight:700}")
    lines.append(".method-filter-grid{display:grid;grid-template-columns:minmax(0,1fr);gap:6px 0}")
    lines.append(".method-filter-item{display:grid;grid-template-columns:auto minmax(0,1fr);align-items:start;column-gap:8px;font-size:13px;padding:2px 0;min-width:0}")
    lines.append(".method-filter-item input{margin:0;align-self:start}")
    lines.append(".method-filter-item span{min-width:0;white-space:normal;overflow-wrap:anywhere;word-break:break-word;line-height:1.25}")
    lines.append(".method-filter-hidden{display:none!important}")
    lines.append(".tbl-sortable th[data-sort-kind]{cursor:pointer;user-select:none;position:relative}")
    lines.append(".tbl-sortable th.sort-asc::after{content:\" ↑\";color:#475569;font-weight:700}")
    lines.append(".tbl-sortable th.sort-desc::after{content:\" ↓\";color:#475569;font-weight:700}")
    lines.append(".metric-summary{text-align:center;font-weight:700;background:#fbfdff}")
    lines.append(".row-gt{color:#94a3b8;font-weight:500}")
    lines.append(".row-our{color:#166534;font-weight:800}")
    lines.append(".row-post{color:#be185d;font-weight:700}")
    lines.append(".row-dlt{color:#0284c7;font-weight:700}")
    lines.append(".row-init{color:#7c6f47;font-weight:700}")
    lines.append(".cell-gt{color:#94a3b8}")
    lines.append(".cell-gt .best{text-decoration:none;color:inherit;font-weight:inherit}")
    lines.append(".best{text-decoration:underline;text-underline-offset:2px;text-decoration-thickness:2px}")
    lines.append(".sep{color:#64748b;padding:0 2px}")
    lines.append("code{background:#f1f5f9;padding:1px 4px;border-radius:4px}")
    lines.append("</style>")
    lines.append("</head><body><div class=\"wrap\">")

    lines.append(f"<h1>{html.escape(title)}</h1>")
    lines.append(
        f"<p class=\"sub\">Generated: <code>{html.escape(now)}</code> | "
        f"Protocol: <code>{html.escape(protocol)}</code> | "
        f"Rows: <code>{len(rows)}</code> | Datasets: <code>{len(datasets)}</code> | "
        f"Missing cells: <code>{missing}/{len(rows)*len(datasets)}</code></p>"
    )
    if len(pairwise_overlap_same_json) > 0:
        lines.append(
            "<p class=\"sub\">"
            f"Dropped {len(pairwise_overlap_same_json)} pairwise row(s) that reused GGPT JSON files. "
            "Pairwise tables never reuse GGPT JSONs."
            "</p>"
        )
    if len(partial_dropped) > 0:
        lines.append(
            "<p class=\"sub\">"
            f"Dropped {len(partial_dropped)} partial GGPT row(s) whose "
            f"<code>[NN]</code> scene count was below the dataset maximum available in the provided sources. "
            "Main tables hide partial rows by policy."
            "</p>"
        )
    if len(pairwise_partial_dropped) > 0:
        lines.append(
            "<p class=\"sub\">"
            f"Dropped {len(pairwise_partial_dropped)} partial pairwise row(s) whose "
            f"<code>[NN]</code> scene count was below the dataset maximum available in the provided sources."
            "</p>"
        )

    _render_method_filter_panel(lines, method_filter_rows)

    lines.append("<section class=\"group group-ggpt\">")
    lines.append("<h2>GGPT Eval</h2>")
    lines.append("<p class=\"sub\">Rows are methods/variants discovered from GGPT JSON files. Cells are prefixed by <code>[NN]</code> = number of scenes aggregated for that row/dataset.</p>")

    _render_metric_table(
        lines,
        title=GEOMETRY_TITLE,
        subtitle=GEOMETRY_SUBTITLE,
        rows=rows,
        datasets=datasets,
        records=records,
        keys=GEOMETRY_KEYS,
        ndigits=ggpt_ndigits,
        mode="max",
        heat_key="auc10",
        allow_partial_missing=True,
        sortable=sortable_metric_tables,
        summary_datasets=metric_summary_datasets,
        summary_label=metric_summary_label,
    )
    if per_sequence_datasets:
        _render_per_sequence_auc10_section(
            lines=lines,
            rows=rows,
            records=records,
            datasets=[ds for ds in per_sequence_datasets if ds in datasets],
            ndigits=ggpt_ndigits,
        )
    _render_metric_table(
        lines,
        title="Eval Points Used (avg count)",
        subtitle=(
            "Average number of points actually used for geometry evaluation after the final shared eval-mask "
            "protocol and any model-provided eval-mask intersection. This should match across methods for a "
            "correct shared-protocol comparison."
        ),
        rows=rows,
        datasets=datasets,
        records=records,
        keys=[("eval_points_used", "pts")],
        ndigits=1,
        mode="max",
        heat_key=None,
        allow_partial_missing=True,
        sortable=sortable_metric_tables,
        summary_datasets=metric_summary_datasets,
        summary_label=metric_summary_label,
    )
    _render_overlap_geometry_sections(
        lines=lines,
        rows=rows,
        datasets=datasets,
        records=records,
        ndigits=ggpt_ndigits,
        overlap_coverage=overlap_coverage,
    )

    _render_depth_quality_table(
        lines=lines,
        rows=rows,
        datasets=datasets,
        records=records,
        ndigits=ggpt_ndigits,
    )

    _render_metric_table(
        lines,
        title="Camera Pose (AUC@1/3/5/10)",
        subtitle="Cell format: <code>pose_auc1/pose_auc3/pose_auc5/pose_auc10</code>.",
        rows=rows,
        datasets=datasets,
        records=records,
        keys=[("pose_auc1", "p1"), ("pose_auc3", "p3"), ("pose_auc5", "p5"), ("pose_auc10", "p10")],
        ndigits=ggpt_ndigits,
        mode="max",
        heat_key="pose_auc10",
        sortable=sortable_metric_tables,
        summary_datasets=metric_summary_datasets,
        summary_label=metric_summary_label,
    )

    _render_metric_table(
        lines,
        title="FOV Error (x/y/mean, deg)",
        subtitle="Cell format: <code>fovx/fovy/fovmean</code>. Lower is better.",
        rows=rows,
        datasets=datasets,
        records=records,
        keys=[("fovx", "fovx"), ("fovy", "fovy"), ("fov", "fov")],
        ndigits=4,
        mode="min",
        heat_key="fov",
        sortable=sortable_metric_tables,
        summary_datasets=metric_summary_datasets,
        summary_label=metric_summary_label,
    )

    _render_metric_table(
        lines,
        title="Matching (inl1/2/5/10/cov5)",
        subtitle="Cell format: <code>inl1/inl2/inl5/inl10/cov5</code>. Background color is scaled by inl5.",
        rows=rows,
        datasets=datasets,
        records=records,
        keys=[("inl1", "inl1"), ("inl2", "inl2"), ("inl5", "inl5"), ("inl10", "inl10"), ("cov5", "cov5")],
        ndigits=ggpt_ndigits,
        mode="max",
        heat_key="inl5",
        sortable=sortable_metric_tables,
        summary_datasets=metric_summary_datasets,
        summary_label=metric_summary_label,
    )
    lines.append("</section>")

    if len(ckpt_curve_methods) > 0:
        curve_datasets = ckpt_curve_datasets if len(ckpt_curve_datasets) > 0 else datasets
        _render_ckpt_curve_section(
            lines=lines,
            records=records,
            datasets=curve_datasets,
            methods=ckpt_curve_methods,
            metric_key=ckpt_curve_metric,
        )

    pair_loss = _collect_pairwise_losses(pairwise_logs, datasets) if pairwise_logs else {}
    _render_pairwise_eval_tables(
        lines=lines,
        datasets=datasets,
        records=pairwise_records,
        pairwise_rows=pairwise_rows,
        ndigits=ggpt_ndigits,
    )
    _render_pairwise_loss_table(lines, datasets, pair_loss, ndigits=pair_ndigits)

    _render_artifacts_table(lines, out_path, artifacts)
    _render_dataset_subset_section(
        lines=lines,
        out_path=out_path,
        records=records,
        report_rows=rows,
        dataset=eth3d_subset_dataset,
        labels_json=eth3d_subset_labels_json,
        methods_extra=eth3d_subset_methods_extra,
        ndigits=ggpt_ndigits,
    )
    _render_dataset_subset_section(
        lines=lines,
        out_path=out_path,
        records=records,
        report_rows=rows,
        dataset=tandt_subset_dataset,
        labels_json=tandt_subset_labels_json,
        methods_extra=tandt_subset_methods_extra,
        ndigits=ggpt_ndigits,
    )

    if include_source_notes:
        lines.append("<section class=\"group group-ggpt\">")
        lines.append("<h2>Source Notes</h2>")
        lines.append("<p class=\"sub\">Sources: " + " ; ".join(f"<code>{html.escape(x)}</code>" for x in source_notes) + "</p>")
        lines.append(
            "<p class=\"sub\">Pairwise eval sources: "
            + " ; ".join(f"<code>{html.escape(x)}</code>" for x in pairwise_source_notes)
            + "</p>"
        )
        lines.append("</section>")

    if sortable_metric_tables:
        lines.append(
            """<script>
(function(){
  function getOriginalIndex(row){
    var v = parseInt(row.getAttribute('data-row-index') || '0', 10);
    return Number.isFinite(v) ? v : 0;
  }
  function setActiveMetric(table, metric){
    table.dataset.activeMetric = metric;
    var id = table.id;
    document.querySelectorAll('.metric-btn[data-sort-table=\"' + id + '\"][data-sort-metric]').forEach(function(btn){
      btn.classList.toggle('metric-btn-active', btn.getAttribute('data-sort-metric') === metric);
    });
    table.querySelectorAll('td.metric-summary').forEach(function(td){
      var disp = td.getAttribute('data-disp-' + metric);
      if (disp !== null) {
        td.textContent = disp;
      }
    });
  }
  function resetTable(table){
    var tbody = table.tBodies[0];
    if (!tbody) return;
    Array.prototype.slice.call(tbody.querySelectorAll('tr[data-row-index]'))
      .sort(function(a, b){ return getOriginalIndex(a) - getOriginalIndex(b); })
      .forEach(function(row){ tbody.appendChild(row); });
    table.querySelectorAll('th.sort-asc, th.sort-desc').forEach(function(th){
      th.classList.remove('sort-asc', 'sort-desc');
    });
    delete table.dataset.sortedColIndex;
    delete table.dataset.sortedDir;
  }
  function sortTable(table, header, dir){
    var tbody = table.tBodies[0];
    if (!tbody || !header) return;
    var kind = header.getAttribute('data-sort-kind') || 'dataset';
    var metric = table.dataset.activeMetric || table.dataset.defaultMetric || '';
    var colIndex = header.cellIndex;
    var rows = Array.prototype.slice.call(tbody.querySelectorAll('tr[data-row-index]'));
    rows.sort(function(a, b){
      if (kind === 'method') {
        var ta = (a.cells[0] ? a.cells[0].textContent : '').trim().toLowerCase();
        var tb = (b.cells[0] ? b.cells[0].textContent : '').trim().toLowerCase();
        if (ta < tb) return dir === 'asc' ? -1 : 1;
        if (ta > tb) return dir === 'asc' ? 1 : -1;
        return getOriginalIndex(a) - getOriginalIndex(b);
      }
      var ca = a.cells[colIndex];
      var cb = b.cells[colIndex];
      var sa = ca ? ca.getAttribute('data-sort-' + metric) : null;
      var sb = cb ? cb.getAttribute('data-sort-' + metric) : null;
      var va = sa === null ? NaN : parseFloat(sa);
      var vb = sb === null ? NaN : parseFloat(sb);
      var aMissing = Number.isNaN(va);
      var bMissing = Number.isNaN(vb);
      if (aMissing && bMissing) return getOriginalIndex(a) - getOriginalIndex(b);
      if (aMissing) return 1;
      if (bMissing) return -1;
      if (Math.abs(va - vb) > 1e-12) return dir === 'asc' ? (va - vb) : (vb - va);
      return getOriginalIndex(a) - getOriginalIndex(b);
    });
    rows.forEach(function(row){ tbody.appendChild(row); });
  }
  document.querySelectorAll('table.tbl-sortable').forEach(function(table){
    setActiveMetric(table, table.dataset.defaultMetric || '');
    var id = table.id;
    document.querySelectorAll('.metric-btn[data-sort-table=\"' + id + '\"]').forEach(function(btn){
      btn.addEventListener('click', function(){
        if (btn.hasAttribute('data-sort-reset')) {
          resetTable(table);
          return;
        }
        var metric = btn.getAttribute('data-sort-metric') || table.dataset.defaultMetric || '';
        setActiveMetric(table, metric);
        if (table.dataset.sortedColIndex) {
          var idx = parseInt(table.dataset.sortedColIndex, 10);
          var header = table.tHead && table.tHead.rows.length > 0 ? table.tHead.rows[0].cells[idx] : null;
          if (header) sortTable(table, header, table.dataset.sortedDir || 'desc');
        }
      });
    });
    table.querySelectorAll('th[data-sort-kind]').forEach(function(th){
      th.addEventListener('click', function(){
        var same = table.dataset.sortedColIndex === String(th.cellIndex);
        var dir = same && table.dataset.sortedDir === 'desc' ? 'asc' : 'desc';
        if ((th.getAttribute('data-sort-kind') || '') === 'method' && !same) {
          dir = 'asc';
        }
        table.querySelectorAll('th.sort-asc, th.sort-desc').forEach(function(other){
          other.classList.remove('sort-asc', 'sort-desc');
        });
        th.classList.add(dir === 'asc' ? 'sort-asc' : 'sort-desc');
        table.dataset.sortedColIndex = String(th.cellIndex);
        table.dataset.sortedDir = dir;
        sortTable(table, th, dir);
      });
    });
  });
})();
</script>"""
        )

    lines.append(
        """<script>
(function(){
  var toggles = Array.prototype.slice.call(document.querySelectorAll('.method-filter-toggle'));
  if (toggles.length === 0) return;
  var cards = Array.prototype.slice.call(document.querySelectorAll('section.card'));
  var groups = Array.prototype.slice.call(document.querySelectorAll('section.group'));
  var storageKey = 'ggpt-eval-method-filter:' + window.location.pathname;
  function selectedMethods(){
    var out = new Set();
    toggles.forEach(function(cb){
      if (cb.checked) out.add(cb.value);
    });
    return out;
  }
  function saveSelection(){
    try {
      var selected = toggles.filter(function(cb){ return cb.checked; }).map(function(cb){ return cb.value; });
      window.localStorage.setItem(storageKey, JSON.stringify(selected));
    } catch (err) {}
  }
  function loadSelection(){
    try {
      var raw = window.localStorage.getItem(storageKey);
      if (!raw) return;
      var selected = JSON.parse(raw);
      if (!Array.isArray(selected)) return;
      var keep = new Set(selected);
      toggles.forEach(function(cb){
        cb.checked = keep.has(cb.value);
      });
    } catch (err) {}
  }
  function updateFilter(){
    var selected = selectedMethods();
    document.querySelectorAll('tr[data-method]').forEach(function(row){
      var keep = selected.has(row.getAttribute('data-method') || '');
      row.classList.toggle('method-filter-hidden', !keep);
    });
    cards.forEach(function(card){
      var rows = Array.prototype.slice.call(card.querySelectorAll('tr[data-method]'));
      if (rows.length === 0) return;
      var anyVisible = rows.some(function(row){ return !row.classList.contains('method-filter-hidden'); });
      card.classList.toggle('method-filter-hidden', !anyVisible);
    });
    groups.forEach(function(group){
      if (group.querySelector('.method-filter-grid')) return;
      var cardsInGroup = Array.prototype.slice.call(group.querySelectorAll('section.card'));
      if (cardsInGroup.length === 0) return;
      var anyVisible = cardsInGroup.some(function(card){ return !card.classList.contains('method-filter-hidden'); });
      group.classList.toggle('method-filter-hidden', !anyVisible);
    });
    var count = document.getElementById('method-filter-count');
    if (count) count.textContent = selected.size + '/' + toggles.length + ' selected';
    saveSelection();
  }
  function setAll(value){
    toggles.forEach(function(cb){ cb.checked = value; });
    updateFilter();
  }
  function resetSavedSelection(){
    try {
      window.localStorage.removeItem(storageKey);
    } catch (err) {}
    toggles.forEach(function(cb){ cb.checked = true; });
    updateFilter();
  }
  toggles.forEach(function(cb){
    cb.addEventListener('change', updateFilter);
  });
  document.querySelectorAll('[data-method-filter-select-all]').forEach(function(btn){
    btn.addEventListener('click', function(){ setAll(true); });
  });
  document.querySelectorAll('[data-method-filter-deselect-all]').forEach(function(btn){
    btn.addEventListener('click', function(){ setAll(false); });
  });
  document.querySelectorAll('[data-method-filter-reset-saved]').forEach(function(btn){
    btn.addEventListener('click', resetSavedSelection);
  });
  loadSelection();
  updateFilter();
})();
</script>"""
    )

    lines.append("</div></body></html>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(out_path, "\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Build a generic GGPT evaluation HTML report.")
    parser.add_argument("--output_html", required=True, type=Path)
    parser.add_argument("--sources", default="", help="Comma-separated GGPT output roots/files.")
    parser.add_argument(
        "--pairwise_eval_sources",
        required=True,
        help="Comma-separated roots/files for dedicated pairwise-eval JSONs.",
    )
    parser.add_argument("--ggpt_root", default="", help="Compatibility alias for one GGPT root.")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS), help="Comma-separated dataset keys.")
    parser.add_argument("--pairwise_logs", default="", help="Optional comma-separated map: METHOD=path/to/log.txt")
    parser.add_argument(
        "--title",
        default="Evaluation Summary",
        help="HTML page title.",
    )
    parser.add_argument(
        "--protocol",
        default="long-side=512 with MASt3R preprocess (USE_MAST3R_RES=1)",
        help="Protocol label shown in header.",
    )
    parser.add_argument("--collapse_iter_to_method", type=int, default=1,
                        help="If 1, rows are method variants like method:iter_01.")
    parser.add_argument("--ggpt_ndigits", type=int, default=1)
    parser.add_argument("--pair_ndigits", type=int, default=2)
    parser.add_argument(
        "--eth3d_subset_labels_json",
        type=Path,
        default=None,
        help="Optional labels JSON (scene_id -> office/other_indoor/outdoor) to render ETH3D subset section.",
    )
    parser.add_argument(
        "--eth3d_subset_dataset",
        default="eth3d_4",
        help="Dataset key used for ETH3D subset section.",
    )
    parser.add_argument(
        "--eth3d_subset_methods_extra",
        default="",
        help="Optional comma-separated method names to append in ETH3D subset section.",
    )
    parser.add_argument(
        "--tandt_subset_labels_json",
        type=Path,
        default=None,
        help="Optional labels JSON for T&T subset section.",
    )
    parser.add_argument(
        "--tandt_subset_dataset",
        default="tandt_4",
        help="Dataset key used for T&T subset section.",
    )
    parser.add_argument(
        "--tandt_subset_methods_extra",
        default="",
        help="Optional comma-separated method names to append in T&T subset section.",
    )
    parser.add_argument(
        "--ckpt_curve_methods",
        default="",
        help="Optional comma-separated methods for checkpoint curve section (e.g., E03.001,E05.001,F01.001,mast3r_base).",
    )
    parser.add_argument(
        "--ckpt_curve_datasets",
        default="",
        help="Optional comma-separated datasets for checkpoint curves. If empty, uses --datasets.",
    )
    parser.add_argument(
        "--ckpt_curve_metric",
        default="auc10",
        help="Metric key for checkpoint curves (e.g., auc10, auc5, auc1, pose_auc10, inl5).",
    )
    args = parser.parse_args()

    sources = [Path(x) for x in _split_csv(args.sources)]
    if args.ggpt_root:
        sources.append(Path(args.ggpt_root))
    if len(sources) == 0:
        raise ValueError("No sources provided. Use --sources and/or --ggpt_root.")
    pairwise_eval_sources = [Path(x) for x in _split_csv(args.pairwise_eval_sources)]
    if len(pairwise_eval_sources) == 0:
        raise ValueError("--pairwise_eval_sources is empty.")

    datasets = _split_csv(args.datasets)
    if len(datasets) == 0:
        raise ValueError("--datasets is empty")

    pairwise_logs = _parse_pairwise_logs(args.pairwise_logs)

    build_report(
        out_path=args.output_html,
        title=args.title,
        protocol=args.protocol,
        source_roots=sources,
        pairwise_eval_source_roots=pairwise_eval_sources,
        datasets=datasets,
        pairwise_logs=pairwise_logs,
        collapse_iter=bool(args.collapse_iter_to_method),
        ggpt_ndigits=args.ggpt_ndigits,
        pair_ndigits=args.pair_ndigits,
        eth3d_subset_labels_json=args.eth3d_subset_labels_json,
        eth3d_subset_dataset=args.eth3d_subset_dataset,
        eth3d_subset_methods_extra=_split_csv(args.eth3d_subset_methods_extra),
        tandt_subset_labels_json=args.tandt_subset_labels_json,
        tandt_subset_dataset=args.tandt_subset_dataset,
        tandt_subset_methods_extra=_split_csv(args.tandt_subset_methods_extra),
        ckpt_curve_methods=_split_csv(args.ckpt_curve_methods),
        ckpt_curve_datasets=_split_csv(args.ckpt_curve_datasets),
        ckpt_curve_metric=args.ckpt_curve_metric,
        include_source_notes=True,
    )
    print(f"Wrote {args.output_html}")


if __name__ == "__main__":
    main()
