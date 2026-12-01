#!/usr/bin/env python3
"""Regenerate paper tables while preserving hand-edited table TeX metadata.

The table-maker scripts are useful as standalone commands, so they still emit a
complete table with a fallback caption.  For the paper, however, captions are
edited directly in the checked-in table files, and some float placement hints
are chosen by hand for the final layout.  This updater treats those TeX edits as
authoritative: it replaces the generated table body by label, but copies the
existing caption and table begin specifier into the generated table before
writing the file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
PAPER_DIR = REPO_ROOT / "paper/GGPT2_NIPS2026"
PAPER_TEX = PAPER_DIR / "neurips_2026.tex"
LOCAL_SOURCE_ROOT = REPO_ROOT / "logs/jsons/h16_main_table_min"

sys.path.insert(0, str(SCRIPT_DIR))
import table_utils  # noqa: E402


TABLE_SCRIPTS = {
    "main": "main_table.py",
    "view_count": "view_count_table.py",
    "pipeline": "pipeline_ablation_table.py",
    "support": "dataset_support_table.py",
    "camera": "camera_table.py",
    "supplemental": "supplemental_table.py",
    "supplemental_camera": "supplemental_camera_table.py",
    "runtime": "runtime_table.py",
    "point_budget": "point_budget_table.py",
    "method_ablation": "method_ablation_table.py",
    "pow3r_ablation": "pow3r_ablation_table.py",
    "training_mixture": "training_mixture_table.py",
    "fullres_romav2": "fullres_romav2_table.py",
    "gt_scaffold": "full_gt_scaffold_table.py",
}

EVAL_TABLES = {"main", "view_count", "pipeline", "support", "camera", "supplemental", "supplemental_camera"}

TABLE_TEX_BY_LABEL = {
    "tab:main_h16_results": PAPER_DIR / "tables/1_main_results.tex",
    "tab:view_count_scaling": PAPER_DIR / "tables/2_view_count_scaling.tex",
    "tab:pipeline_fusion_ablation": PAPER_DIR / "tables/3_sfm_conditioning_ablation.tex",
    "tab:supplemental_ood_results": PAPER_DIR / "tables/4_supplemental_ood_results.tex",
    "tab:camera_diagnostics": PAPER_DIR / "tables/5_camera_diagnostics.tex",
    "tab:dataset_support_stats": PAPER_DIR / "tables/6_dataset_support_stats.tex",
    "tab:model_development_ablations": PAPER_DIR / "tables/7_model_development_ablations.tex",
    "tab:runtime_breakdown": PAPER_DIR / "tables/8_runtime_breakdown.tex",
    "tab:point_budget_sensitivity": PAPER_DIR / "tables/9_point_budget_sensitivity.tex",
    "tab:training_mixture": PAPER_DIR / "tables/10_training_mixture.tex",
    "tab:fullres_romav2": PAPER_DIR / "tables/11_fullres_romav2.tex",
    "tab:gt_scaffold_points": PAPER_DIR / "tables/12_gt_scaffold_points.tex",
    "tab:pow3r_conditioning": PAPER_DIR / "tables/13_pow3r_controls.tex",
    "tab:supplemental_camera_diagnostics": PAPER_DIR / "tables/14_supplemental_camera_diagnostics.tex",
}


def _source_root_args() -> list[str]:
    if not LOCAL_SOURCE_ROOT.exists():
        return []
    args: list[str] = []
    for root in table_utils.SOURCE_ROOTS:
        local = LOCAL_SOURCE_ROOT / Path(root).as_posix().lstrip("/")
        args.extend(["--source-root", str(local)])
    return args


def _run_table_script(table_name: str) -> str:
    script = SCRIPT_DIR / TABLE_SCRIPTS[table_name]
    cmd = [sys.executable, str(script)]
    if table_name in EVAL_TABLES:
        cmd.extend(_source_root_args())
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.stdout


def _find_label(table_tex: str) -> str:
    match = re.search(r"\\label\{([^}]+)\}", table_tex)
    if match is None:
        raise ValueError("Generated table has no \\label{...}.")
    return match.group(1)


def _find_table_span(tex: str, label: str) -> tuple[int, int]:
    label_pos = tex.find(rf"\label{{{label}}}")
    if label_pos < 0:
        raise ValueError(f"Could not find existing table label {label!r} in {PAPER_TEX}.")

    begins = list(re.finditer(r"\\begin\{table\*?\}(?:\[[^\]]*\])?", tex[:label_pos]))
    if not begins:
        raise ValueError(f"Could not find table begin before label {label!r}.")
    begin = begins[-1].start()

    end_match = re.search(r"\\end\{table\*?\}", tex[label_pos:])
    if end_match is None:
        raise ValueError(f"Could not find table end after label {label!r}.")
    end = label_pos + end_match.end()
    return begin, end


def _balanced_brace_end(text: str, open_brace: int) -> int:
    if text[open_brace] != "{":
        raise ValueError("Expected opening brace.")
    depth = 0
    escaped = False
    for idx in range(open_brace, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
    raise ValueError("Unbalanced braces while parsing LaTeX command.")


def _caption_span(table_tex: str) -> tuple[int, int] | None:
    start = table_tex.find(r"\caption")
    if start < 0:
        return None
    pos = start + len(r"\caption")
    while pos < len(table_tex) and table_tex[pos].isspace():
        pos += 1
    if pos < len(table_tex) and table_tex[pos] == "[":
        depth = 0
        for idx in range(pos, len(table_tex)):
            if table_tex[idx] == "[":
                depth += 1
            elif table_tex[idx] == "]":
                depth -= 1
                if depth == 0:
                    pos = idx + 1
                    break
        else:
            raise ValueError("Unbalanced optional caption argument.")
    while pos < len(table_tex) and table_tex[pos].isspace():
        pos += 1
    if pos >= len(table_tex) or table_tex[pos] != "{":
        raise ValueError("Caption command has no mandatory argument.")
    return start, _balanced_brace_end(table_tex, pos)


def _preserve_existing_caption(existing_table: str, generated_table: str) -> str:
    existing_span = _caption_span(existing_table)
    generated_span = _caption_span(generated_table)
    if existing_span is None or generated_span is None:
        return generated_table
    existing_caption = existing_table[existing_span[0]:existing_span[1]]
    return generated_table[:generated_span[0]] + existing_caption + generated_table[generated_span[1]:]


def _preserve_existing_table_begin(existing_table: str, generated_table: str) -> str:
    begin_re = re.compile(r"\\begin\{table\*?\}(?:\[[^\]]*\])?")
    existing_match = begin_re.search(existing_table)
    generated_match = begin_re.search(generated_table)
    if existing_match is None or generated_match is None:
        return generated_table
    return (
        generated_table[: generated_match.start()]
        + existing_match.group(0)
        + generated_table[generated_match.end() :]
    )


def _update_table(tex: str, generated_table: str) -> tuple[str, str]:
    label = _find_label(generated_table)
    begin, end = _find_table_span(tex, label)
    existing_table = tex[begin:end]
    replacement = _preserve_existing_caption(existing_table, generated_table.rstrip())
    replacement = _preserve_existing_table_begin(existing_table, replacement)
    return tex[:begin] + replacement + tex[end:], label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="+", choices=sorted(TABLE_SCRIPTS), help="Tables to regenerate.")
    parser.add_argument("--tex", type=Path, default=PAPER_TEX, help="Paper TeX file to update.")
    parser.add_argument("--dry-run", action="store_true", help="Validate replacements without writing the TeX file.")
    args = parser.parse_args()

    tex_path = args.tex
    tex = tex_path.read_text(encoding="utf-8")
    updated_files: dict[Path, str] = {}
    labels: list[str] = []
    for table_name in args.tables:
        generated = _run_table_script(table_name)
        label = _find_label(generated)
        target_path = TABLE_TEX_BY_LABEL.get(label, tex_path)
        target_tex = tex if target_path == tex_path else target_path.read_text(encoding="utf-8")
        target_tex, label = _update_table(target_tex, generated)
        if target_path == tex_path:
            tex = target_tex
        else:
            updated_files[target_path] = target_tex
        labels.append(label)

    if args.dry_run:
        print("validated:", ", ".join(labels))
        return
    tex_path.write_text(tex, encoding="utf-8")
    for path, content in updated_files.items():
        path.write_text(content, encoding="utf-8")
    print("updated:", ", ".join(labels))


if __name__ == "__main__":
    main()
