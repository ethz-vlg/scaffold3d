#!/usr/bin/env python3

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ggpt_evaluation.dataset_specs import DATASETS
from ggpt_evaluation.ggpt_eval import _resize_and_center_crop_to_fixed


OUT_HTML = Path("/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/reports/datasets_512x384.html")
HEX16_RE = re.compile(r"^[0-9a-f]{16}$")


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def _display_dataset(dataset: str) -> str:
    if dataset == "mvdvrk":
        return "mvdvrk (in mm)"
    return dataset


def _raw_seq_name_for_scene(scene_id: str) -> str | None:
    # The extracted GGPT eval roots preserve only the processed datapoint id for
    # hashed scenes. Dataset-specific descriptive names only survive when the
    # extracted folder name itself is already human-readable.
    if HEX16_RE.fullmatch(scene_id):
        return None
    return scene_id


def _iter_scene_dirs(dataset_root: Path) -> list[Path]:
    return [p for p in sorted(dataset_root.iterdir()) if p.is_dir() and not p.name.startswith(".")]


def _iter_image_paths(scene_dir: Path) -> list[Path]:
    images_root = scene_dir / "images"
    if images_root.is_dir() is False:
        raise FileNotFoundError(f"missing images directory: {images_root}")
    paths = [p for p in sorted(images_root.iterdir()) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if len(paths) == 0:
        raise FileNotFoundError(f"no RGB images found under {images_root}")
    return paths


def _write_protocol_rgb(src_img: Path, out_img: Path, target_w: int, target_h: int) -> None:
    bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"failed to read image: {src_img}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    dummy_depth = np.zeros(rgb.shape[:2], dtype=np.float32)
    dummy_k = np.eye(3, dtype=np.float32)
    rgb_crop, _depth_crop, _k_crop = _resize_and_center_crop_to_fixed(
        img=rgb,
        depth=dummy_depth,
        K=dummy_k,
        target_w=target_w,
        target_h=target_h,
    )
    out_img.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_img), cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR))
    if ok is False:
        raise OSError(f"failed to write image: {out_img}")


def _build_scene_record(
    dataset: str,
    scene_dir: Path,
    asset_rel_root: str,
) -> dict[str, object]:
    scene_id = scene_dir.name
    raw_seq_name = _raw_seq_name_for_scene(scene_id)
    image_paths = _iter_image_paths(scene_dir)
    views: list[dict[str, str]] = []
    for idx, img_path in enumerate(image_paths):
        views.append(
            {
                "idx": f"{idx:02d}",
                "img_name": img_path.name,
                "src": f"{asset_rel_root}/{dataset}/{scene_id}/{idx:02d}.jpg",
            }
        )
    return {
        "scene_id": scene_id,
        "raw_seq_name": raw_seq_name,
        "views": views,
    }


def build_overview(
    *,
    root_base: Path,
    datasets: list[str],
    out_html: Path,
    target_w: int,
    target_h: int,
    overwrite_assets: bool,
) -> None:
    out_html.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = out_html.with_suffix("")
    asset_rel = asset_dir.name
    if overwrite_assets and asset_dir.exists():
        shutil.rmtree(asset_dir)
    asset_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    dataset_count = 0
    scene_count_total = 0

    for dataset in datasets:
        spec = DATASETS.get(dataset)
        if spec is None:
            raise KeyError(f"unknown dataset: {dataset}")
        dataset_root = (root_base / spec.rel_root).resolve()
        if dataset_root.is_dir() is False:
            continue
        scene_dirs = _iter_scene_dirs(dataset_root)
        if len(scene_dirs) == 0:
            continue

        dataset_count += 1
        scene_count_total += len(scene_dirs)
        dataset_record: dict[str, object] = {
            "dataset": dataset,
            "display_name": _display_dataset(dataset),
            "root": str(dataset_root),
            "scene_count": len(scene_dirs),
            "scenes": [],
        }

        for scene_dir in scene_dirs:
            image_paths = _iter_image_paths(scene_dir)
            for idx, image_path in enumerate(image_paths):
                out_img = asset_dir / dataset / scene_dir.name / f"{idx:02d}.jpg"
                if overwrite_assets or out_img.is_file() is False:
                    _write_protocol_rgb(
                        src_img=image_path,
                        out_img=out_img,
                        target_w=target_w,
                        target_h=target_h,
                    )
            dataset_record["scenes"].append(
                _build_scene_record(dataset=dataset, scene_dir=scene_dir, asset_rel_root=asset_rel)
            )

        manifest.append(dataset_record)

    lines: list[str] = []
    lines.append("<!doctype html>")
    lines.append("<html lang=\"en\"><head><meta charset=\"utf-8\">")
    lines.append("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">")
    lines.append("<title>GGPT Datasets 512x384 Overview</title>")
    lines.append("<style>")
    lines.append("body{font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;background:#f7f7f2;color:#1d1d1b}")
    lines.append("main{max-width:1800px;margin:0 auto;padding:24px}")
    lines.append("h1{margin:0 0 8px;font-size:32px}")
    lines.append("h2{margin:0 0 6px;font-size:24px}")
    lines.append(".sub,.dataset-sub{color:#5f5c57;font-size:14px;margin:0 0 14px}")
    lines.append(".count{color:#6b7280;font-size:18px;font-weight:600}")
    lines.append(".nav{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0 24px}")
    lines.append(".dataset-toggle{appearance:none;background:#ece9dd;border:1px solid #d8d2bf;border-radius:999px;padding:7px 12px;color:#1d1d1b;font-size:14px;cursor:pointer}")
    lines.append(".dataset-toggle:hover{background:#e2ddcf}")
    lines.append(".dataset-toggle.active{background:#1d1d1b;border-color:#1d1d1b;color:#f7f7f2}")
    lines.append(".empty-state{padding:18px 0 28px;color:#5f5c57;font-size:15px}")
    lines.append(".dataset-section{padding:20px 0 28px;border-top:1px solid #ddd7c8}")
    lines.append(".scene-card{background:#fff;border:1px solid #e4dfd0;border-radius:16px;padding:16px 16px 18px;margin:0 0 16px;box-shadow:0 1px 2px rgba(0,0,0,.04)}")
    lines.append(".scene-meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:8px 18px;margin:0 0 14px}")
    lines.append(".scene-meta .k{display:block;color:#7c766d;font-size:12px;text-transform:uppercase;letter-spacing:.04em;margin-bottom:2px}")
    lines.append(".scene-meta .v{display:block;font-size:15px;line-height:1.35}")
    lines.append(".mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}")
    lines.append(".muted{color:#7a7a7a}")
    lines.append(".view-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}")
    lines.append(".view{margin:0}")
    lines.append(".view img{display:block;width:100%;height:auto;border-radius:12px;border:1px solid #ddd;background:#111}")
    lines.append(".view figcaption{margin-top:6px;color:#5f5c57;font-size:12px}")
    lines.append("code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}")
    lines.append("</style></head><body><main>")
    lines.append("<h1>GGPT Datasets Overview (512x384)</h1>")
    lines.append(
        f"<p class=\"sub\">Protocol-faithful RGB previews after the same resize+center-crop used by the 512x384 eval path. "
        f"Datasets shown: {dataset_count}. Datapoints shown: {scene_count_total}.</p>"
    )
    if manifest:
        lines.append("<nav class=\"nav\" id=\"dataset-nav\">")
        for ds in manifest:
            dataset = str(ds["dataset"])
            count = int(ds["scene_count"])
            lines.append(
                f'<button type="button" class="dataset-toggle" data-dataset="{html.escape(dataset)}">'
                f'{html.escape(dataset)} <span class="count">({count})</span></button>'
            )
        lines.append("</nav>")
    lines.append("<div id=\"datasets-root\">")
    lines.append("<div class=\"empty-state\">Click one or more dataset names above to render their sections.</div>")
    lines.append("</div>")
    lines.append("<script>")
    lines.append(f"const DATASET_MANIFEST = {json.dumps(manifest, ensure_ascii=False)};")
    lines.append(
        """
const datasetsRoot = document.getElementById('datasets-root');
const toggleButtons = Array.from(document.querySelectorAll('.dataset-toggle'));
const activeDatasets = new Set();

function esc(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function renderViewFigure(sceneId, view) {
  return `
    <figure class="view">
      <img loading="lazy" src="${esc(view.src)}" alt="${esc(sceneId)} view ${esc(view.idx)}">
      <figcaption>view ${esc(view.idx)} · ${esc(view.img_name)}</figcaption>
    </figure>
  `;
}

function renderSceneCard(dataset, scene) {
  const rawSeqHtml = scene.raw_seq_name === null
    ? '<span class="v muted">unavailable in extracted 512x384 eval root</span>'
    : `<span class="v mono">${esc(scene.raw_seq_name)}</span>`;
  return `
    <article class="scene-card">
      <div class="scene-meta">
        <div><span class="k">dataset</span><span class="v">${esc(dataset.dataset)}</span></div>
        <div><span class="k">datapoint id</span><span class="v mono">${esc(scene.scene_id)}</span></div>
        <div><span class="k">raw seq name</span>${rawSeqHtml}</div>
      </div>
      <div class="view-grid">
        ${scene.views.map(view => renderViewFigure(scene.scene_id, view)).join('')}
      </div>
    </article>
  `;
}

function renderDatasetSection(dataset) {
  return `
    <section class="dataset-section" id="ds-${esc(dataset.dataset)}">
      <h2>${esc(dataset.display_name)} <span class="count">(${dataset.scene_count} datapoints)</span></h2>
      <p class="dataset-sub">root: <code>${esc(dataset.root)}</code></p>
      ${dataset.scenes.map(scene => renderSceneCard(dataset, scene)).join('')}
    </section>
  `;
}

function rerenderActiveDatasets() {
  const activeList = DATASET_MANIFEST.filter(dataset => activeDatasets.has(dataset.dataset));
  if (activeList.length === 0) {
    datasetsRoot.innerHTML = '<div class="empty-state">Click one or more dataset names above to render their sections.</div>';
    return;
  }
  datasetsRoot.innerHTML = activeList.map(renderDatasetSection).join('');
}

for (const button of toggleButtons) {
  button.addEventListener('click', () => {
    const dataset = button.dataset.dataset;
    if (activeDatasets.has(dataset)) {
      activeDatasets.delete(dataset);
      button.classList.remove('active');
    } else {
      activeDatasets.add(dataset);
      button.classList.add('active');
    }
    rerenderActiveDatasets();
  });
}
"""
    )
    lines.append("</script>")
    lines.append("</main></body></html>")

    out_html.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a static overview of extracted GGPT eval datasets at 512x384 protocol resolution.")
    parser.add_argument(
        "--datasets",
        default=",".join(DATASETS.keys()),
        help="Comma-separated dataset keys. Default: all dataset_specs entries in canonical order.",
    )
    parser.add_argument(
        "--root_base",
        default="datasets/ggpt_datasets",
        help="Base root containing extracted GGPT eval datasets.",
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=OUT_HTML,
        help="Output HTML path.",
    )
    parser.add_argument(
        "--target_w",
        type=int,
        default=512,
        help="Protocol target width.",
    )
    parser.add_argument(
        "--target_h",
        type=int,
        default=384,
        help="Protocol target height.",
    )
    parser.add_argument(
        "--overwrite_assets",
        action="store_true",
        help="Rebuild all protocol-cropped JPEG assets instead of reusing existing files.",
    )
    args = parser.parse_args()

    build_overview(
        root_base=(REPO_ROOT / args.root_base).resolve(),
        datasets=_split_csv(args.datasets),
        out_html=args.html.resolve(),
        target_w=int(args.target_w),
        target_h=int(args.target_h),
        overwrite_assets=bool(args.overwrite_assets),
    )
    print(f"Wrote {args.html.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
