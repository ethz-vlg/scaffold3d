#!/usr/bin/env python3

import argparse
import contextlib
import os
import sys
from pathlib import Path
from typing import Dict, Iterator

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ggpt_evaluation.ggpt_eval import (  # noqa: E402
    IterativeGgptSfmRunner,
    IterativeSelfBootstrapRunner,
    ModelRunner,
    run_eval,
)
from ggpt_evaluation.methods import (  # noqa: E402
    CapaDepthCompletionRunner,
    ConditionedMapAnythingRunner,
    ConditionedPi3XRunner,
    ConditionedPow3RRunner,
    Dummy4FusionRunner,
    EstimateDepthRunner,
    GgptPipelineRunner,
    MarigoldDCDepthCompletionRunner,
    MvsAnywhereRunner,
    OmniDCDepthCompletionRunner,
    _load_dust3r_model_exact_from_ckpt,
    _load_model_exact_from_ckpt,
)
from ggpt_evaluation.utils.pow3r_official import get_shared_pow3r_model  # noqa: E402
from scripts.slurm.H.H16.h16_protocol import (  # noqa: E402
    H16_DUST3R_OFFICIAL_CKPT,
    H16_H05DGA09_CKPT,
    H16_H05DGA09_SCORE_VARIANT,
    GGPT_DLT_H10DGA06_SC_SP,
    GGPT_DLT_H10DGA11_SC_SP,
    GGPT_DLT_MAPANYTHING_SC_SP,
    GGPT_DLT_POW3R_SC_SP,
    GGPT_DLT_DUST3R_SC_SP,
    GGPT_DLT_MAST3R_SC_SP,
    GGPT_DLT_MAST3RSFM_SC_SP,
    GGPT_DLT_PI3_SC_SP,
    GGPT_DLT_PI3X_SC_SP,
    GGPT_DLT_SC_SP,
    GGPT_DLT_VGGTOMEGA_SC_SP,
    GGPT_DUMMY1_DUST3R_SC_SP,
    GGPT_DUMMY1_H10DGA06_SC_SP,
    GGPT_DUMMY1_H10DGA11_SC_SP,
    GGPT_DUMMY1_MAPANYTHING_SC_SP,
    GGPT_DUMMY1_MAST3R_SC_SP,
    GGPT_DUMMY1_POW3R_SC_SP,
    GGPT_DUMMY1_PI3_SC_SP,
    GGPT_DUMMY1_PI3X_SC_SP,
    GGPT_DUMMY1_SC_SP,
    GGPT_DUMMY1_VGGT_SC_SP,
    GGPT_DUMMY1_H10DGA11_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY1_PI3_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY1_PI3X_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY1_VGGT_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY1_MAPANYTHING_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY1_PI3X_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY1_VGGT_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY1_MAPANYTHING_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY1_VGGTBASE_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY3_VGGTBASE_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY4_VGGTBASE_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY1_VGGTBASE_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY3_VGGTBASE_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY4_VGGTBASE_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY3_H10DGA06_SC_SP,
    GGPT_DUMMY3_H10DGA11_SC_SP,
    GGPT_DUMMY3_PI3_SC_SP,
    GGPT_DUMMY3_PI3X_SC_SP,
    GGPT_DUMMY3_SC_SP,
    GGPT_DUMMY3_VGGT_SC_SP,
    GGPT_DUMMY3_MAPANYTHING_SC_SP,
    GGPT_DUMMY3_H10DGA11_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY3_PI3_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY3_PI3X_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY3_VGGT_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY3_MAPANYTHING_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY3_PI3X_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY3_VGGT_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY3_MAPANYTHING_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY4_DUST3R_SC_SP,
    GGPT_DUMMY4_H10DGA11_SC_SP,
    GGPT_DUMMY4_MAST3R_SC_SP,
    GGPT_DUMMY4_MVSANYWHERE_SC_SP,
    GGPT_DUMMY4_PI3_SC_SP,
    GGPT_DUMMY4_PI3X_SC_SP,
    GGPT_DUMMY4_POW3R_SC_SP,
    GGPT_DUMMY4_SC_SP,
    GGPT_DUMMY4_VGGT_SC_SP,
    GGPT_DUMMY4_MAPANYTHING_SC_SP,
    GGPT_DUMMY4_H10DGA11_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY4_PI3_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY4_PI3X_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY4_VGGT_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY4_MAPANYTHING_H10SCAFFOLD_SC_SP,
    GGPT_DUMMY4_PI3X_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY4_VGGT_PI3SCAFFOLD_SC_SP,
    GGPT_DUMMY4_MAPANYTHING_PI3SCAFFOLD_SC_SP,
    GGPT_INIT_H10DGA06_SC_SP,
    GGPT_INIT_H10DGA11_SC_SP,
    GGPT_INIT_MAPANYTHING_SC_SP,
    GGPT_INIT_POW3R_SC_SP,
    GGPT_INIT_DUST3R_SC_SP,
    GGPT_INIT_MAST3R_SC_SP,
    GGPT_INIT_MAST3RSFM_SC_SP,
    GGPT_INIT_VGGTOMEGA_SC_SP,
    GGPT_INIT_PI3_SC_SP,
    GGPT_INIT_PI3X_SC_SP,
    GGPT_INIT_SC_SP,
    H16_H10DGA06_CKPT,
    H16_MAST3R_OFFICIAL_CKPT,
    GGPT_POST,
    GGPT_POST_DUST3R_SC_SP,
    GGPT_MASKONLY_PI3_H10SCAFFOLD_SC_SP,
    GGPT_MASKONLY_PI3X_H10SCAFFOLD_SC_SP,
    GGPT_MASKONLY_VGGTBASE_H10SCAFFOLD_SC_SP,
    GGPT_MASKONLY_MAPANYTHING_H10SCAFFOLD_SC_SP,
    GGPT_MASKONLY_H10DGA11_SC_SP,
    GGPT_MASKONLY_PI3_SC_SP,
    GGPT_MASKONLY_PI3X_PI3SCAFFOLD_SC_SP,
    GGPT_MASKONLY_VGGTBASE_PI3SCAFFOLD_SC_SP,
    GGPT_MASKONLY_MAPANYTHING_PI3SCAFFOLD_SC_SP,
    GGPT_MASKONLY_H10DGA11_PI3SCAFFOLD_SC_SP,
    GGPT_POST_PI3_H10SCAFFOLD_SC_SP,
    GGPT_POST_PI3X_H10SCAFFOLD_SC_SP,
    GGPT_POST_VGGTBASE_H10SCAFFOLD_SC_SP,
    GGPT_POST_VGGTOMEGA_H10SCAFFOLD_SC_SP,
    GGPT_POST_MAPANYTHING_H10SCAFFOLD_SC_SP,
    GGPT_POST_PI3X_PI3SCAFFOLD_SC_SP,
    GGPT_POST_VGGTBASE_PI3SCAFFOLD_SC_SP,
    GGPT_POST_VGGTOMEGA_PI3SCAFFOLD_SC_SP,
    GGPT_POST_MAPANYTHING_PI3SCAFFOLD_SC_SP,
    GGPT_POST_H10DGA11_PI3SCAFFOLD_SC_SP,
    GGPT_POST_H10DGA06_SC_SP,
    GGPT_POST_H10DGA11_SC_SP,
    GGPT_POST_MAPANYTHING_SC_SP,
    GGPT_POST_MAST3R_SC_SP,
    GGPT_POST_MAST3RSFM_SC_SP,
    GGPT_POST_POW3R_SC_SP,
    GGPT_POST_PI3_SC_SP,
    GGPT_POST_PI3X_SC_SP,
    H16_CKPT,
    H16_CLI_METHODS_CSV,
    H16_DEFAULT_ROOT_BASE,
    H16_METHODS,
    H16_QUARANTINED_POW3R_LEGACY_ROWS,
    H16_SUPPORTED_METHODS,
    OURS_H05DGA09_GGPT_DLT_H05DGA09_SC_SP,
    OURS_H05DGA09_GGPT_DLT_PI3X_SC_SP,
    OURS_H10DGA06_GGPT_DLT_H10DGA06_FIRSTPASS_SC_SP,
    OURS_H10DGA06_GGPT_DLT_H10DGA06_SC_SP,
    OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP,
    OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAST3RSFM_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_PI3_SC_SP,
    OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP,
    OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_SC_SP,
    PI3X_SCAFCOND_CAMS_POINTS_SC_SP,
    PI3X_SCAFCOND_CAMS_SC_SP,
    PI3X_SCAFCOND_FROZEN_SC_SP,
    PI3X_SCAFCOND_PI3_CAMS_POINTS_SC_SP,
    PI3X_SCAFCOND_PI3_CAMS_SC_SP,
    PI3X_SCAFCOND_PI3_FROZEN_SC_SP,
    PI3X_WITH_DLT_CAMS_AND_POINTS_SC_SP,
    PI3X_WITH_PI3X_DLT_CAMS_SC_SP,
    SC_SP_PROTOCOL,
    H16_UNSUFFIXED_ALIAS_TO_CANONICAL,
    h16_protocol_variant,
    normalize_anchor_weight,
    normalize_threshold_decile,
    parse_h16_injected_scaffold_source,
    parse_h16_point_budget_override,
    parse_h16_capa_method,
    parse_h16_mapanything_conditioned_method,
    parse_h16_marigolddc_method,
    parse_h16_mvsanywhere_conditioned_method,
    parse_h16_omnidc_method,
    parse_h16_pow3r_anchored_dga_method,
    parse_h16_pow3r_conditioned_method,
    resolve_h16_cli_method_output_name,
    split_h16_point_budget_suffix,
    threshold_decile_to_min_score,
)


@contextlib.contextmanager
def _temporary_env(updates: Dict[str, str | None]) -> Iterator[None]:
    old = {}
    for key, value in updates.items():
        old[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class _EnvWrappedRunner(ModelRunner):
    def __init__(self, inner: ModelRunner, env_updates: Dict[str, str | None]):
        self.inner = inner
        self.env_updates = dict(env_updates)

    def predict(self, batch):
        with _temporary_env(self.env_updates):
            return self.inner.predict(batch)

    def close(self) -> None:
        self.inner.close()


def _load_h16_model(
        *,
        repo_root: Path,
        ckpt_rel: str,
        device: torch.device,
        scaffold_score_variant_override: str,
) -> torch.nn.Module:
    ckpt = str((repo_root / ckpt_rel).resolve())
    if os.path.isfile(ckpt) is False:
        raise FileNotFoundError(ckpt)
    score_variant_override = str(scaffold_score_variant_override).strip()
    if score_variant_override != "":
        import mast3r.model as mast3r_model_module

        ckpt_blob = torch.load(ckpt, map_location=device, weights_only=False)
        model_expr = ckpt_blob["args"].model
        model = eval(model_expr, mast3r_model_module.__dict__)
        model.load_state_dict(ckpt_blob["model"], strict=False)
        setattr(model, "_checkpoint_scaffold_score_variant", score_variant_override)
        setattr(model, "_checkpoint_scaffold_score_variant_ckpt", ckpt)
        return model.to(device).eval()
    return _load_model_exact_from_ckpt(ckpt_path=ckpt, device=device)


def _load_h16_dust3r_model(
        *,
        repo_root: Path,
        ckpt_rel: str,
        device: torch.device,
) -> torch.nn.Module:
    ckpt = str((repo_root / ckpt_rel).resolve())
    if os.path.isfile(ckpt) is False:
        raise FileNotFoundError(ckpt)
    return _load_dust3r_model_exact_from_ckpt(ckpt_path=ckpt, device=device)


def main() -> int:
    parser = argparse.ArgumentParser("Run the clean H16 H10v4_11 SC_SP compare on one dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--photos", nargs="+", type=Path, help="Predict from RGB files without running the benchmark.")
    parser.add_argument("--scaffold3d_checkpoint", default=H16_CKPT, help="Scaffold3D weights for methods that use this predictor.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--root_base", default=H16_DEFAULT_ROOT_BASE)
    parser.add_argument("--methods_csv", default=H16_CLI_METHODS_CSV)
    parser.add_argument("--protocol_variant", choices=["sc_sp", "fullres_romav2"], default="sc_sp")
    parser.add_argument("--eval_preprocess", choices=["mast3r_512x384", "ggpt_518", "fullres"], default="mast3r_512x384")
    parser.add_argument("--shared_eval_mask_mode", choices=["dense", "stride4"], default="dense")
    parser.add_argument("--shared_eval_mask_stride", type=int, default=4)
    parser.add_argument("--scene_ordinals", default="")
    parser.add_argument("--sfm_points_n", type=int, default=131072)
    parser.add_argument("--dga_niter", type=int, default=300)
    parser.add_argument("--log_to_rerun", type=int, default=1)
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--scaffold_score_variant_override", default="")
    parser.add_argument("--ba_camera_type", choices=["PINHOLE", "SIMPLE_PINHOLE"], default=None)
    parser.add_argument("--ba_shared_camera", type=int, choices=[0, 1], default=None)
    parser.add_argument("--dlt_reproj", type=int, default=None)
    parser.add_argument("--match_cycle", type=int, default=None)
    parser.add_argument("--match_score", type=int, default=None)
    parser.add_argument("--anchor_weight", type=float, default=3.0)
    parser.add_argument("--freecam", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gtpts_at_dlt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gt_sfm_geo_input", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--runner_cache_root", default="", help="Override the ff/geom disk-cache root (default: <output_dir>/cache). Lets reruns reuse an existing root's caches.")
    parser.add_argument("--pi3x_ckpt", default="", help="Finetuned Pi3X checkpoint; replaces the public Pi3X in every pi3x-based method of this invocation.")
    parser.add_argument("--pi3x_ckpt_tag", default="", help="Row-name tag for --pi3x_ckpt (becomes __pi3xft-<tag>); required together with it.")
    args = parser.parse_args()
    if args.photos is not None:
        from scripts.reconstruct_scaffold3d import validate_native_options
        try:
            validate_native_options(args)
        except ValueError as exc:
            parser.error(str(exc))
    protocol = h16_protocol_variant(args.protocol_variant)
    protocol_suffix = str(protocol.suffix)
    pi3x_ckpt = str(args.pi3x_ckpt).strip() or None
    pi3x_ckpt_tag = str(args.pi3x_ckpt_tag).strip() or None
    if (pi3x_ckpt is None) != (pi3x_ckpt_tag is None):
        raise ValueError("--pi3x_ckpt and --pi3x_ckpt_tag must be passed together.")
    romav2_fullres_matching = str(args.protocol_variant).strip().lower() == "fullres_romav2"

    methods = [x.strip() for x in str(args.methods_csv).split(",") if x.strip()]
    if len(methods) == 0:
        raise ValueError("No methods requested")
    quarantined_pow3r_rows = set(H16_QUARANTINED_POW3R_LEGACY_ROWS)
    quarantined_pow3r_aliases = {
        str(row)[:-len(str(SC_SP_PROTOCOL.suffix))]
        for row in quarantined_pow3r_rows
        if str(row).endswith(str(SC_SP_PROTOCOL.suffix))
    }
    requested_quarantined = sorted(
        name for name in methods
        if name in quarantined_pow3r_rows or name in quarantined_pow3r_aliases
    )
    if requested_quarantined:
        raise ValueError(
            "Refusing quarantined legacy Pow3R iterative H16 rows because they used the raw Pow3R adapter "
            "inside the generic iterative runner, which could consume GT camera metadata and did not rebuild "
            f"Pow3R sparse-depth priors from the DLT/SfM payload. Requested rows: {requested_quarantined}. "
            "Use explicit conditioned rows instead, for example "
            "'pow3r__ggpt_dlt_h10dga_11__cams_and_points' or "
            "'pow3r_anchored_dga__ggpt_dlt_h10dga_11__cams_and_points'."
        )
    if (args.ba_camera_type is None) != (args.ba_shared_camera is None):
        raise ValueError("Pass both --ba_camera_type and --ba_shared_camera together, or pass neither.")
    if bool(args.gtpts_at_dlt) and bool(args.gt_sfm_geo_input):
        raise ValueError("--gtpts_at_dlt and --gt_sfm_geo_input are mutually exclusive oracle scaffold modes.")

    os.makedirs(args.output_dir, exist_ok=args.photos is None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner_cache_root = (
        str(Path(args.runner_cache_root).resolve())
        if str(getattr(args, "runner_cache_root", "") or "").strip()
        else str(Path(args.output_dir).resolve() / "cache")
    )
    if args.ba_camera_type is None:
        runner_ba_camera_type = str(protocol.ba_camera_type)
        runner_ba_shared_camera = bool(protocol.ba_shared_camera)
    else:
        runner_ba_camera_type = str(args.ba_camera_type)
        runner_ba_shared_camera = bool(int(args.ba_shared_camera))
    dlt_reproj_decile = normalize_threshold_decile("dlt_reproj", args.dlt_reproj)
    match_cycle_decile = normalize_threshold_decile("match_cycle", args.match_cycle)
    match_score_decile = normalize_threshold_decile("match_score", args.match_score)
    anchor_weight = normalize_anchor_weight(args.anchor_weight)
    dlt_reproj_min = threshold_decile_to_min_score(dlt_reproj_decile)
    match_cycle_min = threshold_decile_to_min_score(match_cycle_decile)
    match_score_min = threshold_decile_to_min_score(match_score_decile)
    resolved_methods: Dict[str, str] = {}
    requested_point_budget_overrides: Dict[str, tuple[int, float] | None] = {}
    requested_scaffold_sources: Dict[str, str] = {}
    unknown = []
    for name in methods:
        try:
            resolve_h16_cli_method_output_name(
                name,
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=protocol_suffix,
                dlt_reproj=dlt_reproj_decile,
                match_cycle=match_cycle_decile,
                match_score=match_score_decile,
                anchor_weight=anchor_weight,
                freecam=bool(args.freecam),
                gtpts_at_dlt=bool(args.gtpts_at_dlt),
                gt_sfm_geo_input=bool(args.gt_sfm_geo_input),
                pi3x_ckpt_tag=pi3x_ckpt_tag,
            )
        except ValueError:
            raise
        requested_point_budget_overrides[name] = parse_h16_point_budget_override(name)
        requested_scaffold_sources[name] = parse_h16_injected_scaffold_source(name)
        base_name, _point_budget_suffix = split_h16_point_budget_suffix(name)
        canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(base_name)
        if canonical is not None:
            resolved_methods[name] = canonical
            continue
        if base_name in H16_SUPPORTED_METHODS:
            resolved_methods[name] = base_name
            continue
        unknown.append(name)
    if len(unknown) > 0:
        raise ValueError(f"Unknown H16 methods: {unknown}")
    if pi3x_ckpt is not None:
        # Only methods whose Pi3X model provably receives the checkpoint (via
        # ggpt_runner or ConditionedPi3XRunner). The iterative firstpass/
        # secondpass runners and other conditioned families construct their own
        # Pi3X internals without checkpoint plumbing — allowing them here would
        # produce rows LABELED __pi3xft while running the public model.
        ft_supported_stems = (
            "ggpt_init_pi3x", "ggpt_dlt_pi3x", "ggpt_dummy1_pi3x", "ggpt_dummy3_pi3x",
            "ggpt_dummy4_pi3x", "ggpt_post_pi3x", "pi3x_with_", "pi3x__ggpt_dlt_",
        )
        unsupported = sorted(
            requested_name
            for requested_name, resolved_name in resolved_methods.items()
            if not str(resolved_name).startswith(ft_supported_stems)
        )
        if unsupported:
            raise ValueError(
                f"--pi3x_ckpt was passed but these methods do not propagate a finetuned Pi3X checkpoint: "
                f"{unsupported}. Run them separately (or plumb the checkpoint through their runners first) "
                "so the __pi3xft row suffix stays truthful."
            )
    if bool(args.freecam):
        freecam_supported = {
            OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP,
            OURS_H10DGA06_GGPT_DLT_H10DGA06_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP,
            OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP,
            OURS_H10DGA06_GGPT_DLT_H10DGA06_SC_SP,
        }
        unsupported = sorted(
            requested_name for requested_name, resolved_name in resolved_methods.items() if resolved_name not in freecam_supported
        )
        if len(unsupported) > 0:
            raise ValueError(
                "--freecam is only valid for iterative H16 'ours' rows with a final DGA stage; "
                f"unsupported methods: {unsupported}"
            )

    os.environ["GGPT_DGA_NITER"] = str(int(args.dga_niter))
    os.environ["STREAM_RERUN"] = "0"
    os.environ["RERUN_VIZ"] = "1" if int(args.log_to_rerun) else "0"
    os.environ["GGPT_DISABLE_RERUN"] = "0" if int(args.log_to_rerun) else "1"
    os.environ.pop("GGPT_MAX_SCENES", None)
    if str(args.scene_ordinals).strip():
        os.environ["GGPT_SCENE_ORDINALS"] = str(args.scene_ordinals).strip()
    else:
        os.environ.pop("GGPT_SCENE_ORDINALS", None)
    if romav2_fullres_matching:
        os.environ["GGPT_ROMAV2_FULLRES_MATCHING"] = "1"
        os.environ.setdefault(
            "GGPT_ROMAV2_FULLRES_VERIFY_DIR",
            str((Path(args.output_dir).resolve() / "romav2_fullres_verify")),
        )
    else:
        os.environ.pop("GGPT_ROMAV2_FULLRES_MATCHING", None)

    requested_to_effective: Dict[str, str] = {}
    effective_methods: Dict[str, str] = {}
    effective_point_budget_overrides: Dict[str, tuple[int, float] | None] = {}
    effective_scaffold_sources: Dict[str, str] = {}
    for requested_name, resolved_name in resolved_methods.items():
        effective_name = resolve_h16_cli_method_output_name(
            requested_name,
            ba_camera_type=runner_ba_camera_type,
            ba_shared_camera=runner_ba_shared_camera,
            protocol_suffix=protocol_suffix,
            dlt_reproj=dlt_reproj_decile,
            match_cycle=match_cycle_decile,
            match_score=match_score_decile,
            anchor_weight=anchor_weight,
            freecam=bool(args.freecam),
            gtpts_at_dlt=bool(args.gtpts_at_dlt),
            gt_sfm_geo_input=bool(args.gt_sfm_geo_input),
            pi3x_ckpt_tag=pi3x_ckpt_tag,
        )
        requested_to_effective[requested_name] = effective_name
        effective_point_budget_overrides[effective_name] = requested_point_budget_overrides[requested_name]
        effective_scaffold_sources[effective_name] = requested_scaffold_sources[requested_name]
        if effective_name in effective_methods:
            raise ValueError(
                f"Requested methods collapse to the same effective output name {effective_name!r}: "
                f"{effective_methods[effective_name]!r} and {requested_name!r}."
            )
        effective_methods[effective_name] = resolved_name

    point_budget_supported_methods = {
        OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP,
        OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP,
        OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP,
        OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP,
        OURS_H10DGA06_GGPT_DLT_H10DGA06_FIRSTPASS_SC_SP,
        OURS_H10DGA11_GGPT_DLT_SC_SP,
        OURS_H10DGA11_GGPT_DLT_PI3_SC_SP,
        OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP,
        OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP,
        OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP,
        OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP,
        OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP,
        OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP,
        OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP,
        OURS_H10DGA06_GGPT_DLT_H10DGA06_SC_SP,
        OURS_H05DGA09_GGPT_DLT_PI3X_SC_SP,
        OURS_H05DGA09_GGPT_DLT_H05DGA09_SC_SP,
    }
    for requested_name, resolved_name in resolved_methods.items():
        if (
                requested_point_budget_overrides[requested_name] is None
                and requested_scaffold_sources[requested_name] == "dlt"
        ):
            continue
        if resolved_name not in point_budget_supported_methods:
            raise ValueError(
                f"Point-budget / BA-points suffixes are only supported for iterative H16 rows with injected SfM points; "
                f"got {requested_name!r} -> {resolved_name!r}."
            )

    conditioned_specs = {
        effective_name: parse_h16_mapanything_conditioned_method(resolved_name)
        for effective_name, resolved_name in effective_methods.items()
    }
    conditioned_pow3r_specs = {
        effective_name: parse_h16_pow3r_conditioned_method(resolved_name)
        for effective_name, resolved_name in effective_methods.items()
    }
    conditioned_pow3r_anchored_specs = {
        effective_name: parse_h16_pow3r_anchored_dga_method(resolved_name)
        for effective_name, resolved_name in effective_methods.items()
    }
    conditioned_mvsanywhere_specs = {
        effective_name: parse_h16_mvsanywhere_conditioned_method(resolved_name)
        for effective_name, resolved_name in effective_methods.items()
    }
    conditioned_capa_specs = {
        effective_name: parse_h16_capa_method(resolved_name)
        for effective_name, resolved_name in effective_methods.items()
    }
    omnidc_specs = {
        effective_name: parse_h16_omnidc_method(resolved_name)
        for effective_name, resolved_name in effective_methods.items()
    }
    marigolddc_specs = {
        effective_name: parse_h16_marigolddc_method(resolved_name)
        for effective_name, resolved_name in effective_methods.items()
    }
    def point_budget_for_effective_name(effective_name: str) -> tuple[int, float]:
        override = effective_point_budget_overrides.get(effective_name)
        if override is None:
            return int(args.sfm_points_n), 0.0
        return int(override[0]), float(override[1])

    def injected_scaffold_source_for_effective_name(effective_name: str) -> str:
        source = effective_scaffold_sources.get(effective_name, "dlt")
        if source not in ("dlt", "ba"):
            raise ValueError(f"Unsupported injected scaffold source {source!r} for {effective_name!r}.")
        return source
    score_variant_override = str(args.scaffold_score_variant_override).strip()
    need_h10dga11 = any(
        name in {
            GGPT_INIT_H10DGA11_SC_SP,
            GGPT_DLT_H10DGA11_SC_SP,
            GGPT_DUMMY1_H10DGA11_SC_SP,
            GGPT_DUMMY3_H10DGA11_SC_SP,
            GGPT_DUMMY4_H10DGA11_SC_SP,
            GGPT_DUMMY1_H10DGA11_PI3SCAFFOLD_SC_SP,
            GGPT_DUMMY3_H10DGA11_PI3SCAFFOLD_SC_SP,
            GGPT_DUMMY4_H10DGA11_PI3SCAFFOLD_SC_SP,
            GGPT_DUMMY1_PI3_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY1_PI3X_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY1_VGGT_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY1_MAPANYTHING_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY3_PI3_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY3_PI3X_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY3_VGGT_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY3_MAPANYTHING_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY4_PI3_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY4_PI3X_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY4_VGGT_H10SCAFFOLD_SC_SP,
            GGPT_DUMMY4_MAPANYTHING_H10SCAFFOLD_SC_SP,
            GGPT_POST_H10DGA11_SC_SP,
            OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP,
            OURS_H10DGA11_GGPT_DLT_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3_SC_SP,
            OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP,
            OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP,
            OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP,
        }
        for name in effective_methods.values()
    ) or any(
        spec is not None and spec[0] == "h10dga_11" for spec in conditioned_specs.values()
    ) or any(
        spec is not None and spec[0] == "h10dga_11" for spec in conditioned_pow3r_specs.values()
    ) or any(
        spec == "h10dga_11" for spec in conditioned_mvsanywhere_specs.values()
    ) or any(
        spec is not None and spec[2] == "h10dga_11" for spec in conditioned_capa_specs.values()
    ) or any(
        spec is not None and spec[0] == "h10dga_11" for spec in omnidc_specs.values()
    ) or any(
        spec is not None and spec[0] == "h10dga_11" for spec in marigolddc_specs.values()
    )
    h10_model = None

    def ensure_h10dga11_model() -> torch.nn.Module:
        nonlocal h10_model
        if h10_model is None:
            from ggpt_evaluation.utils.scaffold_checkpoint import SCORE_VARIANT, load_scaffold_model
            if score_variant_override and score_variant_override != SCORE_VARIANT:
                raise ValueError(f"The Scaffold3D evaluation recipe uses {SCORE_VARIANT!r} scores.")
            h10_model = load_scaffold_model((REPO_ROOT / args.scaffold3d_checkpoint).resolve(), device)
        return h10_model

    if need_h10dga11:
        ensure_h10dga11_model()

    need_h10dga06 = any(
        name in {
            GGPT_INIT_H10DGA06_SC_SP,
            GGPT_DLT_H10DGA06_SC_SP,
            GGPT_DUMMY1_H10DGA06_SC_SP,
            GGPT_DUMMY3_H10DGA06_SC_SP,
            GGPT_POST_H10DGA06_SC_SP,
            OURS_H10DGA06_GGPT_DLT_H10DGA06_FIRSTPASS_SC_SP,
            OURS_H10DGA06_GGPT_DLT_H10DGA06_SC_SP,
            OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP,
        }
        for name in effective_methods.values()
    )
    h10_model06 = None
    if need_h10dga06:
        h10_model06 = _load_h16_model(
            repo_root=REPO_ROOT,
            ckpt_rel=H16_H10DGA06_CKPT,
            device=device,
            scaffold_score_variant_override=score_variant_override,
        )

    need_mast3r_official = any(
        name in {
            GGPT_INIT_MAST3R_SC_SP,
            GGPT_DLT_MAST3R_SC_SP,
            GGPT_DUMMY1_MAST3R_SC_SP,
            GGPT_DUMMY4_MAST3R_SC_SP,
            GGPT_POST_MAST3R_SC_SP,
            OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP,
        }
        for name in effective_methods.values()
    )
    mast3r_model = None
    if need_mast3r_official:
        mast3r_model = _load_h16_model(
            repo_root=REPO_ROOT,
            ckpt_rel=H16_MAST3R_OFFICIAL_CKPT,
            device=device,
            scaffold_score_variant_override=score_variant_override,
        )
    need_dust3r_official = any(
        name in {
            GGPT_INIT_DUST3R_SC_SP,
            GGPT_DLT_DUST3R_SC_SP,
            GGPT_DUMMY1_DUST3R_SC_SP,
            GGPT_DUMMY4_DUST3R_SC_SP,
            GGPT_POST_DUST3R_SC_SP,
            OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP,
        }
        for name in effective_methods.values()
    )
    dust3r_model = None
    if need_dust3r_official:
        dust3r_model = _load_h16_dust3r_model(
            repo_root=REPO_ROOT,
            ckpt_rel=H16_DUST3R_OFFICIAL_CKPT,
            device=device,
        )
    need_h05dga09 = any(
        name in {
            OURS_H05DGA09_GGPT_DLT_PI3X_SC_SP,
            OURS_H05DGA09_GGPT_DLT_H05DGA09_SC_SP,
        }
        for name in effective_methods.values()
    )
    h05_model09 = None
    if need_h05dga09:
        h05_score_variant_override = score_variant_override or H16_H05DGA09_SCORE_VARIANT
        h05_model09 = _load_h16_model(
            repo_root=REPO_ROOT,
            ckpt_rel=H16_H05DGA09_CKPT,
            device=device,
            scaffold_score_variant_override=h05_score_variant_override,
        )
    need_pow3r = any(
        name in {
            GGPT_DUMMY4_POW3R_SC_SP,
            OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP,
        }
        for name in effective_methods.values()
    )
    need_pow3r = bool(need_pow3r) or any(
        parse_h16_pow3r_conditioned_method(name) is not None
        for name in effective_methods.values()
    )
    need_pow3r = bool(need_pow3r) or any(
        parse_h16_pow3r_anchored_dga_method(name) is not None
        for name in effective_methods.values()
    )
    pow3r_model = None
    if need_pow3r:
        pow3r_model = get_shared_pow3r_model(repo_root=REPO_ROOT, device=device)

    def ggpt_runner(
            mode: str,
            *,
            init_backend: str = "vggt",
            init_model_override: torch.nn.Module | None = None,
            geom_init_backend_override: str | None = None,
            geom_init_backend_model_override: torch.nn.Module | None = None,
    ) -> ModelRunner:
        kwargs = dict(
            mode=mode,
            device=device,
            disk_cache_root=runner_cache_root,
            ba_camera_type=runner_ba_camera_type,
            ba_shared_camera=runner_ba_shared_camera,
            dlt_reproj_min=dlt_reproj_min,
            match_cycle_min=match_cycle_min,
            match_score_min=match_score_min,
            gt_mask_geo_input=bool(args.gt_sfm_geo_input),
            gt_sfm_geo_input=bool(args.gt_sfm_geo_input),
            gt_points_at_dlt_support=bool(args.gtpts_at_dlt),
            romav2_fullres_matching=romav2_fullres_matching,
        )
        if init_backend != "vggt" or init_model_override is not None:
            kwargs["init_backend"] = init_backend
        if init_model_override is not None:
            kwargs["init_model_override"] = init_model_override
        if geom_init_backend_override is not None:
            kwargs["geom_init_backend_override"] = geom_init_backend_override
        if geom_init_backend_model_override is not None:
            kwargs["geom_init_backend_model_override"] = geom_init_backend_model_override
        if pi3x_ckpt is not None and init_backend in (
                "pi3x",
                "pi3x_with_pi3x_dlt",
                "pi3x_with_dlt_cams_and_points",
                "pi3x_with_pi3x_dlt_cams",
        ):
            kwargs["pi3x_checkpoint"] = pi3x_ckpt
        return GgptPipelineRunner(**kwargs)

    def ggpt_h10dga11_dlt_prior_runner() -> ModelRunner:
        model = ensure_h10dga11_model()
        return GgptPipelineRunner(
            mode="ggpt_dlt",
            device=device,
            init_backend="h10dga",
            init_model_override=model,
            disk_cache_root=runner_cache_root,
            ba_camera_type=runner_ba_camera_type,
            ba_shared_camera=runner_ba_shared_camera,
            dlt_reproj_min=dlt_reproj_min,
            match_cycle_min=match_cycle_min,
            match_score_min=match_score_min,
            gt_mask_geo_input=bool(args.gt_sfm_geo_input),
            gt_sfm_geo_input=bool(args.gt_sfm_geo_input),
            gt_points_at_dlt_support=bool(args.gtpts_at_dlt),
            romav2_fullres_matching=romav2_fullres_matching,
        )

    def firstpass_runner(
            name: str,
            *,
            model: torch.nn.Module,
            ggpt_init_backend: str,
            ggpt_init_model_override: torch.nn.Module | None,
    ) -> ModelRunner:
        sfm_points_n_i, sfm_points_pct_i = point_budget_for_effective_name(name)
        injected_scaffold_source = injected_scaffold_source_for_effective_name(name)
        runner = IterativeGgptSfmRunner(
            name=name,
            model=model,
            device=device,
            ggpt_output_dir=args.output_dir,
            ggptsfm_variant="sparse" if injected_scaffold_source == "ba" else "dlt",
            ggpt_cache_mode="ggpt_dlt",
            ggpt_init_backend=ggpt_init_backend,
            ggpt_init_model_override=ggpt_init_model_override,
            ba_camera_type=runner_ba_camera_type,
            ba_shared_camera=runner_ba_shared_camera,
            dlt_reproj_min=dlt_reproj_min,
            match_cycle_min=match_cycle_min,
            match_score_min=match_score_min,
            gt_sfm_geo_input=bool(args.gt_sfm_geo_input),
            gt_points_at_dlt_support=bool(args.gtpts_at_dlt),
            log_to_rerun=bool(int(args.log_to_rerun)),
            sfm_iters=1,
            sfm_points_n=int(sfm_points_n_i),
            sfm_points_pct=float(sfm_points_pct_i),
            sfm_backend="ggptsfm-precomputed",
            sfm_min_point_score=0.0,
            sfm_scale_mode="pred",
            alignment_verbose=0,
            sfm_input_reg_weight=0.0,
            romav2_fullres_matching=romav2_fullres_matching,
        )
        runner.final_alignment = "dga-freecam-dltanchor" if bool(args.freecam) else "dga-fixedcam-dltanchor"
        return _EnvWrappedRunner(inner=runner, env_updates={"GGPT_DGA_DLT_ANCHOR_WEIGHT": format(anchor_weight, "g")})

    def secondpass_runner(
            name: str,
            *,
            model: torch.nn.Module,
            bootstrap_init_backend: str,
            bootstrap_init_model_override: torch.nn.Module | None,
    ) -> ModelRunner:
        sfm_points_n_i, sfm_points_pct_i = point_budget_for_effective_name(name)
        injected_scaffold_source = injected_scaffold_source_for_effective_name(name)
        runner = IterativeSelfBootstrapRunner(
            name=name,
            model=model,
            device=device,
            ggpt_output_dir=args.output_dir,
            ggptsfm_variant="sparse" if injected_scaffold_source == "ba" else "dlt",
            ba_camera_type=runner_ba_camera_type,
            ba_shared_camera=runner_ba_shared_camera,
            dlt_reproj_min=dlt_reproj_min,
            match_cycle_min=match_cycle_min,
            match_score_min=match_score_min,
            gt_sfm_geo_input=bool(args.gt_sfm_geo_input),
            gt_points_at_dlt_support=bool(args.gtpts_at_dlt),
            log_to_rerun=bool(int(args.log_to_rerun)),
            sfm_iters=2,
            build_gt_pair_corres=False if args.photos is not None else None,
            photo_graph=args.photos is not None,
            sfm_points_n=int(sfm_points_n_i),
            sfm_points_pct=float(sfm_points_pct_i),
            sfm_backend="ggptsfm-precomputed",
            sfm_min_point_score=0.0,
            sfm_scale_mode="pred",
            alignment_verbose=0,
            sfm_input_reg_weight=0.0,
            bootstrap_init_backend=bootstrap_init_backend,
            bootstrap_init_model_override=bootstrap_init_model_override,
            romav2_fullres_matching=romav2_fullres_matching,
        )
        runner.final_alignment = "dga-freecam-dltanchor" if bool(args.freecam) else "dga-fixedcam-dltanchor"
        return _EnvWrappedRunner(inner=runner, env_updates={"GGPT_DGA_DLT_ANCHOR_WEIGHT": format(anchor_weight, "g")})

    def conditioned_mapanything_runner(
            effective_name: str,
            *,
            source_backend: str,
            conditioning_mode: str,
    ) -> ModelRunner:
        if source_backend == "vggt":
            prior_runner = ggpt_runner("ggpt_dlt")
        elif source_backend == "mapanything":
            prior_runner = EstimateDepthRunner("mapanything_noposes", cache_root=args.output_dir)
        elif source_backend == "pi3":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3")
        elif source_backend == "pi3x":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3x")
        elif source_backend == "h10dga_11":
            prior_runner = ggpt_h10dga11_dlt_prior_runner()
        else:
            raise ValueError(f"Unsupported MapAnything conditioning source backend: {source_backend!r}")
        return ConditionedMapAnythingRunner(
            estimator_name="mapanything_noposes",
            cache_root=args.output_dir,
            prior_runner=prior_runner,
            conditioning_mode=conditioning_mode,
            conditioning_cache_tag=effective_name,
        )

    def conditioned_pow3r_runner(
            effective_name: str,
            *,
            source_backend: str,
            conditioning_mode: str,
            final_dga_mode: str = "free",
            dlt_anchor_weight: float = 0.0,
    ) -> ModelRunner:
        if pow3r_model is None:
            raise AssertionError("Conditioned Pow3R row requested without a loaded Pow3R model.")
        if source_backend == "vggt":
            prior_runner = ggpt_runner("ggpt_dlt")
        elif source_backend == "mapanything":
            prior_runner = EstimateDepthRunner("mapanything_noposes", cache_root=args.output_dir)
        elif source_backend == "pi3":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3")
        elif source_backend == "pi3x":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3x")
        elif source_backend == "pow3r":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pow3r")
        elif source_backend == "h10dga_11":
            prior_runner = ggpt_h10dga11_dlt_prior_runner()
        else:
            raise ValueError(f"Unsupported Pow3R conditioning source backend: {source_backend!r}")
        return ConditionedPow3RRunner(
            name=effective_name,
            model=pow3r_model,
            device=device,
            prior_runner=prior_runner,
            conditioning_mode=conditioning_mode,
            final_dga_mode=final_dga_mode,
            dlt_anchor_weight=float(dlt_anchor_weight),
        )

    def conditioned_mvsanywhere_runner(
            effective_name: str,
            *,
            source_backend: str,
    ) -> ModelRunner:
        if source_backend == "vggt":
            prior_runner = ggpt_runner("ggpt_dlt")
        elif source_backend == "pi3":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3")
        elif source_backend == "pi3x":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3x")
        elif source_backend == "h10dga_11":
            prior_runner = ggpt_h10dga11_dlt_prior_runner()
        else:
            raise ValueError(f"Unsupported MVSAnywhere conditioning source backend: {source_backend!r}")
        return MvsAnywhereRunner(
            name=effective_name,
            device=device,
            prior_runner=prior_runner,
        )

    def capa_runner(
            effective_name: str,
            *,
            backbone: str,
            tuning_mode: str,
            source_backend: str,
            preserve_prior_pixels: bool,
    ) -> ModelRunner:
        if source_backend == "vggt":
            prior_runner = ggpt_runner("ggpt_dlt")
        elif source_backend == "pi3":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3")
        elif source_backend == "pi3x":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3x")
        elif source_backend == "h10dga_11":
            prior_runner = ggpt_runner(
                "ggpt_dlt",
                init_backend="h10dga",
                init_model_override=ensure_h10dga11_model(),
            )
        else:
            raise ValueError(f"Unsupported CAPA source backend: {source_backend!r}")
        return CapaDepthCompletionRunner(
            name=effective_name,
            prior_runner=prior_runner,
            backbone=backbone,
            cache_root=args.output_dir,
            tuning_mode=tuning_mode,
            preserve_prior_pixels=preserve_prior_pixels,
        )

    def omnidc_runner(
            effective_name: str,
            *,
            source_backend: str,
            preserve_prior_pixels: bool,
    ) -> ModelRunner:
        if source_backend == "vggt":
            prior_runner = ggpt_runner("ggpt_dlt")
        elif source_backend == "pi3":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3")
        elif source_backend == "pi3x":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3x")
        elif source_backend == "h10dga_11":
            prior_runner = ggpt_runner(
                "ggpt_dlt",
                init_backend="h10dga",
                init_model_override=ensure_h10dga11_model(),
            )
        else:
            raise ValueError(f"Unsupported OMNI-DC source backend: {source_backend!r}")
        return OmniDCDepthCompletionRunner(
            name=effective_name,
            prior_runner=prior_runner,
            cache_root=args.output_dir,
            device=device,
            load_dav2=True,
            preserve_prior_pixels=preserve_prior_pixels,
        )

    def marigolddc_runner(
            effective_name: str,
            *,
            source_backend: str,
            preserve_prior_pixels: bool,
    ) -> ModelRunner:
        if source_backend == "vggt":
            prior_runner = ggpt_runner("ggpt_dlt")
        elif source_backend == "pi3":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3")
        elif source_backend == "pi3x":
            prior_runner = ggpt_runner("ggpt_dlt", init_backend="pi3x")
        elif source_backend == "h10dga_11":
            prior_runner = ggpt_runner(
                "ggpt_dlt",
                init_backend="h10dga",
                init_model_override=ensure_h10dga11_model(),
            )
        else:
            raise ValueError(f"Unsupported Marigold-DC source backend: {source_backend!r}")
        return MarigoldDCDepthCompletionRunner(
            name=effective_name,
            prior_runner=prior_runner,
            cache_root=args.output_dir,
            device=device,
            checkpoint="prs-eth/marigold-depth-v1-0",
            num_inference_steps=50,
            ensemble_size=10,
            processing_resolution=0,
            use_full_precision=False,
            use_tiny_vae=False,
            preserve_prior_pixels=preserve_prior_pixels,
        )

    def dummy4_mvsanywhere_runner(effective_name: str) -> ModelRunner:
        return Dummy4FusionRunner(
            name=effective_name,
            prior_runner=MvsAnywhereRunner(
                name=f"{effective_name}__prior",
                device=device,
                prior_runner=ggpt_runner("ggpt_dlt", init_backend="pi3x"),
            ),
            dlt_runner=ggpt_runner("ggpt_dlt", init_backend="pi3x"),
        )

    def conditioned_pi3x_runner(name: str, *, source_backend: str, use_points: bool, freeze_cams: bool = False) -> ModelRunner:
        # Same-scaffold protocol: Pi3X conditioned on the ours-scaffold prior
        # (per-dataset source/thresholds come from the task flags via
        # ggpt_runner, exactly like the other conditioned baselines).
        if source_backend == "h10dga_11":
            prior = ggpt_runner("ggpt_dlt", init_backend="h10dga", init_model_override=ensure_h10dga11_model())
        elif source_backend == "pi3":
            prior = ggpt_runner("ggpt_dlt", init_backend="pi3")
        else:
            raise ValueError(f"Unsupported conditioned-pi3x scaffold source: {source_backend!r}")
        return ConditionedPi3XRunner(
            name=name,
            device=device,
            prior_runner=prior,
            use_points=use_points,
            freeze_cams=freeze_cams,
            pi3x_checkpoint=pi3x_ckpt,
        )

    runner_builders = {
        PI3X_SCAFCOND_CAMS_SC_SP: lambda name: conditioned_pi3x_runner(name, source_backend="h10dga_11", use_points=False),
        PI3X_SCAFCOND_CAMS_POINTS_SC_SP: lambda name: conditioned_pi3x_runner(name, source_backend="h10dga_11", use_points=True),
        PI3X_SCAFCOND_PI3_CAMS_SC_SP: lambda name: conditioned_pi3x_runner(name, source_backend="pi3", use_points=False),
        PI3X_SCAFCOND_PI3_CAMS_POINTS_SC_SP: lambda name: conditioned_pi3x_runner(name, source_backend="pi3", use_points=True),
        PI3X_SCAFCOND_FROZEN_SC_SP: lambda name: conditioned_pi3x_runner(name, source_backend="h10dga_11", use_points=True, freeze_cams=True),
        PI3X_SCAFCOND_PI3_FROZEN_SC_SP: lambda name: conditioned_pi3x_runner(name, source_backend="pi3", use_points=True, freeze_cams=True),
        GGPT_INIT_SC_SP: lambda name: ggpt_runner("ggpt_init"),
        GGPT_INIT_VGGTOMEGA_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="vggtomega"),
        GGPT_INIT_PI3_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="pi3"),
        GGPT_INIT_PI3X_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="pi3x"),
        GGPT_INIT_H10DGA06_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="h10dga", init_model_override=h10_model06),
        GGPT_INIT_H10DGA11_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="h10dga", init_model_override=h10_model),
        GGPT_INIT_POW3R_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="pow3r"),
        GGPT_INIT_DUST3R_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="dust3r", init_model_override=dust3r_model),
        GGPT_INIT_MAST3R_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="mast3r", init_model_override=mast3r_model),
        GGPT_INIT_MAST3RSFM_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="mast3rsfm"),
        GGPT_INIT_MAPANYTHING_SC_SP: lambda name: EstimateDepthRunner("mapanything_noposes", cache_root=args.output_dir),
        GGPT_DLT_SC_SP: lambda name: ggpt_runner("ggpt_dlt"),
        GGPT_DLT_VGGTOMEGA_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="vggtomega"),
        GGPT_DLT_PI3_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="pi3"),
        GGPT_DLT_PI3X_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="pi3x"),
        GGPT_DLT_H10DGA06_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="h10dga", init_model_override=h10_model06),
        GGPT_DLT_H10DGA11_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="h10dga", init_model_override=h10_model),
        GGPT_DLT_POW3R_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="pow3r"),
        GGPT_DLT_DUST3R_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="dust3r", init_model_override=dust3r_model),
        GGPT_DLT_MAST3R_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="mast3r", init_model_override=mast3r_model),
        GGPT_DLT_MAST3RSFM_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="mast3rsfm"),
        GGPT_DLT_MAPANYTHING_SC_SP: lambda name: ggpt_runner("ggpt_dlt", init_backend="mapanything"),
        GGPT_DUMMY1_SC_SP: lambda name: ggpt_runner("ggpt_dummy"),
        GGPT_DUMMY1_PI3_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="pi3"),
        GGPT_DUMMY1_PI3X_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="pi3x"),
        GGPT_DUMMY1_H10DGA06_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="h10dga", init_model_override=h10_model06),
        GGPT_DUMMY1_H10DGA11_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="h10dga", init_model_override=h10_model),
        GGPT_DUMMY1_POW3R_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="pow3r"),
        GGPT_DUMMY1_DUST3R_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="dust3r", init_model_override=dust3r_model),
        GGPT_DUMMY1_MAST3R_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="mast3r", init_model_override=mast3r_model),
        # Was previously wired to EstimateDepthRunner("mapanything_noposes", ...), a different
        # runner class entirely (not the shared rigid-Umeyama-align-and-paste path every other
        # backbone's dummy1 uses), which made this row silently non-comparable to the rest.
        GGPT_DUMMY1_MAPANYTHING_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="mapanything"),
        GGPT_DUMMY1_VGGT_SC_SP: lambda name: ggpt_runner("ggpt_dummy", init_backend="vggtomega"),
        # 4D-DRESS only: MASt3R-dagger's own ff prediction, fused with 4D-DRESS's
        # officially-used pi3-seeded scaffold (h10dga_11's own ff-seeded scaffold is
        # never the one used for 4D-DRESS elsewhere in the paper, so pairing it with
        # h10dga_11's own scaffold, like the plain H10DGA11 row does, isn't comparable).
        GGPT_DUMMY1_H10DGA11_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="h10dga", init_model_override=h10_model, geom_init_backend_override="pi3",
        ),
        # Backbone X's own ff prediction fused with the OFFICIAL per-dataset scaffold:
        # h10dga_11-seeded for ScanNet++4/ETH3D4/T&T4/MV-dVRK, pi3-seeded for 4D-DRESS
        # (the plain dummy*_X rows self-seeded the scaffold from X's own ff instead).
        GGPT_DUMMY1_PI3_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="pi3", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY1_PI3X_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="pi3x", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY1_VGGT_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="vggtomega", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY1_MAPANYTHING_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="mapanything", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY1_PI3X_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="pi3x", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY1_VGGT_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="vggtomega", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY1_MAPANYTHING_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="mapanything", geom_init_backend_override="pi3",
        ),
        # Plain VGGT (paper's Table-1 "VGGT" row, bare init_backend="vggt") with the
        # official per-dataset scaffolds; the *_vggt_* rows above are VGGT-Omega.
        GGPT_DUMMY1_VGGTBASE_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="vggt", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY3_VGGTBASE_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="vggt", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY4_VGGTBASE_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="vggt", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY1_VGGTBASE_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy", init_backend="vggt", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY3_VGGTBASE_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="vggt", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY4_VGGTBASE_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="vggt", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY3_SC_SP: lambda name: ggpt_runner("ggpt_dummy3"),
        GGPT_DUMMY3_PI3_SC_SP: lambda name: ggpt_runner("ggpt_dummy3", init_backend="pi3"),
        GGPT_DUMMY3_PI3X_SC_SP: lambda name: ggpt_runner("ggpt_dummy3", init_backend="pi3x"),
        GGPT_DUMMY3_H10DGA06_SC_SP: lambda name: ggpt_runner("ggpt_dummy3", init_backend="h10dga", init_model_override=h10_model06),
        GGPT_DUMMY3_H10DGA11_SC_SP: lambda name: ggpt_runner("ggpt_dummy3", init_backend="h10dga", init_model_override=h10_model),
        GGPT_DUMMY3_VGGT_SC_SP: lambda name: ggpt_runner("ggpt_dummy3", init_backend="vggtomega"),
        GGPT_DUMMY3_MAPANYTHING_SC_SP: lambda name: ggpt_runner("ggpt_dummy3", init_backend="mapanything"),
        GGPT_DUMMY3_H10DGA11_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="h10dga", init_model_override=h10_model, geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY3_PI3_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="pi3", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY3_PI3X_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="pi3x", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY3_VGGT_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="vggtomega", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY3_MAPANYTHING_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="mapanything", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY3_PI3X_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="pi3x", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY3_VGGT_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="vggtomega", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY3_MAPANYTHING_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy3", init_backend="mapanything", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY4_SC_SP: lambda name: ggpt_runner("ggpt_dummy4"),
        GGPT_DUMMY4_PI3_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="pi3"),
        GGPT_DUMMY4_PI3X_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="pi3x"),
        GGPT_DUMMY4_H10DGA11_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="h10dga", init_model_override=h10_model),
        GGPT_DUMMY4_POW3R_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="pow3r"),
        GGPT_DUMMY4_DUST3R_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="dust3r", init_model_override=dust3r_model),
        GGPT_DUMMY4_MAST3R_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="mast3r", init_model_override=mast3r_model),
        GGPT_DUMMY4_MVSANYWHERE_SC_SP: lambda name: dummy4_mvsanywhere_runner(name),
        GGPT_DUMMY4_VGGT_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="vggtomega"),
        GGPT_DUMMY4_MAPANYTHING_SC_SP: lambda name: ggpt_runner("ggpt_dummy4", init_backend="mapanything"),
        GGPT_DUMMY4_H10DGA11_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="h10dga", init_model_override=h10_model, geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY4_PI3_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="pi3", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY4_PI3X_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="pi3x", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY4_VGGT_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="vggtomega", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY4_MAPANYTHING_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="mapanything", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_DUMMY4_PI3X_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="pi3x", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY4_VGGT_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="vggtomega", geom_init_backend_override="pi3",
        ),
        GGPT_DUMMY4_MAPANYTHING_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_dummy4", init_backend="mapanything", geom_init_backend_override="pi3",
        ),
        GGPT_POST: lambda name: ggpt_runner("ggpt_post"),
        GGPT_MASKONLY_PI3_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="pi3", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_MASKONLY_PI3X_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="pi3x", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_MASKONLY_VGGTBASE_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="vggt", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_MASKONLY_MAPANYTHING_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="mapanything", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_MASKONLY_H10DGA11_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="h10dga", init_model_override=ensure_h10dga11_model(),
        ),
        GGPT_MASKONLY_PI3_SC_SP: lambda name: ggpt_runner("ggpt_maskonly", init_backend="pi3"),
        GGPT_MASKONLY_PI3X_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="pi3x", geom_init_backend_override="pi3",
        ),
        GGPT_MASKONLY_VGGTBASE_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="vggt", geom_init_backend_override="pi3",
        ),
        GGPT_MASKONLY_MAPANYTHING_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="mapanything", geom_init_backend_override="pi3",
        ),
        GGPT_MASKONLY_H10DGA11_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_maskonly", init_backend="h10dga", init_model_override=ensure_h10dga11_model(), geom_init_backend_override="pi3",
        ),
        GGPT_POST_PI3_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="pi3", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_POST_PI3X_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="pi3x", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_POST_VGGTBASE_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="vggt", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_POST_VGGTOMEGA_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="vggtomega", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_POST_MAPANYTHING_H10SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="mapanything", geom_init_backend_override="h10dga", geom_init_backend_model_override=ensure_h10dga11_model(),
        ),
        GGPT_POST_PI3X_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="pi3x", geom_init_backend_override="pi3",
        ),
        GGPT_POST_VGGTBASE_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="vggt", geom_init_backend_override="pi3",
        ),
        GGPT_POST_VGGTOMEGA_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="vggtomega", geom_init_backend_override="pi3",
        ),
        GGPT_POST_MAPANYTHING_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="mapanything", geom_init_backend_override="pi3",
        ),
        GGPT_POST_H10DGA11_PI3SCAFFOLD_SC_SP: lambda name: ggpt_runner(
            "ggpt_post", init_backend="h10dga", init_model_override=ensure_h10dga11_model(), geom_init_backend_override="pi3",
        ),
        GGPT_POST_PI3_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="pi3"),
        GGPT_POST_PI3X_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="pi3x"),
        GGPT_POST_H10DGA06_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="h10dga", init_model_override=h10_model06),
        GGPT_POST_H10DGA11_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="h10dga", init_model_override=h10_model),
        GGPT_POST_POW3R_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="pow3r"),
        GGPT_POST_DUST3R_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="dust3r", init_model_override=dust3r_model),
        GGPT_POST_MAST3R_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="mast3r", init_model_override=mast3r_model),
        GGPT_POST_MAST3RSFM_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="mast3rsfm"),
        GGPT_POST_MAPANYTHING_SC_SP: lambda name: ggpt_runner("ggpt_post", init_backend="mapanything"),
        PI3X_WITH_DLT_CAMS_AND_POINTS_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="pi3x_with_dlt_cams_and_points"),
        PI3X_WITH_PI3X_DLT_CAMS_SC_SP: lambda name: ggpt_runner("ggpt_init", init_backend="pi3x_with_pi3x_dlt_cams"),
        OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP: lambda name: firstpass_runner(name, model=h10_model, ggpt_init_backend="vggt", ggpt_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP: lambda name: firstpass_runner(name, model=h10_model, ggpt_init_backend="pi3", ggpt_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP: lambda name: firstpass_runner(name, model=h10_model, ggpt_init_backend="pi3x", ggpt_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP: lambda name: firstpass_runner(name, model=h10_model, ggpt_init_backend="h10dga", ggpt_init_model_override=h10_model),
        OURS_H10DGA06_GGPT_DLT_H10DGA06_FIRSTPASS_SC_SP: lambda name: firstpass_runner(name, model=h10_model06, ggpt_init_backend="h10dga", ggpt_init_model_override=h10_model06),
        OURS_H10DGA11_GGPT_DLT_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="vggt", bootstrap_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_PI3_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="pi3", bootstrap_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="pi3x", bootstrap_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="h10dga", bootstrap_init_model_override=h10_model06),
        OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="h10dga", bootstrap_init_model_override=h10_model),
        OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="pow3r", bootstrap_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="dust3r", bootstrap_init_model_override=dust3r_model),
        OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="mast3r", bootstrap_init_model_override=mast3r_model),
        OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP: lambda name: secondpass_runner(name, model=h10_model, bootstrap_init_backend="mapanything", bootstrap_init_model_override=None),
        OURS_H10DGA11_GGPT_DLT_MAST3RSFM_SC_SP: lambda name: secondpass_runner(name, model=ensure_h10dga11_model(), bootstrap_init_backend="mast3rsfm", bootstrap_init_model_override=None),
        OURS_H10DGA06_GGPT_DLT_H10DGA06_SC_SP: lambda name: secondpass_runner(name, model=h10_model06, bootstrap_init_backend="h10dga", bootstrap_init_model_override=h10_model06),
        OURS_H05DGA09_GGPT_DLT_PI3X_SC_SP: lambda name: secondpass_runner(name, model=h05_model09, bootstrap_init_backend="pi3x", bootstrap_init_model_override=None),
        OURS_H05DGA09_GGPT_DLT_H05DGA09_SC_SP: lambda name: secondpass_runner(name, model=h05_model09, bootstrap_init_backend="h10dga", bootstrap_init_model_override=h05_model09),
    }

    runners: Dict[str, ModelRunner] = {}
    for effective_name, resolved_name in effective_methods.items():
        builder = runner_builders.get(resolved_name)
        if builder is not None:
            runners[effective_name] = builder(effective_name)
            continue
        conditioned = conditioned_specs[effective_name]
        if conditioned is not None:
            source_backend, conditioning_mode = conditioned
            runners[effective_name] = conditioned_mapanything_runner(
                effective_name,
                source_backend=source_backend,
                conditioning_mode=conditioning_mode,
            )
            continue
        conditioned_pow3r = conditioned_pow3r_specs[effective_name]
        if conditioned_pow3r is not None:
            source_backend, conditioning_mode = conditioned_pow3r
            runners[effective_name] = conditioned_pow3r_runner(
                effective_name,
                source_backend=source_backend,
                conditioning_mode=conditioning_mode,
                final_dga_mode="free",
                dlt_anchor_weight=0.0,
            )
            continue
        conditioned_pow3r_anchored = conditioned_pow3r_anchored_specs[effective_name]
        if conditioned_pow3r_anchored is not None:
            source_backend, conditioning_mode = conditioned_pow3r_anchored
            runners[effective_name] = conditioned_pow3r_runner(
                effective_name,
                source_backend=source_backend,
                conditioning_mode=conditioning_mode,
                final_dga_mode="fixed",
                dlt_anchor_weight=anchor_weight,
            )
            continue
        conditioned_mvsanywhere = conditioned_mvsanywhere_specs[effective_name]
        if conditioned_mvsanywhere is not None:
            runners[effective_name] = conditioned_mvsanywhere_runner(
                effective_name,
                source_backend=conditioned_mvsanywhere,
            )
            continue
        conditioned_capa = conditioned_capa_specs[effective_name]
        if conditioned_capa is not None:
            backbone, tuning_mode, source_backend, preserve_prior_pixels = conditioned_capa
            runners[effective_name] = capa_runner(
                effective_name,
                backbone=backbone,
                tuning_mode=tuning_mode,
                source_backend=source_backend,
                preserve_prior_pixels=preserve_prior_pixels,
            )
            continue
        omnidc_source = omnidc_specs[effective_name]
        if omnidc_source is not None:
            source_backend, preserve_prior_pixels = omnidc_source
            runners[effective_name] = omnidc_runner(
                effective_name,
                source_backend=source_backend,
                preserve_prior_pixels=preserve_prior_pixels,
            )
            continue
        marigolddc_source = marigolddc_specs[effective_name]
        if marigolddc_source is not None:
            source_backend, preserve_prior_pixels = marigolddc_source
            runners[effective_name] = marigolddc_runner(
                effective_name,
                source_backend=source_backend,
                preserve_prior_pixels=preserve_prior_pixels,
            )
            continue
        raise KeyError(f"No H16 runner builder for resolved method {resolved_name!r}")

    print(f"[h16] output_dir={args.output_dir}")
    print(f"[h16] dataset={args.dataset} dga_niter={args.dga_niter}")
    print(f"[h16] protocol_variant={args.protocol_variant} suffix={protocol_suffix}")
    if romav2_fullres_matching:
        print("[h16] romav2_fullres_matching=1")
    print(f"[h16] ba_camera_type={runner_ba_camera_type} ba_shared_camera={int(runner_ba_shared_camera)}")
    if dlt_reproj_decile is not None or match_cycle_decile is not None or match_score_decile is not None:
        dlt_reproj_str = "None" if dlt_reproj_min is None else f"{dlt_reproj_min:.1f}"
        match_cycle_str = "None" if match_cycle_min is None else f"{match_cycle_min:.1f}"
        match_score_str = "None" if match_score_min is None else f"{match_score_min:.1f}"
        print(
            "[h16] thresholds="
            f"dlt_reproj>{dlt_reproj_str} "
            f"match_cycle>{match_cycle_str} "
            f"match_score>{match_score_str}"
        )
    if abs(anchor_weight - 3.0) >= 1e-12:
        print(f"[h16] anchor_weight={format(anchor_weight, 'g')}")
    if bool(args.freecam):
        print("[h16] final_dga_cameras=free")
    if bool(args.gtpts_at_dlt):
        print("[h16] gtpts_at_dlt=1")
    if bool(args.gt_sfm_geo_input):
        print("[h16] gt_sfm_geo_input=1")
    if pi3x_ckpt is not None:
        print(f"[h16] pi3x_ckpt={pi3x_ckpt} tag={pi3x_ckpt_tag}")
    if str(args.scene_ordinals).strip():
        print(f"[h16] scene_ordinals={args.scene_ordinals}")
    print("[h16] methods:")
    for idx, name in enumerate(methods, start=1):
        effective = requested_to_effective[name]
        if effective == name:
            print(f"  {idx:02d}. {name}")
        else:
            print(f"  {idx:02d}. {name}  [effective={effective}]")

    if args.photos is not None:
        from scripts.reconstruct_scaffold3d import predict_photos
        runner, = runners.values()
        try:
            predict_photos(runner, args.photos, Path(args.output_dir))
        finally:
            runner.close()
        return 0

    run_eval(
        models=list(effective_methods.keys()),
        runners=runners,
        datasets=[str(args.dataset)],
        root_base=str(args.root_base),
        output_dir=args.output_dir,
        skip_existing=bool(args.skip_existing),
        device=device,
        stream_rerun=False,
        pi3x_checkpoint=pi3x_ckpt,
        scaffold3d_checkpoint=h10_model._checkpoint_path if h10_model is not None else None,
        shared_eval_mask_mode=str(args.shared_eval_mask_mode),
        shared_eval_mask_stride=int(args.shared_eval_mask_stride),
        eval_preprocess=str(args.eval_preprocess),
    )
    print(f"[done] output_dir={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
