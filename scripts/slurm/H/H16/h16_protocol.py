from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class H16ProtocolSpec:
    suffix: str
    ba_camera_type: str
    ba_shared_camera: bool

    def row(self, stem: str) -> str:
        if str(stem).endswith(self.suffix):
            raise AssertionError(f"Pass the base row stem, not a pre-suffixed row: {stem}")
        return f"{stem}{self.suffix}"

    def runner_kwargs(self) -> dict[str, object]:
        return {
            "ba_camera_type": str(self.ba_camera_type),
            "ba_shared_camera": bool(self.ba_shared_camera),
        }


SC_SP_PROTOCOL = H16ProtocolSpec(
    suffix="__SC_SP",
    ba_camera_type="SIMPLE_PINHOLE",
    ba_shared_camera=True,
)

FULLRES_ROMAV2_PROTOCOL = H16ProtocolSpec(
    suffix="__FullResROMAv2",
    ba_camera_type="SIMPLE_PINHOLE",
    ba_shared_camera=True,
)

H16_PROTOCOL_VARIANTS = {
    "sc_sp": SC_SP_PROTOCOL,
    "fullres_romav2": FULLRES_ROMAV2_PROTOCOL,
}


def h16_protocol_variant(name: str) -> H16ProtocolSpec:
    key = str(name).strip().lower()
    try:
        return H16_PROTOCOL_VARIANTS[key]
    except KeyError as exc:
        raise ValueError(
            f"Unknown H16 protocol_variant={name!r}; expected one of {sorted(H16_PROTOCOL_VARIANTS)}"
        ) from exc

H16_CKPT = "weights/scaffold3d.safetensors"
H16_H10DGA06_CKPT = "logs/mast3r/H10v4_06_ggptsfm_dlt_knownintr_60.002/checkpoint-final.pth"
H16_H05DGA09_CKPT = "logs/mast3r/H05v4_09_add_gt050_predscale.002/checkpoint-final.pth"
H16_MAST3R_OFFICIAL_CKPT = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
H16_DUST3R_OFFICIAL_CKPT = "checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
H16_H05DGA09_SCORE_VARIANT = "cache_default"
H16_REPORT_EXTRA_SOURCE_ROOTS = [
    # The main H16 row source. It must be in the checked-in list: run_h16_local
    # rebuilds pass only their own output root as the requested root, and a
    # rebuild without this root silently drops most of the report
    # (happened 2026-07-13 with the pi3xft eval rebuild).
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_main_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_h10dga06_currentsetup_compare_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_h10dga06_currentsetup_compare_rest_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_h05dga09_main5_20260502",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_main2view_20260502",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_threshold_all_566_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_threshold_all_677_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_threshold_all_788_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_tandt_anchor_full_20260502",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_freecam_anchor10_main2_20260502",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_pi3x_main3_20260502",
    # Clariden Pi3X-finetune rows (__pi3xft-<tag>); missing roots are skipped.
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/pi3xft_main5_20260713",
]
H16_DEFAULT_ROOT_BASE = "datasets/ggpt_datasets"
H16_DEFAULT_DATASETS = [
    "scannetpp_4",
    "eth3d_4",
    "tandt_4",
    "4ddress",
    "mvdvrk",
    "dexycb_lt2m_4a",
    "egobody_exo",
]
H16_AVG5_DATASETS = ["scannetpp_4", "eth3d_4", "tandt_4", "4ddress", "mvdvrk"]
H16_REPORT_EXTRA_DATASETS = [
    "dexycb_lt2m_4b",
    "dexycb_lt2m_4c",
    "dexycb_lt2m_8",
    "scannetpp_2",
    "eth3d_2",
    "tandt_2",
    "4ddress_2",
    "mvdvrk_2",
    "scannetpp_8",
    "eth3d_8",
    "tandt_8",
    "scannetpp_16",
    "eth3d_16",
    "tandt_16",
]


GGPT_INIT_SC_SP = SC_SP_PROTOCOL.row("ggpt_init")
GGPT_INIT_VGGTOMEGA_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_vggtomega")
GGPT_INIT_PI3_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_pi3")
GGPT_INIT_PI3X_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_pi3x")
GGPT_INIT_H10DGA06_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_h10dga_06")
GGPT_INIT_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_h10dga_11")
GGPT_INIT_POW3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_pow3r")
GGPT_INIT_DUST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_dust3r")
GGPT_INIT_MAST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_mast3r")
GGPT_INIT_MAST3RSFM_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_mast3rsfm")

GGPT_DLT_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt")
GGPT_DLT_VGGTOMEGA_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_vggtomega")
GGPT_DLT_PI3_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_pi3")
GGPT_DLT_PI3X_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_pi3x")
GGPT_DLT_H10DGA06_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_h10dga_06")
GGPT_DLT_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_h10dga_11")
GGPT_DLT_POW3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_pow3r")
GGPT_DLT_DUST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_dust3r")
GGPT_DLT_MAST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_mast3r")
GGPT_DLT_MAST3RSFM_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_mast3rsfm")

GGPT_DUMMY1_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1")
GGPT_DUMMY1_PI3_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_pi3")
GGPT_DUMMY1_PI3X_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_pi3x")
GGPT_DUMMY1_H10DGA06_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_h10dga_06")
GGPT_DUMMY1_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_h10dga_11")
GGPT_DUMMY1_POW3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_pow3r")
GGPT_DUMMY1_DUST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_dust3r")
GGPT_DUMMY1_MAST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_mast3r")
GGPT_DUMMY1_VGGT_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_vggt")
# MASt3R-dagger (h10dga_11) ff prediction paired with 4D-DRESS's officially-used
# pi3-seeded scaffold (not h10dga_11's own, which is never used for 4D-DRESS elsewhere).
GGPT_DUMMY1_H10DGA11_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_h10dga_11_pi3scaffold")
# Same idea, generalized: pair backbone X's own raw ff prediction with the h10dga_11
# scaffold (the officially-used scaffold for ScanNet++4/ETH3D4/T&T4/MV-dVRK), instead
# of a scaffold self-seeded from X's own ff (which is what plain dummy1/3/4_X used).
GGPT_DUMMY1_PI3_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_pi3_h10scaffold")
GGPT_DUMMY1_PI3X_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_pi3x_h10scaffold")
GGPT_DUMMY1_VGGT_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_vggt_h10scaffold")
GGPT_DUMMY1_MAPANYTHING_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_mapanything_h10scaffold")
# Same idea for 4D-DRESS specifically: pair backbone X's own ff with the pi3-seeded
# scaffold that's officially used for 4D-DRESS (Pi3 itself needs no override here).
GGPT_DUMMY1_PI3X_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_pi3x_pi3scaffold")
GGPT_DUMMY1_VGGT_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_vggt_pi3scaffold")
GGPT_DUMMY1_MAPANYTHING_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_mapanything_pi3scaffold")
# Plain VGGT (paper's "VGGT" row, bare init_backend="vggt") — the *_vggt_* dummy rows
# above are VGGT-Omega (init_backend="vggtomega"), which Frano judged an unfair
# comparison point (much stronger priors/data scale); these are the fair-variant rows.
GGPT_DUMMY1_VGGTBASE_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_vggtbase_h10scaffold")
GGPT_DUMMY3_VGGTBASE_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_vggtbase_h10scaffold")
GGPT_DUMMY4_VGGTBASE_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_vggtbase_h10scaffold")
GGPT_DUMMY1_VGGTBASE_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_vggtbase_pi3scaffold")
GGPT_DUMMY3_VGGTBASE_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_vggtbase_pi3scaffold")
GGPT_DUMMY4_VGGTBASE_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_vggtbase_pi3scaffold")

GGPT_DUMMY3_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3")
GGPT_DUMMY3_PI3_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_pi3")
GGPT_DUMMY3_PI3X_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_pi3x")
GGPT_DUMMY3_H10DGA06_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_h10dga_06")
GGPT_DUMMY3_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_h10dga_11")
GGPT_DUMMY3_VGGT_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_vggt")
GGPT_DUMMY3_MAPANYTHING_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_mapanything")
GGPT_DUMMY3_H10DGA11_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_h10dga_11_pi3scaffold")
GGPT_DUMMY3_PI3_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_pi3_h10scaffold")
GGPT_DUMMY3_PI3X_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_pi3x_h10scaffold")
GGPT_DUMMY3_VGGT_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_vggt_h10scaffold")
GGPT_DUMMY3_MAPANYTHING_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_mapanything_h10scaffold")
GGPT_DUMMY3_PI3X_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_pi3x_pi3scaffold")
GGPT_DUMMY3_VGGT_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_vggt_pi3scaffold")
GGPT_DUMMY3_MAPANYTHING_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy3_mapanything_pi3scaffold")

GGPT_DUMMY4_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4")
GGPT_DUMMY4_PI3_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_pi3")
GGPT_DUMMY4_PI3X_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_pi3x")
GGPT_DUMMY4_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_h10dga_11")
GGPT_DUMMY4_POW3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_pow3r")
GGPT_DUMMY4_DUST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_dust3r")
GGPT_DUMMY4_MAST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_mast3r")
GGPT_DUMMY4_MVSANYWHERE_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_mvsanywhere")
GGPT_DUMMY4_VGGT_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_vggt")
GGPT_DUMMY4_MAPANYTHING_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_mapanything")
GGPT_DUMMY4_H10DGA11_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_h10dga_11_pi3scaffold")
GGPT_DUMMY4_PI3_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_pi3_h10scaffold")
GGPT_DUMMY4_PI3X_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_pi3x_h10scaffold")
GGPT_DUMMY4_VGGT_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_vggt_h10scaffold")
GGPT_DUMMY4_MAPANYTHING_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_mapanything_h10scaffold")
GGPT_DUMMY4_PI3X_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_pi3x_pi3scaffold")
GGPT_DUMMY4_VGGT_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_vggt_pi3scaffold")
GGPT_DUMMY4_MAPANYTHING_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy4_mapanything_pi3scaffold")

GGPT_MASKONLY_PI3_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_pi3_h10scaffold")
GGPT_MASKONLY_PI3X_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_pi3x_h10scaffold")
GGPT_MASKONLY_VGGTBASE_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_vggtbase_h10scaffold")
GGPT_MASKONLY_MAPANYTHING_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_mapanything_h10scaffold")
GGPT_MASKONLY_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_h10dga_11")
GGPT_MASKONLY_PI3_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_pi3")
GGPT_MASKONLY_PI3X_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_pi3x_pi3scaffold")
GGPT_MASKONLY_VGGTBASE_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_vggtbase_pi3scaffold")
GGPT_MASKONLY_MAPANYTHING_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_mapanything_pi3scaffold")
GGPT_MASKONLY_H10DGA11_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_maskonly_h10dga_11_pi3scaffold")

GGPT_POST_PI3_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_pi3_h10scaffold")
GGPT_POST_PI3X_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_pi3x_h10scaffold")
GGPT_POST_VGGTBASE_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_vggtbase_h10scaffold")
GGPT_POST_VGGTOMEGA_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_vggtomega_h10scaffold")
GGPT_POST_MAPANYTHING_H10SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_mapanything_h10scaffold")
GGPT_POST_PI3X_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_pi3x_pi3scaffold")
GGPT_POST_VGGTBASE_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_vggtbase_pi3scaffold")
GGPT_POST_VGGTOMEGA_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_vggtomega_pi3scaffold")
GGPT_POST_MAPANYTHING_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_mapanything_pi3scaffold")
GGPT_POST_H10DGA11_PI3SCAFFOLD_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_h10dga_11_pi3scaffold")

GGPT_POST = "ggpt_post"
GGPT_POST_PI3_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_pi3")
GGPT_POST_PI3X_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_pi3x")
GGPT_POST_H10DGA06_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_h10dga_06")
GGPT_POST_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_h10dga_11")
GGPT_POST_POW3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_pow3r")
GGPT_POST_DUST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_dust3r")
GGPT_POST_MAST3R_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_mast3r")
GGPT_POST_MAST3RSFM_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_mast3rsfm")

GGPT_INIT_MAPANYTHING_SC_SP = SC_SP_PROTOCOL.row("ggpt_init_mapanything")
GGPT_DLT_MAPANYTHING_SC_SP = SC_SP_PROTOCOL.row("ggpt_dlt_mapanything")
GGPT_DUMMY1_MAPANYTHING_SC_SP = SC_SP_PROTOCOL.row("ggpt_dummy1_mapanything")
GGPT_POST_MAPANYTHING_SC_SP = SC_SP_PROTOCOL.row("ggpt_post_mapanything")

H16_MAPANYTHING_CONDITIONED_SOURCES = (
    "vggt",
    "mapanything",
    "pi3",
    "pi3x",
    "h10dga_11",
)
H16_MAPANYTHING_CONDITIONED_MODES = (
    "cams",
    "cams_and_points",
)
H16_MAPANYTHING_CONDITIONED_METHODS = [
    SC_SP_PROTOCOL.row(f"mapanything__ggpt_dlt_{source}__{mode}")
    for source in H16_MAPANYTHING_CONDITIONED_SOURCES
    for mode in H16_MAPANYTHING_CONDITIONED_MODES
]
# Pi3X conditioned on an EXTERNAL scaffold (the ours-scaffold prior), unlike
# pi3x_with_* whose scaffold is chained from Pi3X's own feedforward. Added so
# the paper's "same dataset-specific SfM scaffold" protocol holds for Pi3X too
# (2026-07-14, Frano). The paper's per-dataset scaffold config (decoded from
# the tab:main numbers, matches conditioned Pow3R): scannetpp_4/eth3d_4/
# tandt_4 = h10dga_11 prior + 6/7/7 thresholds; 4ddress = pi3 prior,
# unthresholded; mvdvrk = h10dga_11 prior, unthresholded.
# cams_and_points_frozencams = eval-time camera freezing: Pi3X has no upstream
# option to keep conditioning cameras fixed, so the runner recomposes the
# predicted geometry with the input scaffold cameras (see ConditionedPi3XRunner).
H16_PI3X_SCAFFOLDCOND_SOURCES = ("h10dga_11", "pi3")
H16_PI3X_SCAFFOLDCOND_MODES = ("cams", "cams_and_points", "cams_and_points_frozencams")
H16_PI3X_SCAFFOLDCOND_METHODS = [
    SC_SP_PROTOCOL.row(f"pi3x__ggpt_dlt_{source}__{mode}")
    for source in H16_PI3X_SCAFFOLDCOND_SOURCES
    for mode in H16_PI3X_SCAFFOLDCOND_MODES
]
PI3X_SCAFCOND_CAMS_SC_SP = SC_SP_PROTOCOL.row("pi3x__ggpt_dlt_h10dga_11__cams")
PI3X_SCAFCOND_CAMS_POINTS_SC_SP = SC_SP_PROTOCOL.row("pi3x__ggpt_dlt_h10dga_11__cams_and_points")
PI3X_SCAFCOND_PI3_CAMS_SC_SP = SC_SP_PROTOCOL.row("pi3x__ggpt_dlt_pi3__cams")
PI3X_SCAFCOND_PI3_CAMS_POINTS_SC_SP = SC_SP_PROTOCOL.row("pi3x__ggpt_dlt_pi3__cams_and_points")
PI3X_SCAFCOND_FROZEN_SC_SP = SC_SP_PROTOCOL.row("pi3x__ggpt_dlt_h10dga_11__cams_and_points_frozencams")
PI3X_SCAFCOND_PI3_FROZEN_SC_SP = SC_SP_PROTOCOL.row("pi3x__ggpt_dlt_pi3__cams_and_points_frozencams")
H16_POW3R_CONDITIONED_SOURCES = (
    "vggt",
    "mapanything",
    "pi3",
    "pi3x",
    "pow3r",
    "h10dga_11",
)
H16_POW3R_CONDITIONED_MODES = (
    "cams",
    "points",
    "cams_and_points",
)
H16_POW3R_CONDITIONED_METHODS = [
    SC_SP_PROTOCOL.row(f"pow3r__ggpt_dlt_{source}__{mode}")
    for source in H16_POW3R_CONDITIONED_SOURCES
    for mode in H16_POW3R_CONDITIONED_MODES
]
H16_POW3R_ANCHORED_DGA_METHODS = [
    SC_SP_PROTOCOL.row(f"pow3r_anchored_dga__ggpt_dlt_{source}__{mode}")
    for source in H16_POW3R_CONDITIONED_SOURCES
    for mode in H16_POW3R_CONDITIONED_MODES
]
H16_MVSANYWHERE_CONDITIONED_SOURCES = (
    "vggt",
    "pi3",
    "pi3x",
    "h10dga_11",
)
H16_MVSANYWHERE_CONDITIONED_METHODS = [
    SC_SP_PROTOCOL.row(f"mvsanywhere__ggpt_dlt_{source}")
    for source in H16_MVSANYWHERE_CONDITIONED_SOURCES
]
H16_CAPA_BACKBONES = (
    "vggt",
    "moge",
    "unidepth",
)
H16_CAPA_TUNING_MODES = (
    "lora",
    "vpt",
)
H16_CAPA_SOURCES = (
    "vggt",
    "pi3",
    "pi3x",
    "h10dga_11",
)
H16_CAPA_METHODS = [
    SC_SP_PROTOCOL.row(
        f"capa_{backbone}_{tuning_mode}__ggpt_dlt"
        if source == "vggt"
        else f"capa_{backbone}_{tuning_mode}__ggpt_dlt_{source}"
    )
    for backbone in H16_CAPA_BACKBONES
    for tuning_mode in H16_CAPA_TUNING_MODES
    for source in H16_CAPA_SOURCES
]
H16_CAPA_PP_METHODS = [
    SC_SP_PROTOCOL.row(
        f"capa_{backbone}_{tuning_mode}_pp__ggpt_dlt"
        if source == "vggt"
        else f"capa_{backbone}_{tuning_mode}_pp__ggpt_dlt_{source}"
    )
    for backbone in H16_CAPA_BACKBONES
    for tuning_mode in H16_CAPA_TUNING_MODES
    for source in H16_CAPA_SOURCES
]
H16_OMNIDC_SOURCES = (
    "vggt",
    "pi3",
    "pi3x",
    "h10dga_11",
)
H16_OMNIDC_METHODS = [
    SC_SP_PROTOCOL.row(
        "omnidc__ggpt_dlt"
        if source == "vggt"
        else f"omnidc__ggpt_dlt_{source}"
    )
    for source in H16_OMNIDC_SOURCES
]
H16_OMNIDC_PP_METHODS = [
    SC_SP_PROTOCOL.row(
        "omnidc_pp__ggpt_dlt"
        if source == "vggt"
        else f"omnidc_pp__ggpt_dlt_{source}"
    )
    for source in H16_OMNIDC_SOURCES
]
H16_MARIGOLDDC_SOURCES = (
    "vggt",
    "pi3",
    "pi3x",
    "h10dga_11",
)
H16_MARIGOLDDC_METHODS = [
    SC_SP_PROTOCOL.row(
        "marigolddc__ggpt_dlt"
        if source == "vggt"
        else f"marigolddc__ggpt_dlt_{source}"
    )
    for source in H16_MARIGOLDDC_SOURCES
]
H16_MARIGOLDDC_PP_METHODS = [
    SC_SP_PROTOCOL.row(
        "marigolddc_pp__ggpt_dlt"
        if source == "vggt"
        else f"marigolddc_pp__ggpt_dlt_{source}"
    )
    for source in H16_MARIGOLDDC_SOURCES
]
PI3X_WITH_DLT_CAMS_AND_POINTS_SC_SP = SC_SP_PROTOCOL.row("pi3x_with_dlt_cams_and_points")
PI3X_WITH_PI3X_DLT_CAMS_SC_SP = SC_SP_PROTOCOL.row("pi3x_with_pi3x_dlt_cams")

OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt__firstpass")
OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_pi3__firstpass")
OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_pi3x__firstpass")
OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_h10dga_11__firstpass")

OURS_H10DGA11_GGPT_DLT_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt")
OURS_H10DGA11_GGPT_DLT_PI3_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_pi3")
OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_pi3x")
OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_h10dga_06")
OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_h10dga_11")
OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_pow3r")
OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_dust3r")
OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_mast3r")
OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_mapanything")
OURS_H10DGA11_GGPT_DLT_MAST3RSFM_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_11__ggpt_dlt_mast3rsfm")
POW3R_GGPT_DLT_SC_SP = SC_SP_PROTOCOL.row("pow3r__ggpt_dlt")
POW3R_GGPT_DLT_PI3X_SC_SP = SC_SP_PROTOCOL.row("pow3r__ggpt_dlt_pi3x")
POW3R_GGPT_DLT_POW3R_SC_SP = SC_SP_PROTOCOL.row("pow3r__ggpt_dlt_pow3r")
POW3R_GGPT_DLT_H10DGA11_SC_SP = SC_SP_PROTOCOL.row("pow3r__ggpt_dlt_h10dga_11")
H16_QUARANTINED_POW3R_LEGACY_ROWS = [
    POW3R_GGPT_DLT_SC_SP,
    POW3R_GGPT_DLT_PI3X_SC_SP,
    POW3R_GGPT_DLT_POW3R_SC_SP,
    POW3R_GGPT_DLT_H10DGA11_SC_SP,
]

OURS_H10DGA06_GGPT_DLT_H10DGA06_FIRSTPASS_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_06__ggpt_dlt_h10dga_06__firstpass")
OURS_H10DGA06_GGPT_DLT_H10DGA06_SC_SP = SC_SP_PROTOCOL.row("ours_h10dga_06__ggpt_dlt_h10dga_06")
OURS_H05DGA09_GGPT_DLT_PI3X_SC_SP = SC_SP_PROTOCOL.row("ours_h05dga_09__ggpt_dlt_pi3x")
OURS_H05DGA09_GGPT_DLT_H05DGA09_SC_SP = SC_SP_PROTOCOL.row("ours_h05dga_09__ggpt_dlt_h05dga_09")

H16_METHODS = [
    GGPT_INIT_SC_SP,
    GGPT_INIT_VGGTOMEGA_SC_SP,
    GGPT_INIT_PI3_SC_SP,
    GGPT_INIT_PI3X_SC_SP,
    GGPT_INIT_H10DGA06_SC_SP,
    GGPT_INIT_H10DGA11_SC_SP,
    GGPT_INIT_POW3R_SC_SP,
    GGPT_INIT_DUST3R_SC_SP,
    GGPT_INIT_MAST3R_SC_SP,
    GGPT_INIT_MAST3RSFM_SC_SP,
    GGPT_INIT_MAPANYTHING_SC_SP,
    GGPT_DLT_SC_SP,
    GGPT_DLT_VGGTOMEGA_SC_SP,
    GGPT_DLT_PI3_SC_SP,
    GGPT_DLT_PI3X_SC_SP,
    GGPT_DLT_H10DGA06_SC_SP,
    GGPT_DLT_H10DGA11_SC_SP,
    GGPT_DLT_POW3R_SC_SP,
    GGPT_DLT_DUST3R_SC_SP,
    GGPT_DLT_MAST3R_SC_SP,
    GGPT_DLT_MAST3RSFM_SC_SP,
    GGPT_DLT_MAPANYTHING_SC_SP,
    GGPT_DUMMY1_SC_SP,
    GGPT_DUMMY1_PI3_SC_SP,
    GGPT_DUMMY1_PI3X_SC_SP,
    GGPT_DUMMY1_H10DGA06_SC_SP,
    GGPT_DUMMY1_H10DGA11_SC_SP,
    GGPT_DUMMY1_POW3R_SC_SP,
    GGPT_DUMMY1_DUST3R_SC_SP,
    GGPT_DUMMY1_MAST3R_SC_SP,
    GGPT_DUMMY1_MAPANYTHING_SC_SP,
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
    GGPT_DUMMY3_SC_SP,
    GGPT_DUMMY3_PI3_SC_SP,
    GGPT_DUMMY3_PI3X_SC_SP,
    GGPT_DUMMY3_H10DGA06_SC_SP,
    GGPT_DUMMY3_H10DGA11_SC_SP,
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
    GGPT_DUMMY4_SC_SP,
    GGPT_DUMMY4_PI3_SC_SP,
    GGPT_DUMMY4_PI3X_SC_SP,
    GGPT_DUMMY4_H10DGA11_SC_SP,
    GGPT_DUMMY4_POW3R_SC_SP,
    GGPT_DUMMY4_DUST3R_SC_SP,
    GGPT_DUMMY4_MAST3R_SC_SP,
    GGPT_DUMMY4_MVSANYWHERE_SC_SP,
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
    GGPT_POST,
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
    GGPT_POST_PI3_SC_SP,
    GGPT_POST_PI3X_SC_SP,
    GGPT_POST_H10DGA06_SC_SP,
    GGPT_POST_H10DGA11_SC_SP,
    GGPT_POST_POW3R_SC_SP,
    GGPT_POST_DUST3R_SC_SP,
    GGPT_POST_MAST3R_SC_SP,
    GGPT_POST_MAST3RSFM_SC_SP,
    GGPT_POST_MAPANYTHING_SC_SP,
    PI3X_WITH_DLT_CAMS_AND_POINTS_SC_SP,
    PI3X_WITH_PI3X_DLT_CAMS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP,
    OURS_H10DGA06_GGPT_DLT_H10DGA06_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_SC_SP,
    OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP,
    OURS_H10DGA06_GGPT_DLT_H10DGA06_SC_SP,
]
H16_OPTIONAL_METHODS = [
    *H16_PI3X_SCAFFOLDCOND_METHODS,
    OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_PI3_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP,
    OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAST3RSFM_SC_SP,
    OURS_H05DGA09_GGPT_DLT_PI3X_SC_SP,
    OURS_H05DGA09_GGPT_DLT_H05DGA09_SC_SP,
    *H16_CAPA_METHODS,
    *H16_CAPA_PP_METHODS,
    *H16_OMNIDC_METHODS,
    *H16_OMNIDC_PP_METHODS,
    *H16_MARIGOLDDC_METHODS,
    *H16_MARIGOLDDC_PP_METHODS,
    *H16_MAPANYTHING_CONDITIONED_METHODS,
    *H16_POW3R_CONDITIONED_METHODS,
    *H16_POW3R_ANCHORED_DGA_METHODS,
    *H16_MVSANYWHERE_CONDITIONED_METHODS,
]
H16_REPORT_OPTIONAL_METHODS = [
    OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP,
    OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP,
    OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP,
    f"{OURS_H10DGA11_GGPT_DLT_SC_SP}__dltreproj6__matchcycle7__matchscore7",
    f"{OURS_H10DGA11_GGPT_DLT_PI3_SC_SP}__dltreproj6__matchcycle7__matchscore7",
    f"{OURS_H10DGA11_GGPT_DLT_H10DGA06_SC_SP}__dltreproj6__matchcycle7__matchscore7",
    f"{OURS_H10DGA11_GGPT_DLT_POW3R_SC_SP}__dltreproj6__matchcycle7__matchscore7",
    f"{OURS_H10DGA11_GGPT_DLT_DUST3R_SC_SP}__dltreproj6__matchcycle7__matchscore7",
    f"{OURS_H10DGA11_GGPT_DLT_MAST3R_SC_SP}__dltreproj6__matchcycle7__matchscore7",
    f"{OURS_H10DGA11_GGPT_DLT_MAPANYTHING_SC_SP}__dltreproj6__matchcycle7__matchscore7",
    f"{OURS_H10DGA11_GGPT_DLT_PI3_SC_SP}__dltreproj6__matchcycle7__matchscore7__anchor10",
    f"{OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP}__dltreproj6__matchcycle7__matchscore7__anchor10",
    f"{OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP}__dltreproj6__matchcycle7__matchscore7__anchor100",
    OURS_H05DGA09_GGPT_DLT_PI3X_SC_SP,
    f"{OURS_H05DGA09_GGPT_DLT_H05DGA09_SC_SP}__dltreproj6__matchcycle7__matchscore7",
]
H16_SUPPORTED_METHODS = H16_METHODS + H16_OPTIONAL_METHODS

H16_METHODS_CSV = ",".join(H16_METHODS)
H16_THRESHOLD_REPORT_SUFFIXES = [
    "__dltreproj5__matchcycle6__matchscore6",
    "__dltreproj6__matchcycle7__matchscore7",
    "__dltreproj7__matchcycle8__matchscore8",
]
H16_ONEOFF_REPORT_METHODS = [
    f"{OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP}__dltreproj8__matchcycle9__matchscore9",
    "h17_sneak2_00_repro_h10owg__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_sneak2_00_repro_h10owg__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_sneak2_00_repro_h10owg__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_sneak2_01_repro_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_sneak2_01_repro_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_sneak2_01_repro_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_sneak2_02_repro_h15_3m_replace__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_sneak2_02_repro_h15_3m_replace__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_sneak2_02_repro_h15_3m_replace__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_00_repro_h10owg__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_00_repro_h10owg__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_00_repro_h10owg__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_01_repro_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_01_repro_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_01_repro_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_02_repro_h15_3m_replace__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_02_repro_h15_3m_replace__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_02_repro_h15_3m_replace__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_03_h15_3m_unfrozen__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_03_h15_3m_unfrozen__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_03_h15_3m_unfrozen__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_04_pow3renc_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_04_pow3renc_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_04_pow3renc_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_05_pow3rdec_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_05_pow3rdec_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_05_pow3rdec_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_00_repro_h10owg_003__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_00_repro_h10owg_003__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_00_repro_h10owg_003__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_01_repro_h15_3m_003__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_01_repro_h15_3m_003__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_01_repro_h15_3m_003__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-5__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-6__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-6__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-6__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_07_pow3r_official_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_07_pow3r_official_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_07_pow3r_official_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_08_pointmapenc_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_08_pointmapenc_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_08_pointmapenc_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_09_pointmapdec_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_09_pointmapdec_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_09_pointmapdec_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_11_repro_h15_3m_nomatch__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_12_repro_h15_3m_nomatch_long__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_12_repro_h15_3m_nomatch_long__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_12_repro_h15_3m_nomatch_long__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_13_repro_h15_3m_nomatch_long_gt90__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_13_repro_h15_3m_nomatch_long_gt90__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_13_repro_h15_3m_nomatch_long_gt90__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_15_pow3r_official_depthdec_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_15_pow3r_official_depthdec_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_15_pow3r_official_depthdec_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_complete_16_pow3r_official_pointmapdec_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_complete_16_pow3r_official_pointmapdec_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_pi3__cams_and_points__SC_SP",
    "h17_complete_16_pow3r_official_pointmapdec_from_mast3r_h15_3m_lr2e-5__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    "h17_snapshot_10_repro_h15_3m_long__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_snapshot_12_repro_h15_3m_nomatch_long__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "h17_snapshot_13_repro_h15_3m_nomatch_long_gt90__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
]
H16_CONDITIONED_THRESHOLD7_REPORT_METHODS = [
    f"{SC_SP_PROTOCOL.row('capa_vggt_lora_pp__ggpt_dlt_h10dga_11')}__dltreproj6__matchcycle7__matchscore7",
    f"{SC_SP_PROTOCOL.row('omnidc_pp__ggpt_dlt_h10dga_11')}__dltreproj6__matchcycle7__matchscore7",
    f"{SC_SP_PROTOCOL.row('marigolddc_pp__ggpt_dlt_h10dga_11')}__dltreproj6__matchcycle7__matchscore7",
    f"{SC_SP_PROTOCOL.row('mvsanywhere__ggpt_dlt_h10dga_11')}__dltreproj6__matchcycle7__matchscore7",
    f"{SC_SP_PROTOCOL.row('mapanything__ggpt_dlt_h10dga_11__cams_and_points')}__dltreproj6__matchcycle7__matchscore7",
    f"{SC_SP_PROTOCOL.row('pow3r__ggpt_dlt_h10dga_11__cams_and_points')}__dltreproj6__matchcycle7__matchscore7",
    f"{SC_SP_PROTOCOL.row('pow3r_anchored_dga__ggpt_dlt_h10dga_11__cams_and_points')}__dltreproj6__matchcycle7__matchscore7",
]
H16_THRESHOLD_REPORT_BASE_METHODS = [
    GGPT_INIT_H10DGA11_SC_SP,
    GGPT_DLT_H10DGA11_SC_SP,
    GGPT_DUMMY1_H10DGA11_SC_SP,
    GGPT_DUMMY3_H10DGA11_SC_SP,
    GGPT_DUMMY4_H10DGA11_SC_SP,
    GGPT_POST_H10DGA11_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP,
]
H16_ANCHOR_REPORT_SUFFIXES = [
    "__dltreproj6__matchcycle7__matchscore7__anchor0",
    "__dltreproj6__matchcycle7__matchscore7__anchor1",
    "__dltreproj6__matchcycle7__matchscore7__anchor10",
    "__dltreproj6__matchcycle7__matchscore7__anchor100",
]
H16_FREECAM_REPORT_SUFFIXES = [
    "__dltreproj6__matchcycle7__matchscore7__anchor10__freecam",
]
H16_ANCHOR_REPORT_BASE_METHODS = [
    OURS_H10DGA11_GGPT_DLT_H10DGA11_FIRSTPASS_SC_SP,
    OURS_H10DGA11_GGPT_DLT_H10DGA11_SC_SP,
]
H16_THRESHOLD_REPORT_METHODS = [
    f"{method}{suffix}"
    for method in H16_THRESHOLD_REPORT_BASE_METHODS
    for suffix in H16_THRESHOLD_REPORT_SUFFIXES
]
# Finetuned-Pi3X rows (clariden Pi3X finetunes; tag = training run id). Rows
# are produced by run_h16_* with --pi3x_ckpt/--pi3x_ckpt_tag and are inserted
# right after their base method row so the report keeps its init/dlt/...
# grouping. Order: numeric by run id (per Frano).
H16_PI3X_FT_REPORT_CKPT_TAGS = [
    "I01_00_base_4d.002",
    "I02_00_base_2d.002",
    "I02_01_lr1e-4_2d.002",
    "I02_02_residgate_2d.002",
    "I02_04_gt10_2d.002",
    "I02_05_confoff_2d.002",
    "I02_06_base_1d.002",
    "I02_07_unfreeze_2d.002",
    "I02_08_condmore_2d.002",
    "I02_09_fp32ctrl_2d.002",
]
H16_PI3X_FT_REPORT_BASE_METHODS = [
    GGPT_INIT_PI3X_SC_SP,
    GGPT_DLT_PI3X_SC_SP,
    PI3X_WITH_DLT_CAMS_AND_POINTS_SC_SP,
    PI3X_WITH_PI3X_DLT_CAMS_SC_SP,
]
H16_REPORT_METHODS: list[str] = []
for _method in H16_METHODS:
    H16_REPORT_METHODS.append(_method)
    if _method in H16_PI3X_FT_REPORT_BASE_METHODS:
        for _tag in H16_PI3X_FT_REPORT_CKPT_TAGS:
            H16_REPORT_METHODS.append(f"{_method}__pi3xft-{_tag}")
    if _method == OURS_H10DGA11_GGPT_DLT_FIRSTPASS_SC_SP:
        H16_REPORT_METHODS.append(OURS_H10DGA11_GGPT_DLT_PI3_FIRSTPASS_SC_SP)
    if _method == OURS_H10DGA11_GGPT_DLT_SC_SP:
        H16_REPORT_METHODS.append(OURS_H10DGA11_GGPT_DLT_PI3_SC_SP)
    if _method in H16_THRESHOLD_REPORT_BASE_METHODS:
        H16_REPORT_METHODS.append(f"{_method}__dltreproj5__matchcycle6__matchscore6")
        H16_REPORT_METHODS.append(f"{_method}__dltreproj6__matchcycle7__matchscore7")
        if _method in H16_ANCHOR_REPORT_BASE_METHODS:
            for _suffix in H16_ANCHOR_REPORT_SUFFIXES:
                H16_REPORT_METHODS.append(f"{_method}{_suffix}")
            for _suffix in H16_FREECAM_REPORT_SUFFIXES:
                H16_REPORT_METHODS.append(f"{_method}{_suffix}")
        H16_REPORT_METHODS.append(f"{_method}__dltreproj7__matchcycle8__matchscore8")
    if _method == GGPT_DLT_PI3X_SC_SP:
        H16_REPORT_METHODS.append(f"{_method}__dltreproj6__matchcycle7__matchscore7")
    if _method == GGPT_DUMMY1_PI3X_SC_SP:
        H16_REPORT_METHODS.append(f"{_method}__dltreproj6__matchcycle7__matchscore7")
    if _method == GGPT_POST_PI3X_SC_SP:
        H16_REPORT_METHODS.append(f"{_method}__dltreproj6__matchcycle7__matchscore7")
    if _method == GGPT_DUMMY4_PI3X_SC_SP:
        H16_REPORT_METHODS.append(f"{_method}__dltreproj6__matchcycle7__matchscore7")
    if _method == OURS_H10DGA11_GGPT_DLT_PI3X_FIRSTPASS_SC_SP:
        H16_REPORT_METHODS.append(f"{_method}__dltreproj6__matchcycle7__matchscore7")
    if _method == OURS_H10DGA11_GGPT_DLT_PI3X_SC_SP:
        H16_REPORT_METHODS.append(f"{_method}__dltreproj6__matchcycle7__matchscore7")
for _method in H16_REPORT_OPTIONAL_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_MAPANYTHING_CONDITIONED_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_POW3R_CONDITIONED_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_POW3R_ANCHORED_DGA_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_MVSANYWHERE_CONDITIONED_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_CAPA_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_CAPA_PP_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_OMNIDC_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_OMNIDC_PP_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_MARIGOLDDC_PP_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_ONEOFF_REPORT_METHODS:
    H16_REPORT_METHODS.append(_method)
for _method in H16_CONDITIONED_THRESHOLD7_REPORT_METHODS:
    H16_REPORT_METHODS.append(_method)
# Same-scaffold conditioned Pi3X: base + 677-thresholded (the paper uses 677
# on scannetpp/eth3d/tandt and the base variants on 4ddress/mvdvrk), each with
# the flagship-finetune variant.
for _method in H16_PI3X_SCAFFOLDCOND_METHODS:
    for _thr in ("", "__dltreproj6__matchcycle7__matchscore7"):
        H16_REPORT_METHODS.append(f"{_method}{_thr}")
        H16_REPORT_METHODS.append(f"{_method}{_thr}__pi3xft-I01_00_base_4d.002")

H16_UNSUFFIXED_ALIAS_TO_CANONICAL = {
    str(name)[:-len(SC_SP_PROTOCOL.suffix)]: str(name)
    for name in H16_SUPPORTED_METHODS
    if str(name).endswith(SC_SP_PROTOCOL.suffix)
}
H16_CLI_METHODS = [H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(str(name), str(name)) for name in H16_METHODS]
H16_CLI_METHODS_CSV = ",".join(H16_CLI_METHODS)
_H16_OWNED_SUFFIX_TOKEN_RE = re.compile(
    r"__(?:dltreproj|matchcycle|matchscore)\d+(?=$|__)"
    r"|__anchor[a-zA-Z0-9p]+(?=$|__)"
    r"|__freecam(?=$|__)"
    r"|__gtpts_at_dlt(?=$|__)"
    r"|_GTSfM(?=$|__)"
    r"|__pi3xft-[A-Za-z0-9_.\-]+(?=$|__)"
)
_H16_POINT_BUDGET_SUFFIX_RE = re.compile(r"__(all|ba|[0-9]+)_points(?=$|__)")
_H16_MAPANYTHING_CONDITIONED_RE = re.compile(
    r"^mapanything__ggpt_dlt_(vggt|mapanything|pi3|pi3x|h10dga_11)__(cams|cams_and_points)$"
)
_H16_POW3R_CONDITIONED_RE = re.compile(
    r"^pow3r__ggpt_dlt_(vggt|mapanything|pi3|pi3x|pow3r|h10dga_11)__(cams|points|cams_and_points)$"
)
_H16_POW3R_ANCHORED_DGA_RE = re.compile(
    r"^pow3r_anchored_dga__ggpt_dlt_(vggt|mapanything|pi3|pi3x|pow3r|h10dga_11)__(cams|points|cams_and_points)$"
)
_H16_MVSANYWHERE_CONDITIONED_RE = re.compile(
    r"^mvsanywhere__ggpt_dlt_(vggt|pi3|pi3x|h10dga_11)$"
)
_H16_CAPA_RE = re.compile(
    r"^capa_(vggt|moge|unidepth)_(lora|vpt)(_pp)?__ggpt_dlt(?:_(pi3|pi3x|h10dga_11))?$"
)
_H16_OMNIDC_RE = re.compile(
    r"^omnidc(_pp)?__ggpt_dlt(?:_(pi3|pi3x|h10dga_11))?$"
)
_H16_MARIGOLDDC_RE = re.compile(
    r"^marigolddc(_pp)?__ggpt_dlt(?:_(pi3|pi3x|h10dga_11))?$"
)


def is_sc_sp_config(*, ba_camera_type: str, ba_shared_camera: bool) -> bool:
    return (
        str(ba_camera_type) == str(SC_SP_PROTOCOL.ba_camera_type)
        and bool(ba_shared_camera) == bool(SC_SP_PROTOCOL.ba_shared_camera)
    )


def normalize_threshold_decile(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    out = int(value)
    if out < 0 or out > 10:
        raise ValueError(f"{name} must be in [0, 10], got {value!r}")
    return out


def threshold_decile_to_min_score(value: int | None) -> float | None:
    if value is None:
        return None
    return float(int(value)) / 10.0


def normalize_anchor_weight(value: float | int | None) -> float:
    if value is None:
        return 3.0
    out = float(value)
    if out < 0.0:
        raise ValueError(f"anchor_weight must be >= 0, got {value!r}")
    if out != out or out == float("inf") or out == float("-inf"):
        raise ValueError(f"anchor_weight must be finite, got {value!r}")
    return out


def h16_anchor_suffix(anchor_weight: float | int | None) -> str:
    val = normalize_anchor_weight(anchor_weight)
    if abs(val - 3.0) < 1e-12:
        return ""
    if float(val).is_integer():
        label = str(int(val))
    else:
        label = format(val, "g").replace(".", "p")
    return f"__anchor{label}"


def h16_freecam_suffix(freecam: bool) -> str:
    return "__freecam" if bool(freecam) else ""


def h16_gtpts_at_dlt_suffix(gtpts_at_dlt: bool) -> str:
    return "__gtpts_at_dlt" if bool(gtpts_at_dlt) else ""


def h16_gt_sfm_suffix(gt_sfm_geo_input: bool) -> str:
    return "_GTSfM" if bool(gt_sfm_geo_input) else ""


_H16_PI3X_CKPT_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")


def h16_pi3x_ckpt_suffix(pi3x_ckpt_tag: str | None) -> str:
    if pi3x_ckpt_tag is None or str(pi3x_ckpt_tag).strip() == "":
        return ""
    tag = str(pi3x_ckpt_tag).strip()
    if _H16_PI3X_CKPT_TAG_RE.fullmatch(tag) is None:
        raise ValueError(
            f"pi3x_ckpt_tag must match [A-Za-z0-9][A-Za-z0-9_.-]* (it becomes part of row/file names), got {tag!r}"
        )
    return f"__pi3xft-{tag}"


def h16_threshold_suffix(
        *,
        dlt_reproj: int | None,
        match_cycle: int | None,
        match_score: int | None,
) -> str:
    parts: list[str] = []
    if dlt_reproj is not None:
        parts.append(f"dltreproj{int(dlt_reproj)}")
    if match_cycle is not None:
        parts.append(f"matchcycle{int(match_cycle)}")
    if match_score is not None:
        parts.append(f"matchscore{int(match_score)}")
    return "".join(f"__{part}" for part in parts)


def split_h16_point_budget_suffix(method: str) -> tuple[str, str]:
    name = str(method).strip()
    matches = list(_H16_POINT_BUDGET_SUFFIX_RE.finditer(name))
    if len(matches) == 0:
        return name, ""
    if len(matches) > 1:
        raise ValueError(f"Method {name!r} contains multiple __*_points suffixes.")
    match = matches[0]
    label = str(match.group(1))
    base = f"{name[:match.start()]}{name[match.end():]}"
    return base, f"__{label}_points"


def parse_h16_point_budget_override(method: str) -> tuple[int, float] | None:
    _base, suffix = split_h16_point_budget_suffix(method)
    if suffix == "":
        return None
    label = suffix[len("__"):-len("_points")]
    if label == "ba":
        return 0, 100.0
    if label == "all":
        return 0, 100.0
    return int(label), 0.0


def parse_h16_injected_scaffold_source(method: str) -> str:
    _base, suffix = split_h16_point_budget_suffix(method)
    if suffix == "__ba_points":
        return "ba"
    return "dlt"


def resolve_h16_cli_method_output_name(
        method: str,
        *,
        ba_camera_type: str,
        ba_shared_camera: bool,
        protocol_suffix: str | None = None,
        dlt_reproj: int | None = None,
        match_cycle: int | None = None,
        match_score: int | None = None,
        anchor_weight: float | int | None = 3.0,
        freecam: bool = False,
        gtpts_at_dlt: bool = False,
        gt_sfm_geo_input: bool = False,
        pi3x_ckpt_tag: str | None = None,
) -> str:
    if bool(gtpts_at_dlt) and bool(gt_sfm_geo_input):
        raise ValueError("gtpts_at_dlt and gt_sfm_geo_input are mutually exclusive oracle scaffold modes.")
    name, point_budget_suffix = split_h16_point_budget_suffix(str(method).strip())
    if _H16_OWNED_SUFFIX_TOKEN_RE.search(name):
        raise ValueError(
            f"Do not pass wrapper-owned suffix tokens in the method name itself ({name!r}); "
            "pass the unsuffixed stem and let the threshold/anchor flags add the suffix."
        )
    requested_protocol_suffix = "" if protocol_suffix is None else str(protocol_suffix).strip()
    known_protocol_suffixes = [
        str(protocol.suffix)
        for protocol in H16_PROTOCOL_VARIANTS.values()
        if str(protocol.suffix)
    ]
    for suffix in known_protocol_suffixes:
        if name.endswith(suffix):
            raise ValueError(
                f"Do not pass pre-suffixed H16 method names like {name!r}; "
                "pass the unsuffixed stem and let the protocol add the suffix."
            )
    if requested_protocol_suffix and requested_protocol_suffix not in known_protocol_suffixes:
        raise ValueError(
            f"Unsupported H16 protocol suffix {requested_protocol_suffix!r}; "
            f"expected one of {known_protocol_suffixes}."
        )
    threshold_suffix = h16_threshold_suffix(
        dlt_reproj=normalize_threshold_decile("dlt_reproj", dlt_reproj),
        match_cycle=normalize_threshold_decile("match_cycle", match_cycle),
        match_score=normalize_threshold_decile("match_score", match_score),
    )
    anchor_suffix = h16_anchor_suffix(anchor_weight)
    freecam_suffix = h16_freecam_suffix(freecam)
    gtpts_suffix = h16_gtpts_at_dlt_suffix(gtpts_at_dlt)
    gt_sfm_suffix = h16_gt_sfm_suffix(gt_sfm_geo_input)
    pi3x_suffix = h16_pi3x_ckpt_suffix(pi3x_ckpt_tag)
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name)
    if requested_protocol_suffix:
        if canonical is not None:
            base = canonical
            if base.endswith(str(SC_SP_PROTOCOL.suffix)):
                base = base[:-len(str(SC_SP_PROTOCOL.suffix))]
            return f"{base}{requested_protocol_suffix}{threshold_suffix}{anchor_suffix}{freecam_suffix}{gtpts_suffix}{gt_sfm_suffix}{pi3x_suffix}{point_budget_suffix}"
        if name in H16_SUPPORTED_METHODS:
            return f"{name}{requested_protocol_suffix}{threshold_suffix}{anchor_suffix}{freecam_suffix}{gtpts_suffix}{gt_sfm_suffix}{pi3x_suffix}{point_budget_suffix}"
        return f"{name}{threshold_suffix}{anchor_suffix}{freecam_suffix}{gtpts_suffix}{gt_sfm_suffix}{pi3x_suffix}{point_budget_suffix}"
    if canonical is None:
        return f"{name}{threshold_suffix}{anchor_suffix}{freecam_suffix}{gtpts_suffix}{gt_sfm_suffix}{pi3x_suffix}{point_budget_suffix}"
    if is_sc_sp_config(ba_camera_type=ba_camera_type, ba_shared_camera=ba_shared_camera):
        return f"{canonical}{threshold_suffix}{anchor_suffix}{freecam_suffix}{gtpts_suffix}{gt_sfm_suffix}{pi3x_suffix}{point_budget_suffix}"
    return f"{name}{threshold_suffix}{anchor_suffix}{freecam_suffix}{gtpts_suffix}{gt_sfm_suffix}{pi3x_suffix}{point_budget_suffix}"


def parse_h16_mapanything_conditioned_method(method: str) -> tuple[str, str] | None:
    name = str(method).strip()
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name, name)
    suffix = str(SC_SP_PROTOCOL.suffix)
    if canonical.endswith(suffix):
        stem = canonical[:-len(suffix)]
    else:
        stem = canonical
    match = _H16_MAPANYTHING_CONDITIONED_RE.fullmatch(stem)
    if match is None:
        return None
    return str(match.group(1)), str(match.group(2))


def parse_h16_pow3r_conditioned_method(method: str) -> tuple[str, str] | None:
    name = str(method).strip()
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name, name)
    suffix = str(SC_SP_PROTOCOL.suffix)
    if canonical.endswith(suffix):
        stem = canonical[:-len(suffix)]
    else:
        stem = canonical
    match = _H16_POW3R_CONDITIONED_RE.fullmatch(stem)
    if match is None:
        return None
    return str(match.group(1)), str(match.group(2))


def parse_h16_pow3r_anchored_dga_method(method: str) -> tuple[str, str] | None:
    name = str(method).strip()
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name, name)
    suffix = str(SC_SP_PROTOCOL.suffix)
    if canonical.endswith(suffix):
        stem = canonical[:-len(suffix)]
    else:
        stem = canonical
    match = _H16_POW3R_ANCHORED_DGA_RE.fullmatch(stem)
    if match is None:
        return None
    return str(match.group(1)), str(match.group(2))


def parse_h16_mvsanywhere_conditioned_method(method: str) -> str | None:
    name = str(method).strip()
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name, name)
    suffix = str(SC_SP_PROTOCOL.suffix)
    if canonical.endswith(suffix):
        stem = canonical[:-len(suffix)]
    else:
        stem = canonical
    match = _H16_MVSANYWHERE_CONDITIONED_RE.fullmatch(stem)
    if match is None:
        return None
    return str(match.group(1))


def parse_h16_capa_method(method: str) -> tuple[str, str, str, bool] | None:
    name = str(method).strip()
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name, name)
    suffix = str(SC_SP_PROTOCOL.suffix)
    if canonical.endswith(suffix):
        stem = canonical[:-len(suffix)]
    else:
        stem = canonical
    match = _H16_CAPA_RE.fullmatch(stem)
    if match is None:
        return None
    backbone = str(match.group(1))
    tuning_mode = str(match.group(2))
    preserve_prior_pixels = match.group(3) is not None
    source_backend = "vggt" if match.group(4) is None else str(match.group(4))
    return backbone, tuning_mode, source_backend, preserve_prior_pixels


def parse_h16_omnidc_method(method: str) -> tuple[str, bool] | None:
    name = str(method).strip()
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name, name)
    suffix = str(SC_SP_PROTOCOL.suffix)
    if canonical.endswith(suffix):
        stem = canonical[:-len(suffix)]
    else:
        stem = canonical
    match = _H16_OMNIDC_RE.fullmatch(stem)
    if match is None:
        return None
    preserve_prior_pixels = match.group(1) is not None
    source_backend = "vggt" if match.group(2) is None else str(match.group(2))
    return source_backend, preserve_prior_pixels


def parse_h16_marigolddc_method(method: str) -> tuple[str, bool] | None:
    """Return (source_backend, preserve_prior_pixels); `_pp` rows overwrite the completion with SfM-scaffold depth where supported."""
    name = str(method).strip()
    canonical = H16_UNSUFFIXED_ALIAS_TO_CANONICAL.get(name, name)
    suffix = str(SC_SP_PROTOCOL.suffix)
    if canonical.endswith(suffix):
        stem = canonical[:-len(suffix)]
    else:
        stem = canonical
    match = _H16_MARIGOLDDC_RE.fullmatch(stem)
    if match is None:
        return None
    preserve_prior_pixels = match.group(1) is not None
    source_backend = "vggt" if match.group(2) is None else str(match.group(2))
    return source_backend, preserve_prior_pixels


RAW_H10_FIRSTPASS = "H10v4_11_ggptsfm_dlt_knownintr_60_owg20480.002_it00_and_DGA_dltanchorw3_i00_n131072"
RAW_OURS = "H10v4_11_ggptsfm_dlt_knownintr_60_owg20480.002_our_dlt_and_DGA_dltanchorw3_i01_n131072"
