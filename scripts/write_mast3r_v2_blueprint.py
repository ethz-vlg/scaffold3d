from pathlib import Path

import rerun as rr


OUT_PATH = Path(__file__).resolve().parents[1] / "assets" / "mast3r_v2.rbl"


def img(path: str, name: str) -> rr.blueprint.Spatial2DView:
    if "/idx-0/image/view-0/" in path or path.endswith("/idx-0/image/view-0"):
        origin = "/idx-0/image/view-0"
    elif "/idx-0/image/view-1/" in path or path.endswith("/idx-0/image/view-1"):
        origin = "/idx-0/image/view-1"
    else:
        raise ValueError(f"Could not infer 2D origin for path: {path}")
    return rr.blueprint.Spatial2DView(origin=origin, contents=[path], name=name)


def rgb_row() -> rr.blueprint.Horizontal:
    return rr.blueprint.Horizontal(
        img("/idx-0/image/view-0/rgb", "view 0 rgb"),
        img("/idx-0/image/view-1/rgb", "view 1 rgb"),
        column_shares=[1, 1],
        name="RGB",
    )


def view0_row(intr: str, label: str) -> rr.blueprint.Horizontal:
    base = f"/idx-0/image/view-0/{intr}"
    return rr.blueprint.Horizontal(
        img(f"{base}/fx_rel_overlay_2p", f"{label} | X11 fx"),
        img(f"{base}/fy_rel_overlay_2p", f"{label} | X11 fy"),
        img(f"{base}/reproj_overlay_20px", f"{label} | X11 reproj"),
        img(f"{base}/reproj_overlay_20px__x12_pose_self", f"{label} | X12 self"),
        img(f"{base}/reproj_overlay_20px__x12_pose_sfm", f"{label} | X12 sfm"),
        img(f"{base}/reproj_overlay_20px__x12_pose_gt", f"{label} | X12 gt"),
        column_shares=[1, 1, 1, 1, 1, 1],
        name=label,
    )


def view1_row(intr: str, label: str) -> rr.blueprint.Horizontal:
    base = f"/idx-0/image/view-1/{intr}"
    return rr.blueprint.Horizontal(
        img(f"{base}/fx_rel_overlay_2p", f"{label} | X22 fx"),
        img(f"{base}/fy_rel_overlay_2p", f"{label} | X22 fy"),
        img(f"{base}/reproj_overlay_20px", f"{label} | X22 reproj"),
        img(f"{base}/reproj_overlay_20px__x21_pose_self", f"{label} | X21 self"),
        img(f"{base}/reproj_overlay_20px__x21_pose_sfm", f"{label} | X21 sfm"),
        img(f"{base}/reproj_overlay_20px__x21_pose_gt", f"{label} | X21 gt"),
        column_shares=[1, 1, 1, 1, 1, 1],
        name=label,
    )


def scene_view() -> rr.blueprint.Spatial3DView:
    return rr.blueprint.Spatial3DView(
        origin="/",
        contents=[
            "/**",
        ],
        name="scene 3d",
    )


def build_blueprint() -> rr.blueprint.Blueprint:
    self1 = view0_row("intrinsics_estfxy", "SELF1")
    sfm1 = view0_row("intrinsics_sfm", "SFM1")
    gt1 = view0_row("intrinsics_gt", "GT1")

    self2 = view1_row("intrinsics_estfxy", "SELF2")
    sfm2 = view1_row("intrinsics_sfm", "SFM2")
    gt2 = view1_row("intrinsics_gt", "GT2")

    x = rr.blueprint.Vertical(
        rgb_row(),
        rr.blueprint.Vertical(self1, sfm1, gt1, row_shares=[1, 1, 1], name="V1"),
        rr.blueprint.Vertical(self2, sfm2, gt2, row_shares=[1, 1, 1], name="V2"),
        row_shares=[1, 3, 3],
        name="X",
    )

    return rr.blueprint.Blueprint(
        rr.blueprint.Horizontal(
            scene_view(),
            x,
            column_shares=[1, 2],
        )
    )


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rr.init("mast3r", recording_id="v0.16", spawn=False)
    rr.save(OUT_PATH, default_blueprint=build_blueprint())
    print(OUT_PATH)
