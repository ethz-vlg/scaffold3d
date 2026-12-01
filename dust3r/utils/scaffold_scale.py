"""Estimate scaffold scale from predicted depths at projected SfM points."""
import torch


def scaffold_depth_ratio_map(
    pred_xyz: torch.Tensor,
    proj: torch.Tensor,
    pts_cam: torch.Tensor,
    mask: torch.Tensor,
):
    if mask.numel() == 0:
        empty = pred_xyz.new_empty((0,), dtype=torch.float32)
        return empty, empty.to(dtype=torch.bool)

    ratios = torch.full((mask.shape[0],), float("nan"), device=pred_xyz.device)
    valid = torch.zeros((mask.shape[0],), dtype=torch.bool, device=pred_xyz.device)
    if proj.numel() == 0 or not mask.any():
        return ratios, valid

    depth = pred_xyz[..., 2]
    idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
    xy = proj[mask].round().long()
    x = xy[:, 0]
    y = xy[:, 1]
    H, W = depth.shape
    if not ((x >= 0) & (x < W) & (y >= 0) & (y < H)).all():
        raise AssertionError("Projected scaffold point is outside the depth map during scale estimation.")
    pred_d = depth[y, x]
    sfm_d = pts_cam[mask][:, 2]
    # Accept either sign convention, but require consistent sign between pred and SfM depths.
    good = (
        torch.isfinite(pred_d)
        & torch.isfinite(sfm_d)
        & (pred_d != 0)
        & (sfm_d != 0)
        & (pred_d * sfm_d > 0)
    )
    if not good.any():
        return ratios, valid
    ratios[idx[good]] = pred_d[good] / sfm_d[good]
    valid[idx[good]] = True
    return ratios, valid


def _valid_depth_ratios(pred_xyz: torch.Tensor, proj: torch.Tensor, pts_cam: torch.Tensor, mask: torch.Tensor):
    ratios, valid = scaffold_depth_ratio_map(pred_xyz, proj, pts_cam, mask)
    if not valid.any():
        return None
    return ratios[valid]


def estimate_scaffold_scale(
    pred1: torch.Tensor,
    proj1: torch.Tensor,
    pts1_cam: torch.Tensor,
    msk1: torch.Tensor,
    pred2: torch.Tensor,
    proj2: torch.Tensor,
    pts2_cam: torch.Tensor,
    msk2: torch.Tensor,
):
    ratios = []
    r1 = _valid_depth_ratios(pred1, proj1, pts1_cam, msk1)
    if r1 is not None:
        ratios.append(r1)
    r2 = _valid_depth_ratios(pred2, proj2, pts2_cam, msk2)
    if r2 is not None:
        ratios.append(r2)
    if not ratios:
        return None
    return torch.median(torch.cat(ratios)).item()
