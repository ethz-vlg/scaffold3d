# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# MASt3R model class
# --------------------------------------------------------
import math
import os
import re
import sys
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

from croco.models.blocks import Block, DecoderBlock, Mlp
from dust3r.model import AsymmetricCroCo3DStereo  # noqa
from dust3r.patch_embed import ManyAR_PatchEmbed
from dust3r.utils.misc import transpose_to_landscape, is_symmetrized  # noqa
from mast3r.catmlp_dpt_head import mast3r_head_factory

inf = float('inf')

_ORIG_NN_MODULE_REPR = nn.Module.__repr__  # keep original so you can undo


def _count_params(mod: nn.Module):
    total = 0
    trainable = 0
    for p in mod.parameters(recurse=False):  # local params only; repr recursion handles children
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return total, trainable


def _count_params_recursive(mod: nn.Module):
    total = 0
    trainable = 0
    for p in mod.parameters(recurse=True):
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return total, trainable


def _colorize(s: str, color_code: str):
    return f"\033[{color_code}m{s}\033[0m"


def _patched_module_repr(self: nn.Module):
    # Call the original repr first (so formatting, ModuleList "24 x Block(...)" etc stays identical).
    base = _ORIG_NN_MODULE_REPR(self)

    # Count recursively for the module as a whole (what you want to read).
    total, trainable = _count_params_recursive(self)
    tag = f"[p={total:_}, t={trainable:_}]"

    # Color only the tag when printing to a real terminal.
    if sys.stdout.isatty():
        tag = _colorize(tag, "36")  # cyan; change to "90" for gray, "33" for yellow, etc.

    # Inject into the first line only.
    lines = base.splitlines()
    if not lines:
        return base + " " + tag
    lines[0] = lines[0] + " " + tag
    return "\n".join(lines)


def enable_param_counts_in_repr():
    nn.Module.__repr__ = _patched_module_repr


def disable_param_counts_in_repr():
    nn.Module.__repr__ = _ORIG_NN_MODULE_REPR


enable_param_counts_in_repr()


def _rewrite_landscape_only_arg(model_expr, force_landscape_only):
    if force_landscape_only is None:
        return model_expr
    force_landscape_only = bool(force_landscape_only)
    flag = "True" if force_landscape_only else "False"
    expected = f"landscape_only={flag}"
    if 'landscape_only' not in model_expr:
        model_expr = model_expr[:-1] + f", {expected})"
    else:
        model_expr = re.sub(r"landscape_only\s*=\s*(True|False)", expected, model_expr)
    assert expected in model_expr.replace(" ", ""), (
        f"failed to rewrite landscape_only in model expr (wanted {expected}): {model_expr}"
    )
    return model_expr


def load_model(
        model_path,
        device,
        verbose=True,
        disable_iter0_external_pretrained=False,
        disable_iter1_external_pretrained=False,
        force_landscape_only=False,
        rewrite_manyar_patch_embed=True,
):
    if verbose:
        print('... loading model from', model_path)
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    args = ckpt['args'].model
    if bool(rewrite_manyar_patch_embed):
        args = args.replace("ManyAR_PatchEmbed", "PatchEmbedDust3R")
    if disable_iter0_external_pretrained:
        args = re.sub(
            r"iter0_external_pretrained\s*=\s*(\"[^\"]*\"|'[^']*')",
            "iter0_external_pretrained=''",
            args,
        )
    if disable_iter1_external_pretrained:
        args = re.sub(
            r"iter1_external_pretrained\s*=\s*(\"[^\"]*\"|'[^']*')",
            "iter1_external_pretrained=''",
            args,
        )
    args = _rewrite_landscape_only_arg(args, force_landscape_only)
    if verbose:
        print(f"instantiating : {args}")
    net = eval(args)
    s = net.load_state_dict(ckpt['model'], strict=False)
    setattr(net, "_checkpoint_scaffold_score_variant_ckpt", str(model_path))
    if verbose:
        print(s)
    return net.to(device)


class AsymmetricMASt3R(AsymmetricCroCo3DStereo):
    def __init__(self, desc_mode=('norm'), two_confs=False, desc_conf_mode=None, **kwargs):
        self.desc_mode = desc_mode
        self.two_confs = two_confs
        self.desc_conf_mode = desc_conf_mode
        super().__init__(**kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kw):
        if os.path.isfile(pretrained_model_name_or_path):
            return load_model(pretrained_model_name_or_path, device='cpu')
        else:
            return super(AsymmetricMASt3R, cls).from_pretrained(pretrained_model_name_or_path, **kw)

    def set_downstream_head(self, output_mode, head_type, landscape_only, depth_mode, conf_mode, patch_size, img_size,
                            **kw):
        assert img_size[0] % patch_size == 0 and img_size[
            1] % patch_size == 0, f'{img_size=} must be multiple of {patch_size=}'
        self.output_mode = output_mode
        self.head_type = head_type
        self.depth_mode = depth_mode
        self.conf_mode = conf_mode
        self.landscape_only = bool(landscape_only)
        if self.desc_conf_mode is None:
            self.desc_conf_mode = conf_mode
        # allocate heads
        self.downstream_head1 = mast3r_head_factory(head_type, output_mode, self, has_conf=bool(conf_mode))
        self.downstream_head2 = mast3r_head_factory(head_type, output_mode, self, has_conf=bool(conf_mode))
        # magic wrapper
        self.head1 = transpose_to_landscape(self.downstream_head1, activate=landscape_only)
        self.head2 = transpose_to_landscape(self.downstream_head2, activate=landscape_only)


def extract_sfm_points(view):
    if "sfm_points_pts3d" not in view:
        return None
    return {
        'pts3d': view['sfm_points_pts3d'],
        'proj2d': view['sfm_points_proj2d'],
        'mask': view['sfm_points_mask'],
        'score': view['sfm_points_score'],
    }


def extract_pow3r_sfm_points(view):
    out = extract_sfm_points(view)
    if out is None:
        return None
    pts3d = out["pts3d"]
    gt_norm = view.get("sfm_points_norm_factor")
    gt_fallback_norm = view.get("sfm_points_gt_fallback_norm_factor")
    cached_sfm_scale = view.get("sfm_points_scaffold_norm_factor")
    if gt_norm is not None or gt_fallback_norm is not None or cached_sfm_scale is not None:
        scale = torch.ones((pts3d.shape[0],), device=pts3d.device, dtype=torch.float32)
        gt_positive = None
        cached_sfm_positive = None
        for key, value in (
            ("sfm_points_norm_factor", gt_norm),
            ("sfm_points_gt_fallback_norm_factor", gt_fallback_norm),
        ):
            if value is None:
                continue
            norm = value.to(device=pts3d.device, dtype=torch.float32).reshape(-1)
            if norm.shape != scale.shape:
                raise AssertionError(f"{key} must be [B], got {tuple(norm.shape)}.")
            positive = norm > 0
            if gt_positive is not None and bool((gt_positive & positive).any().item()):
                bad_rows = torch.nonzero(gt_positive & positive, as_tuple=False).flatten().tolist()
                raise AssertionError(f"Multiple positive GT normalization sources for Pow3R rows={bad_rows}.")
            gt_positive = positive if gt_positive is None else (gt_positive | positive)
            scale = torch.where(positive, norm.reciprocal(), scale)
        if cached_sfm_scale is not None:
            cached_sfm = cached_sfm_scale.to(device=pts3d.device, dtype=torch.float32).reshape(-1)
            if cached_sfm.shape != scale.shape:
                raise AssertionError(f"sfm_points_scaffold_norm_factor must be [B], got {tuple(cached_sfm.shape)}.")
            cached_sfm_positive = cached_sfm > 0
            if gt_positive is not None and bool((gt_positive & cached_sfm_positive).any().item()):
                bad_rows = torch.nonzero(gt_positive & cached_sfm_positive, as_tuple=False).flatten().tolist()
                raise AssertionError(
                    "SfM points contain both positive GT norm and positive cached-SfM scale for the same rows; "
                    f"ambiguous camera-pose scale rows={bad_rows}."
                )
            # Cached GGPT-SfM/DLT rows are already scaled against the previous
            # prediction; GT fallback rows keep the legacy cached scale at zero
            # and use the GT normalization above.
            scale = torch.where(cached_sfm > 0, cached_sfm, scale)
        if not torch.isfinite(scale).all():
            raise AssertionError("sfm camera_pose_scale contains non-finite values.")
        out = dict(out)
        out["camera_pose_scale"] = scale
    return out


def _cached_sfm_rows_requiring_sfm_pose(view, *, device, batch_size):
    scale = view.get("sfm_points_scaffold_norm_factor")
    mask = view.get("sfm_points_mask")
    if scale is None or mask is None:
        return torch.zeros((batch_size,), dtype=torch.bool, device=device)
    scale = torch.as_tensor(scale, device=device, dtype=torch.float32).reshape(-1)
    if scale.shape != (batch_size,):
        raise AssertionError(f"sfm_points_scaffold_norm_factor must be [B], got {tuple(scale.shape)}.")
    mask = torch.as_tensor(mask, device=device, dtype=torch.bool)
    if mask.ndim != 2 or mask.shape[0] != batch_size:
        raise AssertionError(f"sfm_points_mask must be [B,M], got {tuple(mask.shape)}.")
    return (scale > 0) & mask.any(dim=1)


def extract_sfm_camera_pose(view):
    fallback_pose = view.get("camera_pose")
    sfm_pose = view.get("sfm_camera_pose")
    if sfm_pose is None:
        return fallback_pose

    sfm_valid = view.get("sfm_camera_pose_valid")
    if sfm_valid is None:
        raise AssertionError("sfm_camera_pose is present but sfm_camera_pose_valid is missing.")
    sfm_valid = torch.as_tensor(sfm_valid, device=sfm_pose.device, dtype=torch.bool).reshape(-1)
    if sfm_valid.shape != (sfm_pose.shape[0],):
        raise AssertionError(
            f"sfm_camera_pose_valid must be [B], got {tuple(sfm_valid.shape)} for pose {tuple(sfm_pose.shape)}."
        )
    if bool(sfm_valid.all().item()):
        return sfm_pose
    if fallback_pose is None:
        raise AssertionError("Some sfm_camera_pose rows are invalid and no camera_pose fallback is available.")

    # Use the SfM pose whenever it exists. The fallback only covers explicit
    # GT-scaffold rows, where SfM points were generated from the GT camera pose.
    out = fallback_pose.to(device=sfm_pose.device, dtype=sfm_pose.dtype).clone()
    out[sfm_valid] = sfm_pose[sfm_valid]
    return out


def extract_pow3r_sfm_camera_pose(view):
    fallback_pose = view.get("camera_pose")
    sfm_pose = view.get("sfm_camera_pose")
    if sfm_pose is None:
        if fallback_pose is not None:
            batch_size = int(fallback_pose.shape[0])
            needs_sfm = _cached_sfm_rows_requiring_sfm_pose(view, device=fallback_pose.device, batch_size=batch_size)
            if bool(needs_sfm.any().item()):
                bad_rows = torch.nonzero(needs_sfm, as_tuple=False).flatten().tolist()
                raise AssertionError(
                    "Cached SfM support rows require sfm_camera_pose; refusing to fall back to GT camera_pose "
                    f"for rows={bad_rows}."
                )
        return fallback_pose

    sfm_valid = view.get("sfm_camera_pose_valid")
    if sfm_valid is None:
        raise AssertionError("sfm_camera_pose is present but sfm_camera_pose_valid is missing.")
    sfm_valid = torch.as_tensor(sfm_valid, device=sfm_pose.device, dtype=torch.bool).reshape(-1)
    needs_sfm = _cached_sfm_rows_requiring_sfm_pose(view, device=sfm_pose.device, batch_size=int(sfm_pose.shape[0]))
    bad_cached_sfm = needs_sfm & (~sfm_valid)
    if bool(bad_cached_sfm.any().item()):
        bad_rows = torch.nonzero(bad_cached_sfm, as_tuple=False).flatten().tolist()
        raise AssertionError(
            "Cached SfM support rows require valid sfm_camera_pose; refusing to fall back to GT camera_pose "
            f"for rows={bad_rows}."
        )
    return extract_sfm_camera_pose(view)


def extract_dense_sfm_maps(view):
    if "dense_sfm_pts3d" not in view or "dense_sfm_precision" not in view:
        return None
    out = {
        "pts3d": view["dense_sfm_pts3d"],
        "precision": view["dense_sfm_precision"],
    }
    if "dense_sfm_mask" in view:
        out["mask"] = view["dense_sfm_mask"]
    return out


class SparseDepthPatchProjector(nn.Module):
    """Pow3R's pixel-unshuffle MLP projection without extra Sequential shims."""

    def __init__(self, in_chans, patch_size, embed_dim):
        super().__init__()
        self.patch_size = int(patch_size)
        self.mlp = Mlp(
            in_features=int(in_chans) * self.patch_size * self.patch_size,
            hidden_features=4 * int(embed_dim),
            out_features=int(embed_dim),
            drop=0.0,
        )

    def forward(self, x):
        p = self.patch_size
        if x.numel() == 0:
            # ManyAR_PatchEmbed may pass an empty landscape/portrait slice. On
            # this torch build F.pixel_unshuffle preserves the wrong empty
            # shape, so keep the shape contract explicit.
            c, h, w = x.shape[-3:]
            if h % p != 0 or w % p != 0:
                raise AssertionError(f"empty pixel-unshuffle input shape {(c, h, w)} is not divisible by {p}.")
            x = x.view(*x.shape[:-3], c * p * p, h // p, w // p)
        else:
            x = F.pixel_unshuffle(x, p)
        x = self.mlp(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2)


class SparseDepthPatchEmbedMlp(ManyAR_PatchEmbed):
    """Pow3R-style patch MLP for sparse depth plus binary support mask."""

    def __init__(self, img_size=224, patch_size=16, embed_dim=768, norm_layer=None, flatten=True):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=2,
            embed_dim=embed_dim,
            norm_layer=norm_layer,
            flatten=flatten,
        )
        p = int(self.patch_size[0])
        self.proj = SparseDepthPatchProjector(in_chans=2, patch_size=p, embed_dim=embed_dim)


class SparsePointmapPatchEmbedMlp(ManyAR_PatchEmbed):
    """Patch MLP for sparse 3D pointmaps plus binary support mask."""

    def __init__(self, img_size=224, patch_size=16, embed_dim=768, norm_layer=None, flatten=True):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=4,
            embed_dim=embed_dim,
            norm_layer=norm_layer,
            flatten=flatten,
        )
        p = int(self.patch_size[0])
        self.proj = SparseDepthPatchProjector(in_chans=4, patch_size=p, embed_dim=embed_dim)


class PointMLP(nn.Module):
    def __init__(self, out_dim=1024, use_offset=True):
        super().__init__()
        self.use_offset = use_offset
        # 3D geometry -> token
        self.xyz = nn.Sequential(
            nn.Linear(3, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, out_dim)
        )
        # within-patch offset in [0,1)^2 -> token
        if self.use_offset:
            self.off = nn.Sequential(
                nn.Linear(2, 256),
                nn.ReLU(),
                nn.Linear(256, out_dim),
            )
        else:
            self.off = None
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, pts3d, offset01):
        assert pts3d.ndim == 3 and pts3d.shape[-1] == 3
        assert torch.isfinite(pts3d).all()
        if self.use_offset:
            assert offset01.ndim == 3 and offset01.shape[-1] == 2
            assert pts3d.shape[:2] == offset01.shape[:2]
            assert torch.isfinite(offset01).all()
            assert (offset01 >= 0).all() and (offset01 < 1).all()
            feats = self.xyz(pts3d) + self.off(offset01)
        else:
            assert offset01 is None
            feats = self.xyz(pts3d)
        return self.norm(feats)


class AsymmetricMASt3RWithPointsInputV1(AsymmetricMASt3R):
    def __init__(
            self,
            allow_floats_in_rope=False,
            use_offset_within_patch=True,
            point_inject_block_idx=0,
            point_input_norm_mode="none",
            point_input_norm_eps=1e-6,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.allow_floats_in_rope = allow_floats_in_rope
        self.use_offset_within_patch = use_offset_within_patch
        self.point_inject_block_idx = int(point_inject_block_idx)
        assert 0 <= self.point_inject_block_idx < len(self.dec_blocks), (
            self.point_inject_block_idx, len(self.dec_blocks)
        )
        self.point_input_norm_mode = str(point_input_norm_mode)
        allowed_norm_modes = {"none", "indep_unit"}
        if self.point_input_norm_mode not in allowed_norm_modes:
            raise ValueError(
                f"Unknown point_input_norm_mode={self.point_input_norm_mode!r}; "
                f"expected one of {sorted(list(allowed_norm_modes))}."
            )
        self.point_input_norm_eps = float(point_input_norm_eps)
        if self.point_input_norm_eps <= 0:
            raise ValueError(f"point_input_norm_eps must be > 0, got {self.point_input_norm_eps}")
        self.point_encoder = PointMLP(
            out_dim=self.decoder_embed.out_features,
            use_offset=self.use_offset_within_patch,
        )

    def _xy2tokpos(self, xy, pos_ref):
        p = float(self.patch_embed.patch_size[0])
        if self.allow_floats_in_rope:
            tok_xy = xy / p
        else:
            tok_xy = torch.floor(xy / p).to(torch.int64)
        tok_yx = tok_xy[..., [1, 0]]  # (B,M,2) in (y,x)
        Htok_b = pos_ref[..., 0].amax(dim=1).to(torch.int64) + 1  # (B,)
        Wtok_b = pos_ref[..., 1].amax(dim=1).to(torch.int64) + 1  # (B,)
        y = tok_yx[..., 0]
        x = tok_yx[..., 1]
        bad = (y < 0) | (x < 0) | (y >= Htok_b[:, None]) | (x >= Wtok_b[:, None])
        if bad.any():
            bm = torch.nonzero(bad, as_tuple=False)[0]
            b = int(bm[0].item())
            m = int(bm[1].item())
            y_tok = float(y[b, m].item())
            x_tok = float(x[b, m].item())
            h_tok = int(Htok_b[b].item())
            w_tok = int(Wtok_b[b].item())
            proj_x = float(xy[b, m, 0].item())
            proj_y = float(xy[b, m, 1].item())
            msg = (
                "sfm proj2d out of token grid: "
                f"b={b} m={m} tok=(y={y_tok},x={x_tok}) grid=(Htok={h_tok},Wtok={w_tok}) "
                f"proj2d=(x={proj_x},y={proj_y}) patch={p}"
            )
            raise AssertionError(msg)
        return tok_yx

    def _xy2offset01(self, xy):
        p = float(self.patch_embed.patch_size[0])
        xy_tok = xy / p  # (B,M,2) float
        offset01 = xy_tok - torch.floor(xy_tok)  # in [0,1)
        # assert exact range (no clamping)
        assert torch.isfinite(offset01).all()
        assert (offset01 >= 0).all() and (offset01 < 1).all(), "within-patch offset not in [0,1)"
        return offset01

    def _normalize_point_inputs(self, pts3d, mask):
        if self.point_input_norm_mode == "none":
            return pts3d

        assert self.point_input_norm_mode == "indep_unit"
        pts = pts3d.float()
        msk = mask.to(torch.bool)
        B, M, _ = pts.shape
        out = torch.zeros_like(pts)
        for b in range(B):
            valid = msk[b]
            if bool(valid.any().item()) is False:
                continue
            p = pts[b, valid]
            center = p.median(dim=0).values
            q = p - center[None]
            sq = (q * q).sum(dim=-1)
            rms = torch.sqrt(sq.mean().clamp(min=self.point_input_norm_eps))
            out[b, valid] = q / rms
        return out.to(dtype=pts3d.dtype)

    def _prepare_point_tokens(self, sfm_points, main_tokens_pos):
        with torch.amp.autocast('cuda', enabled=False):
            assert sfm_points['pts3d'].dtype == torch.float32, f"smust be float32, got {sfm_points['pts3d'].dtype}"
            assert sfm_points['proj2d'].dtype == torch.float32, f"must be float32, got {sfm_points['proj2d'].dtype}"
            mask = sfm_points['mask'].to(dtype=torch.bool)
            pts_in = self._normalize_point_inputs(sfm_points['pts3d'].float(), mask)
            if self.use_offset_within_patch:
                off01 = self._xy2offset01(sfm_points['proj2d'].float())
            else:
                off01 = None
            feats = self.point_encoder(pts_in, off01)  # (B,M,D)
            pos = self._xy2tokpos(
                sfm_points['proj2d'].float(),
                main_tokens_pos,
            )  # (B,M,2) int64
            mask = mask.to(device=feats.device)  # (B,M)
        return feats, pos, mask

    def _decoder(self, f1, pos1, f2, pos2, sfm_points1=None, sfm_points2=None):
        final_output = [(f1, f2)]  # before projection

        # project to decoder dim
        f1 = self.decoder_embed(f1)
        f2 = self.decoder_embed(f2)

        orig_seq_len = f1.shape[1]  # original number of image tokens (same for both)
        assert f2.shape[1] == orig_seq_len, "we assumed both images have same number of tokens below"

        point_feats1 = None
        point_pos1 = None
        point_mask1 = None
        point_feats2 = None
        point_pos2 = None
        point_mask2 = None

        mask1 = None
        if sfm_points1 is not None:
            point_feats1, point_pos1, point_mask1 = self._prepare_point_tokens(sfm_points1, pos1)

        mask2 = None
        if sfm_points2 is not None:
            point_feats2, point_pos2, point_mask2 = self._prepare_point_tokens(sfm_points2, pos2)

        final_output.append((f1, f2))
        for blk_idx, (blk1, blk2) in enumerate(zip(self.dec_blocks, self.dec_blocks2)):
            if blk_idx == self.point_inject_block_idx:
                if point_feats1 is not None:
                    point_feats1 = point_feats1.to(dtype=f1.dtype)
                    f1 = torch.cat([f1, point_feats1], dim=1)
                    pos1 = torch.cat([pos1, point_pos1], dim=1)
                    mask1 = torch.ones((f1.shape[0], orig_seq_len), device=f1.device, dtype=torch.bool)
                    mask1 = torch.cat([mask1, point_mask1], dim=1)
                if point_feats2 is not None:
                    point_feats2 = point_feats2.to(dtype=f2.dtype)
                    f2 = torch.cat([f2, point_feats2], dim=1)
                    pos2 = torch.cat([pos2, point_pos2], dim=1)
                    mask2 = torch.ones((f2.shape[0], orig_seq_len), device=f2.device, dtype=torch.bool)
                    mask2 = torch.cat([mask2, point_mask2], dim=1)
                final_output[-1] = (f1, f2)

            # img1 side
            f1, _ = blk1(*final_output[-1][::+1], pos1, pos2, self_mask=mask1, cross_mask=mask2)
            # img2 side
            f2, _ = blk2(*final_output[-1][::-1], pos2, pos1, self_mask=mask2, cross_mask=mask1)
            # store the result
            final_output.append((f1, f2))

        # normalize last output
        del final_output[1]  # duplicate with final_output[0]
        final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))

        # Slice all intermediate outputs back to original image token length
        final_output = [(f1_[:, :orig_seq_len, :], f2_[:, :orig_seq_len, :])
                        for f1_, f2_ in final_output]

        return zip(*final_output)

    def forward(self, view1, view2):
        # encode the two images --> B,S,D
        (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encode_symmetrized(view1, view2)

        # combine all ref images into object-centric representation
        dec1, dec2 = self._decoder(feat1, pos1, feat2, pos2, extract_sfm_points(view1), extract_sfm_points(view2))
        with torch.amp.autocast('cuda', enabled=False):
            res1 = self._downstream_head(1, [tok.float() for tok in dec1], shape1)
            res2 = self._downstream_head(2, [tok.float() for tok in dec2], shape2)

        res2['pts3d_in_other_view'] = res2.pop('pts3d')  # predict view2's pts3d in view1's frame
        return res1, res2


def get_2d_embedding(xy, C, cat_coords=True):
    assert C % 2 == 0, "C must be even for sin/cos pairs"
    device = xy.device

    i = torch.arange(0, C // 2, device=device, dtype=torch.float32)  # (C/2,)
    freqs = (10000.0 ** (-i / (C // 2))) * math.pi  # (C/2,)
    freqs = freqs.view(1, 1, -1)

    def encode_axis(coord):
        args = coord.float() * freqs  # promote to fp32 for sin/cos stability
        out = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return out.to(dtype=xy.dtype)

    x, y = xy[..., 0:1], xy[..., 1:2]
    pe = torch.cat([encode_axis(x), encode_axis(y)], dim=-1)
    return torch.cat([xy, pe], dim=-1) if cat_coords else pe


def get_3d_embedding(xyz, C, cat_coords=True):
    assert C % 2 == 0, "C must be even for sin/cos pairs"
    device = xyz.device

    i = torch.arange(0, C // 2, device=device, dtype=torch.float32)  # (C/2,)
    freqs = (10000.0 ** (-i / (C // 2))) * math.pi  # (C/2,)
    freqs = freqs.view(1, 1, -1)

    def encode_axis(coord):
        args = coord.float() * freqs
        out = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return out.to(dtype=xyz.dtype)

    x, y, z = xyz[..., 0:1], xyz[..., 1:2], xyz[..., 2:3]
    pe = torch.cat([encode_axis(x), encode_axis(y), encode_axis(z)], dim=-1)
    return torch.cat([xyz, pe], dim=-1) if cat_coords else pe


class PointMLPDeep(nn.Module):
    """Deeper point encoder with early fusion (xyz+offset) and more capacity."""

    def __init__(self, out_dim=1024, enable_pos_enc=True, hidden=512,
                 C_xyz=256, C_off=128, cat_coords=True, use_offset=True,
                 use_score=False):
        super().__init__()
        self.enable_pos_enc = enable_pos_enc
        self.use_offset = use_offset
        self.use_score = use_score
        self.C_xyz = C_xyz
        self.C_off = C_off
        self.cat_coords = cat_coords

        if enable_pos_enc:
            dim_xyz_in = 3 * self.C_xyz + (3 if self.cat_coords else 0)
            dim_off_in = 2 * self.C_off + (2 if self.cat_coords else 0)
        else:
            dim_xyz_in = 3
            dim_off_in = 2

        # 3D geometry -> fusion
        self.xyz = nn.Sequential(
            nn.Linear(dim_xyz_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.norm_xyz = nn.LayerNorm(hidden)

        # within-patch offset in [0,1)^2 -> fusion
        if self.use_offset:
            self.off = nn.Sequential(
                nn.Linear(dim_off_in, hidden // 2),
                nn.ReLU(),
                nn.Linear(hidden // 2, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )
            self.norm_off = nn.LayerNorm(hidden)
        else:
            self.off = None
            self.norm_off = None

        if self.use_score:
            self.score = nn.Sequential(
                nn.Linear(1, hidden // 2),
                nn.ReLU(),
                nn.Linear(hidden // 2, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )
            self.norm_score = nn.LayerNorm(hidden)
        else:
            self.score = None
            self.norm_score = None

        # fusion -> output token
        self.post_fusion = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, pts3d, offset01, score=None):
        assert pts3d.ndim == 3 and pts3d.shape[-1] == 3
        assert torch.isfinite(pts3d).all()
        if self.use_offset:
            assert offset01.ndim == 3 and offset01.shape[-1] == 2
            assert pts3d.shape[:2] == offset01.shape[:2]
            assert torch.isfinite(offset01).all()
            assert (offset01 >= 0).all() and (offset01 < 1).all()
        else:
            assert offset01 is None

        if self.use_score:
            assert score is not None
            assert score.ndim == 2
            assert score.shape[:2] == pts3d.shape[:2]
            assert torch.isfinite(score).all()
            score = score.unsqueeze(-1)
        else:
            assert score is None

        # Apply positional encodings
        if self.enable_pos_enc:
            pts3d = get_3d_embedding(pts3d, C=self.C_xyz, cat_coords=self.cat_coords)
            if self.use_offset:
                offset01 = get_2d_embedding(offset01, C=self.C_off, cat_coords=self.cat_coords)

        x_xyz = self.norm_xyz(self.xyz(pts3d))
        if self.use_offset:
            x_off = self.norm_off(self.off(offset01))
            x = x_xyz + x_off
        else:
            x = x_xyz
        if self.use_score:
            x_score = self.norm_score(self.score(score))
            x = x + x_score
        x = self.post_fusion(x)
        return self.norm(x)


class AsymmetricMASt3RWithPointsInputV2(AsymmetricMASt3RWithPointsInputV1):
    """Variant that uses a deeper PointMLP with earlier fussion of xyz and offset."""

    def __init__(self, enable_pos_enc=True, use_offset_within_patch=True, use_scaffold_scores=False,
                 scaffold_score_log1p=True, **kwargs):
        super().__init__(use_offset_within_patch=use_offset_within_patch, **kwargs)
        self.use_scaffold_scores = bool(use_scaffold_scores)
        self.scaffold_score_log1p = bool(scaffold_score_log1p)
        self.point_encoder = PointMLPDeep(
            out_dim=self.decoder_embed.out_features,
            enable_pos_enc=enable_pos_enc,
            use_offset=self.use_offset_within_patch,
            use_score=self.use_scaffold_scores,
        )

    def _prepare_sfm_score(self, sfm_points):
        if not self.use_scaffold_scores:
            return None
        assert "score" in sfm_points, "use_scaffold_scores=True but sfm_points_score is missing"
        score = sfm_points["score"]
        assert score.dtype == torch.float32, f"sfm_points score must be float32, got {score.dtype}"
        assert score.ndim == 2, f"sfm_points score must be (B,M), got shape {tuple(score.shape)}"
        assert score.shape == sfm_points["mask"].shape, f"{tuple(score.shape)=} vs {tuple(sfm_points['mask'].shape)=}"
        assert torch.isfinite(score).all(), "sfm_points score has non-finite values"
        assert (score >= 0).all(), "sfm_points score must be non-negative"
        if self.scaffold_score_log1p:
            score = torch.log1p(score)
        return score

    def _prepare_point_tokens(self, sfm_points, main_tokens_pos):
        with torch.amp.autocast('cuda', enabled=False):
            assert sfm_points['pts3d'].dtype == torch.float32, f"got {sfm_points['pts3d'].dtype}"
            assert sfm_points['proj2d'].dtype == torch.float32, f"got {sfm_points['proj2d'].dtype}"
            mask = sfm_points['mask'].to(dtype=torch.bool)
            pts_in = self._normalize_point_inputs(sfm_points['pts3d'].float(), mask)
            if self.use_offset_within_patch:
                off01 = self._xy2offset01(sfm_points['proj2d'].float())
            else:
                off01 = None
            score = self._prepare_sfm_score(sfm_points)
            feats = self.point_encoder(pts_in, off01, score)  # (B,M,D)
            pos = self._xy2tokpos(
                sfm_points['proj2d'].float(),
                main_tokens_pos,
            )  # (B,M,2) int64
            mask = mask.to(device=feats.device, dtype=torch.bool)  # (B,M)
        return feats, pos, mask


class AsymmetricMASt3RWithPointsInputV3(AsymmetricMASt3RWithPointsInputV2):
    """Variant that aggregates per-patch points via averaging."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        D = self.decoder_embed.out_features
        self.post_agg_norm1 = nn.LayerNorm(D)
        self.post_agg_mlp = Mlp(in_features=D, hidden_features=4 * D, out_features=D, drop=0.0)
        self.post_agg_norm2 = nn.LayerNorm(D)

    def _prepare_point_tokens(self, sfm_points, main_tokens_pos):
        # Per-point features aggregated into per-patch tokens. Produces exactly HW tokens, masked where empty.
        with torch.amp.autocast('cuda', enabled=False):
            assert sfm_points['pts3d'].dtype == torch.float32, f"got {sfm_points['pts3d'].dtype}"
            assert sfm_points['proj2d'].dtype == torch.float32, f"got {sfm_points['proj2d'].dtype}"
            msk = sfm_points['mask'].to(dtype=torch.bool)
            pts_in = self._normalize_point_inputs(sfm_points['pts3d'].float(), msk)
            if self.use_offset_within_patch:
                off01 = self._xy2offset01(sfm_points['proj2d'].float())
            else:
                off01 = None
            score = self._prepare_sfm_score(sfm_points)
            feats = self.point_encoder(pts_in, off01, score)  # (B,M,D)
            msk = msk.to(device=feats.device, dtype=torch.bool)  # (B,M)

            # Patch grid geometry from main tokens (B,HW,2)
            # NOTE: within a batch we can have mixed portrait/landscape, so Htok/Wtok differ per-sample.
            B, HW, _ = main_tokens_pos.shape

            Htok_b = main_tokens_pos[..., 0].amax(dim=1).to(torch.int64) + 1  # (B,)
            Wtok_b = main_tokens_pos[..., 1].amax(dim=1).to(torch.int64) + 1  # (B,)
            HW_b = Htok_b * Wtok_b  # (B,)
            assert torch.all(HW_b == HW), (HW_b, HW)

            tok_yx = self._xy2tokpos(
                sfm_points['proj2d'].float(),
                main_tokens_pos,
            ).to(torch.int64)  # (B,M,2)

            # linearize with per-sample Wtok
            lin = tok_yx[..., 0] * Wtok_b[:, None] + tok_yx[..., 1]  # (B,M)
            assert (lin >= 0).all() and (lin < HW).all(), "sfm proj2d out of token grid after linearization"

            _, M, D = feats.shape
            dev = feats.device

            lin_off = lin + (torch.arange(B, device=dev, dtype=lin.dtype)[:, None] * HW)  # (B,M)
            lin_v = lin_off[msk]  # (N,)
            feat_v = feats[msk]  # (N,D)

            out = feats.new_zeros((B * HW, D))
            cnt = feats.new_zeros((B * HW, 1))
            out.index_add_(0, lin_v, feat_v)  # sum per patch
            cnt.index_add_(0, lin_v, torch.ones((lin_v.shape[0], 1), device=dev, dtype=cnt.dtype))
            out = out / cnt.clamp(min=1)  # average per patch, keep empty tokens at 0

            has = (cnt.squeeze(-1) > 0).view(B, HW)
            out = out.view(B, HW, D)

            # Use the patch grid positions directly (same as image tokens).
            tokpos = main_tokens_pos  # (B,HW,2)

            # Drop tokens without any points to avoid unnecessary computation downstream.
            # Pack per-sample (variable #tokens) into a single dense (B, Kmax, D) with a boolean mask.
            K_b = has.sum(dim=1)  # (B,)
            Kmax = int(K_b.max().item())
            if Kmax == 0:
                # No points anywhere: return empty tensors with correct dtypes/devices.
                out = out[:, :0, :]
                tokpos = tokpos[:, :0, :]
                has = has[:, :0]
            else:
                out_packed = out.new_zeros((B, Kmax, D))
                tokpos_packed = tokpos.new_zeros((B, Kmax, 2))
                has_packed = torch.zeros((B, Kmax), device=dev, dtype=torch.bool)

                out_keep = out[has]  # (sum(K_b), D)
                tokpos_keep = tokpos[has]  # (sum(K_b), 2)
                # Compute per-kept-item destination slot in [0, K_b[b]) for each sample b.
                # cumsum gives 1..K within each row; subtract 1 -> 0..K-1.
                slot = (has.to(torch.int64).cumsum(dim=1) - 1)[has]  # (sum(K_b),)
                b_idx = torch.arange(B, device=dev)[:, None].expand(B, HW)[has]  # (sum(K_b),)

                out_packed[b_idx, slot] = out_keep
                tokpos_packed[b_idx, slot] = tokpos_keep
                has_packed[b_idx, slot] = True

                out, tokpos, has = out_packed, tokpos_packed, has_packed

            assert has.any(0).all()
            assert out.shape[1] <= M

            # light post-aggregation refinement (residual)
            out = out + self.post_agg_mlp(self.post_agg_norm1(out))
            out = self.post_agg_norm2(out)

            # Ensure dropped tokens are zeroed
            out[has == False] = 0.0

            return out, tokpos, has


class AsymmetricMASt3RWithPointsInputV4(AsymmetricMASt3RWithPointsInputV3):
    """Variant that runs self-attention blocks on SfM tokens before injecting them into the decoder."""

    def __init__(
            self,
            point_self_attn_depth=4,
            iter0_external_pretrained="",
            iter1_external_pretrained="",
            point_force_mode="none",
            point_force_ratio_min=0.2,
            point_force_ratio_max=0.5,
            point_force_ratio_basis="image_tokens",
            point_force_apply_in_eval=False,
            point_force_add_only_probability=0.0,
            point_force_replace_ratio_min=0.0,
            point_force_replace_ratio_max=1.0,
            point_token_drop_ratio_min=0.0,
            point_token_drop_ratio_max=0.0,
            point_token_drop_apply_in_eval=False,
            point_shuffle_mode="none",
            iter_adapter_mode="none",
            iter_adapter_num_iters=4,
            iter_adapter_on_points=True,
            pow3r_point_inject_mode="none",
            pow3r_point_inject_block_idx=0,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.pow3r_point_inject_mode = str(pow3r_point_inject_mode)
        allowed_pow3r_modes = {"none", "encoder", "decoder", "encoder_pointmap", "decoder_pointmap"}
        if self.pow3r_point_inject_mode not in allowed_pow3r_modes:
            raise ValueError(
                f"Unknown pow3r_point_inject_mode={self.pow3r_point_inject_mode!r}; "
                f"expected one of {sorted(list(allowed_pow3r_modes))}."
            )
        self.pow3r_point_condition_kind = "pointmap" if self.pow3r_point_inject_mode.endswith("_pointmap") else "depth"
        self.pow3r_point_inject_location = self.pow3r_point_inject_mode.replace("_pointmap", "")
        self.pow3r_point_inject_block_idx = int(pow3r_point_inject_block_idx)
        if self.pow3r_point_inject_location == "encoder":
            if not (0 <= self.pow3r_point_inject_block_idx < len(self.enc_blocks)):
                raise ValueError(
                    "pow3r_point_inject_block_idx out of encoder range: "
                    f"{self.pow3r_point_inject_block_idx} for {len(self.enc_blocks)} blocks."
                )
        elif self.pow3r_point_inject_location == "decoder":
            if not (0 <= self.pow3r_point_inject_block_idx < len(self.dec_blocks)):
                raise ValueError(
                    "pow3r_point_inject_block_idx out of decoder range: "
                    f"{self.pow3r_point_inject_block_idx} for {len(self.dec_blocks)} blocks."
                )
        enc_dim = int(self.decoder_embed.in_features)
        dec_dim = int(self.decoder_embed.out_features)
        patch_size = int(self.patch_embed.patch_size[0])
        self.pow3r_point_encoder_patch_embed = None
        self.pow3r_point_encoder_embed = None
        self.pow3r_point_decoder_patch_embed = None
        self.pow3r_point_decoder_embed = None
        patch_embed_cls = (
            SparsePointmapPatchEmbedMlp
            if self.pow3r_point_condition_kind == "pointmap"
            else SparseDepthPatchEmbedMlp
        )
        if self.pow3r_point_inject_location == "encoder":
            self.pow3r_point_encoder_patch_embed = patch_embed_cls(
                img_size=self.patch_embed.img_size,
                patch_size=patch_size,
                embed_dim=enc_dim,
            )
            self.pow3r_point_encoder_embed = Mlp(
                in_features=enc_dim,
                hidden_features=4 * enc_dim,
                out_features=enc_dim,
                drop=0.0,
            )
        elif self.pow3r_point_inject_location == "decoder":
            self.pow3r_point_decoder_patch_embed = patch_embed_cls(
                img_size=self.patch_embed.img_size,
                patch_size=patch_size,
                embed_dim=dec_dim,
            )
            self.pow3r_point_decoder_embed = Mlp(
                in_features=dec_dim,
                hidden_features=4 * dec_dim,
                out_features=dec_dim,
                drop=0.0,
            )
        self.point_force_mode = str(point_force_mode)
        allowed_point_force_modes = {
            "none",
            "mask_rgb",
            "replace_with_points",
            "add_with_points",
            "add_or_replace_with_points",
            "gate_with_points",
        }
        if self.point_force_mode not in allowed_point_force_modes:
            raise ValueError(
                f"Unknown point_force_mode={self.point_force_mode!r}; "
                f"expected one of {sorted(list(allowed_point_force_modes))}."
            )
        self.point_force_ratio_min = float(point_force_ratio_min)
        self.point_force_ratio_max = float(point_force_ratio_max)
        if self.point_force_ratio_min < 0.0 or self.point_force_ratio_min > 1.0:
            raise ValueError(
                f"point_force_ratio_min must be in [0,1], got {self.point_force_ratio_min}."
            )
        if self.point_force_ratio_max < 0.0 or self.point_force_ratio_max > 1.0:
            raise ValueError(
                f"point_force_ratio_max must be in [0,1], got {self.point_force_ratio_max}."
            )
        if self.point_force_ratio_max < self.point_force_ratio_min:
            raise ValueError(
                f"point_force_ratio_max ({self.point_force_ratio_max}) must be >= "
                f"point_force_ratio_min ({self.point_force_ratio_min})."
            )
        self.point_force_ratio_basis = str(point_force_ratio_basis)
        allowed_ratio_bases = {"image_tokens", "eligible_tokens"}
        if self.point_force_ratio_basis not in allowed_ratio_bases:
            raise ValueError(
                f"Unknown point_force_ratio_basis={self.point_force_ratio_basis!r}; "
                f"expected one of {sorted(list(allowed_ratio_bases))}."
            )
        self.point_force_apply_in_eval = bool(point_force_apply_in_eval)
        self.point_force_add_only_probability = float(point_force_add_only_probability)
        if self.point_force_add_only_probability < 0.0 or self.point_force_add_only_probability > 1.0:
            raise ValueError(
                f"point_force_add_only_probability must be in [0,1], got {self.point_force_add_only_probability}."
            )
        self.point_force_replace_ratio_min = float(point_force_replace_ratio_min)
        self.point_force_replace_ratio_max = float(point_force_replace_ratio_max)
        if self.point_force_replace_ratio_min < 0.0 or self.point_force_replace_ratio_min > 1.0:
            raise ValueError(
                f"point_force_replace_ratio_min must be in [0,1], got {self.point_force_replace_ratio_min}."
            )
        if self.point_force_replace_ratio_max < 0.0 or self.point_force_replace_ratio_max > 1.0:
            raise ValueError(
                f"point_force_replace_ratio_max must be in [0,1], got {self.point_force_replace_ratio_max}."
            )
        if self.point_force_replace_ratio_max < self.point_force_replace_ratio_min:
            raise ValueError(
                f"point_force_replace_ratio_max ({self.point_force_replace_ratio_max}) must be >= "
                f"point_force_replace_ratio_min ({self.point_force_replace_ratio_min})."
            )
        self.point_token_drop_ratio_min = float(point_token_drop_ratio_min)
        self.point_token_drop_ratio_max = float(point_token_drop_ratio_max)
        if self.point_token_drop_ratio_min < 0.0 or self.point_token_drop_ratio_min > 1.0:
            raise ValueError(
                f"point_token_drop_ratio_min must be in [0,1], got {self.point_token_drop_ratio_min}."
            )
        if self.point_token_drop_ratio_max < 0.0 or self.point_token_drop_ratio_max > 1.0:
            raise ValueError(
                f"point_token_drop_ratio_max must be in [0,1], got {self.point_token_drop_ratio_max}."
            )
        if self.point_token_drop_ratio_max < self.point_token_drop_ratio_min:
            raise ValueError(
                f"point_token_drop_ratio_max ({self.point_token_drop_ratio_max}) must be >= "
                f"point_token_drop_ratio_min ({self.point_token_drop_ratio_min})."
            )
        self.point_token_drop_apply_in_eval = bool(point_token_drop_apply_in_eval)
        self.point_force_mask_token = nn.Parameter(torch.zeros(1, 1, self.decoder_embed.out_features))
        nn.init.trunc_normal_(self.point_force_mask_token, std=.02)
        D = self.decoder_embed.out_features
        gate_hidden = D
        if gate_hidden < 1:
            raise ValueError(
                f"invalid hidden dim for point_force_gate: {gate_hidden}."
            )
        self.point_force_gate = nn.Sequential(
            nn.Linear(2 * D, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        with torch.no_grad():
            nn.init.zeros_(self.point_force_gate[-1].weight)
            self.point_force_gate[-1].bias.fill_(-2.0)
        self.point_shuffle_mode = str(point_shuffle_mode)
        allowed_point_shuffle_modes = {"none", "permute_within_sample"}
        if self.point_shuffle_mode not in allowed_point_shuffle_modes:
            raise ValueError(
                f"Unknown point_shuffle_mode={self.point_shuffle_mode!r}; "
                f"expected one of {sorted(list(allowed_point_shuffle_modes))}."
            )
        self.iter_adapter_mode = str(iter_adapter_mode)
        allowed_iter_adapter_modes = {"none", "film"}
        if self.iter_adapter_mode not in allowed_iter_adapter_modes:
            raise ValueError(
                f"Unknown iter_adapter_mode={self.iter_adapter_mode!r}; "
                f"expected one of {sorted(list(allowed_iter_adapter_modes))}."
            )
        self.iter_adapter_num_iters = int(iter_adapter_num_iters)
        if self.iter_adapter_num_iters < 1:
            raise ValueError(f"iter_adapter_num_iters must be >= 1, got {self.iter_adapter_num_iters}.")
        self.iter_adapter_on_points = bool(iter_adapter_on_points)
        self.iter_adapter_embed = None
        self.iter_adapter_proj = None
        if self.iter_adapter_mode != "none":
            self.iter_adapter_embed = nn.Embedding(self.iter_adapter_num_iters, D)
            self.iter_adapter_proj = nn.Linear(D, 2 * D)
            with torch.no_grad():
                nn.init.zeros_(self.iter_adapter_proj.weight)
                nn.init.zeros_(self.iter_adapter_proj.bias)
        dim = self.decoder_embed.out_features
        num_heads = getattr(self.dec_blocks[0].attn, "num_heads", 12)
        self.point_blocks = nn.ModuleList([
            Block(dim=dim, num_heads=num_heads, rope=self.rope, qkv_bias=True, attn_entropy_training_num_tokens=1024)
            for _ in range(point_self_attn_depth)
        ])
        self.iter0_external_pretrained = str(iter0_external_pretrained).strip()
        self.iter1_external_pretrained = str(iter1_external_pretrained).strip()
        self.__dict__["_iter0_external_model"] = None
        self.__dict__["_iter0_external_model_device"] = None
        self.__dict__["_iter1_external_model"] = None
        self.__dict__["_iter1_external_model_device"] = None
        self.__dict__["_external_iter_model_cache_by_path"] = {}
        self._init_external_iter_model(0, self.iter0_external_pretrained)
        self._init_external_iter_model(1, self.iter1_external_pretrained)

    def _external_iter_keys(self, iter_idx):
        idx = int(iter_idx)
        if idx == 0:
            return "_iter0_external_model", "_iter0_external_model_device", "iter0_external_pretrained"
        if idx == 1:
            return "_iter1_external_model", "_iter1_external_model_device", "iter1_external_pretrained"
        return None

    def _init_external_iter_model(self, iter_idx, ckpt_path):
        keys = self._external_iter_keys(iter_idx)
        if keys is None:
            raise AssertionError(f"unsupported external iter index: {iter_idx}")
        model_key, device_key, attr_name = keys
        self.__dict__[model_key] = None
        self.__dict__[device_key] = None
        path = str(ckpt_path).strip()
        setattr(self, attr_name, path)
        if path == "":
            return
        cache = self.__dict__.get("_external_iter_model_cache_by_path", None)
        if cache is None:
            cache = {}
            self.__dict__["_external_iter_model_cache_by_path"] = cache
        ext_cached = cache.get(path, None)
        if ext_cached is not None:
            self.__dict__[model_key] = ext_cached
            return
        if os.path.isfile(path) is False:
            raise ValueError(f"{attr_name} does not exist: {path}")
        ext = load_model(
            path,
            device="cpu",
            verbose=True,
            disable_iter0_external_pretrained=True,
            disable_iter1_external_pretrained=True,
            force_landscape_only=self.landscape_only,
            rewrite_manyar_patch_embed=False,
        )
        if self.patch_embed_cls == "ManyAR_PatchEmbed":
            ext_cls = getattr(ext, "patch_embed_cls", None)
            if ext_cls != "ManyAR_PatchEmbed":
                raise AssertionError(
                    "external iter model patch_embed mismatch: "
                    f"main={self.patch_embed_cls}, external={ext_cls}"
                )
        if hasattr(ext, "_disable_external_iter_models"):
            ext._disable_external_iter_models()
        else:
            if hasattr(ext, "_disable_iter0_external_model"):
                ext._disable_iter0_external_model()
            if hasattr(ext, "_disable_iter1_external_model"):
                ext._disable_iter1_external_model()
        ext.eval()
        for p in ext.parameters():
            p.requires_grad_(False)
        cache[path] = ext
        self.__dict__[model_key] = ext

    def _disable_external_iter_models(self):
        self._disable_iter0_external_model()
        self._disable_iter1_external_model()
        self.__dict__["_external_iter_model_cache_by_path"] = {}

    def _disable_iter0_external_model(self):
        self.iter0_external_pretrained = ""
        self.__dict__["_iter0_external_model"] = None
        self.__dict__["_iter0_external_model_device"] = None

    def _disable_iter1_external_model(self):
        self.iter1_external_pretrained = ""
        self.__dict__["_iter1_external_model"] = None
        self.__dict__["_iter1_external_model_device"] = None

    def use_external_iter0_for_iter(self, iter_idx):
        ext = self.__dict__.get("_iter0_external_model", None)
        return bool(ext is not None and int(iter_idx) == 0)

    def use_external_iter1_for_iter(self, iter_idx):
        ext = self.__dict__.get("_iter1_external_model", None)
        return bool(ext is not None and int(iter_idx) == 1)

    def use_external_model_for_iter(self, iter_idx):
        if self.use_external_iter0_for_iter(iter_idx):
            return True
        if self.use_external_iter1_for_iter(iter_idx):
            return True
        return False

    def skip_loss_for_iter(self, iter_idx):
        return self.use_external_model_for_iter(iter_idx)

    def _run_external_iter0_forward(self, view1, view2):
        return self._run_external_iter_forward(view1, view2, iter_idx=0)

    def _run_external_iter_forward(self, view1, view2, iter_idx):
        keys = self._external_iter_keys(iter_idx)
        if keys is None:
            raise AssertionError(f"external forward requested for unsupported iter_idx={iter_idx}")
        model_key, device_key, _ = keys
        ext = self.__dict__.get(model_key, None)
        if ext is None:
            raise AssertionError(f"external forward requested for iter_idx={iter_idx}, but model is missing.")
        target_device = view1["img"].device
        ext_device = self.__dict__.get(device_key, None)
        if ext_device != target_device:
            ext = ext.to(target_device)
            ext.eval()
            for p in ext.parameters():
                p.requires_grad_(False)
            keys0 = self._external_iter_keys(0)
            keys1 = self._external_iter_keys(1)
            for mk, dk, _ in (keys0, keys1):
                ext_m = self.__dict__.get(mk, None)
                if ext_m is ext:
                    self.__dict__[mk] = ext
                    self.__dict__[dk] = target_device
            self.__dict__[model_key] = ext
            self.__dict__[device_key] = target_device

        with torch.no_grad():
            return ext(view1, view2)

    @staticmethod
    def _slice_sfm_points(sfm_points, sl):
        if sfm_points is None:
            return None
        return {
            key: (value[sl] if torch.is_tensor(value) else value)
            for key, value in sfm_points.items()
        }

    @staticmethod
    def _cat_sfm_points(sfm_points1, sfm_points2):
        if sfm_points1 is None and sfm_points2 is None:
            return None
        if sfm_points1 is None or sfm_points2 is None:
            raise AssertionError("Pow3R-style paired encoding requires SfM points on both views or neither.")
        out = {}
        for key in sfm_points1.keys():
            value1 = sfm_points1[key]
            value2 = sfm_points2[key]
            if not torch.is_tensor(value1) or not torch.is_tensor(value2):
                raise TypeError(f"SfM point field {key!r} must be tensor-valued.")
            out[key] = torch.cat((value1, value2), dim=0)
        return out

    @staticmethod
    def _cat_optional_tensor(value1, value2, *, name):
        if value1 is None and value2 is None:
            return None
        if value1 is None or value2 is None:
            raise AssertionError(f"Cannot concatenate optional tensor {name}: one side is missing.")
        return torch.cat((value1, value2), dim=0)

    @staticmethod
    def _transform_sfm_points_to_camera_frame(pts3d, sfm_points, source_camera_pose, target_camera_pose):
        if source_camera_pose is None and target_camera_pose is None:
            return pts3d
        if source_camera_pose is None or target_camera_pose is None:
            raise AssertionError("Pow3R-style depth injection requires both source and target camera poses.")
        source_c2w = source_camera_pose.to(device=pts3d.device, dtype=torch.float32)
        target_c2w = target_camera_pose.to(device=pts3d.device, dtype=torch.float32)
        if source_c2w.shape != target_c2w.shape or source_c2w.shape != (pts3d.shape[0], 4, 4):
            raise AssertionError(
                "Pow3R-style depth pose shape mismatch: "
                f"source={tuple(source_c2w.shape)} target={tuple(target_c2w.shape)} pts={tuple(pts3d.shape)}."
            )
        pose_scale = sfm_points.get("camera_pose_scale")
        if pose_scale is not None:
            scale = pose_scale.to(device=pts3d.device, dtype=torch.float32).reshape(-1)
            if scale.shape != (pts3d.shape[0],):
                raise AssertionError(f"sfm camera_pose_scale must be [B], got {tuple(scale.shape)}.")
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            if not torch.isfinite(scale).all():
                raise AssertionError("sfm camera_pose_scale contains non-finite values.")
            source_c2w = source_c2w.clone()
            target_c2w = target_c2w.clone()
            source_c2w[:, :3, 3] = source_c2w[:, :3, 3] * scale[:, None]
            target_c2w[:, :3, 3] = target_c2w[:, :3, 3] * scale[:, None]

        target_w2c = torch.linalg.inv(target_c2w)
        points_world = torch.einsum("bij,bmj->bmi", source_c2w[:, :3, :3], pts3d) + source_c2w[:, None, :3, 3]
        return torch.einsum("bij,bmj->bmi", target_w2c[:, :3, :3], points_world) + target_w2c[:, None, :3, 3]

    def _sfm_points_to_pow3r_depth_image(self, sfm_points, image, *, source_camera_pose=None, target_camera_pose=None):
        if sfm_points is None:
            return None
        with torch.amp.autocast('cuda', enabled=False):
            if image.ndim != 4 or image.shape[1] != 3:
                raise AssertionError(f"expected image shape (B,3,H,W), got {tuple(image.shape)}.")
            B, _, H, W = image.shape
            pts3d = sfm_points["pts3d"].to(device=image.device, dtype=torch.float32)
            proj2d = sfm_points["proj2d"].to(device=image.device, dtype=torch.float32)
            mask = sfm_points["mask"].to(device=image.device, dtype=torch.bool)
            if pts3d.ndim != 3 or pts3d.shape[-1] != 3:
                raise AssertionError(f"sfm pts3d must be (B,M,3), got {tuple(pts3d.shape)}.")
            if proj2d.shape != pts3d.shape[:2] + (2,):
                raise AssertionError(f"sfm proj2d shape mismatch: {tuple(proj2d.shape)} vs {tuple(pts3d.shape)}.")
            if mask.shape != pts3d.shape[:2]:
                raise AssertionError(f"sfm mask shape mismatch: {tuple(mask.shape)} vs {tuple(pts3d.shape)}.")
            if pts3d.shape[0] != B:
                raise AssertionError(f"sfm batch size {pts3d.shape[0]} does not match image batch size {B}.")

            pts3d = self._transform_sfm_points_to_camera_frame(
                pts3d,
                sfm_points,
                source_camera_pose,
                target_camera_pose,
            )
            depth = pts3d[..., 2]
            valid = (
                mask
                & torch.isfinite(pts3d).all(dim=-1)
                & torch.isfinite(proj2d).all(dim=-1)
                & torch.isfinite(depth)
                & (depth > 0.0)
            )
            xy = torch.round(proj2d).to(torch.long)
            x = xy[..., 0]
            y = xy[..., 1]
            in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            bad = valid & (~in_bounds)
            if bad.any():
                bm = torch.nonzero(bad, as_tuple=False)[0]
                b = int(bm[0].item())
                m = int(bm[1].item())
                raise AssertionError(
                    "sfm proj2d out of image bounds for Pow3R-style sparse-depth rasterization: "
                    f"b={b} m={m} proj2d=({float(proj2d[b, m, 0].item())},"
                    f"{float(proj2d[b, m, 1].item())}) image=(H={H},W={W})."
                )
            valid = valid & in_bounds
            valid_rows = valid.any(dim=1)
            if not bool(valid_rows.all().item()):
                bad_rows = torch.nonzero(~valid_rows, as_tuple=False).flatten().tolist()[:8]
                raw_counts = mask.sum(dim=1).detach().cpu().tolist()
                raise AssertionError(
                    "Pow3R-style sparse-depth rasterization produced zero valid support pixels "
                    f"for batch rows {bad_rows}; raw SfM mask counts={raw_counts}."
                )

            flat_size = B * H * W
            depth_sum = torch.zeros((flat_size,), device=image.device, dtype=torch.float32)
            count = torch.zeros((flat_size,), device=image.device, dtype=torch.float32)
            if valid.any():
                batch_offset = torch.arange(B, device=image.device, dtype=torch.long)[:, None] * (H * W)
                lin = batch_offset + y.clamp(min=0, max=max(H - 1, 0)) * W + x.clamp(min=0, max=max(W - 1, 0))
                lin_v = lin[valid]
                depth_sum.index_add_(0, lin_v, depth[valid])
                count.index_add_(0, lin_v, torch.ones_like(depth[valid], dtype=torch.float32))

            depth_img = depth_sum.view(B, H, W) / count.view(B, H, W).clamp(min=1.0)
            mask_img = count.view(B, H, W) > 0
            depth_norm = torch.zeros_like(depth_img)
            for b in range(B):
                mb = mask_img[b]
                if bool(mb.any().item()) is False:
                    continue
                mean_depth = depth_img[b, mb].mean().clamp(min=1e-6)
                depth_norm[b, mb] = depth_img[b, mb] / mean_depth
            return torch.stack((depth_norm, mask_img.to(dtype=torch.float32)), dim=1)

    def _sfm_points_to_pow3r_pointmap_image(self, sfm_points, image):
        if sfm_points is None:
            return None
        with torch.amp.autocast('cuda', enabled=False):
            if image.ndim != 4 or image.shape[1] != 3:
                raise AssertionError(f"expected image shape (B,3,H,W), got {tuple(image.shape)}.")
            B, _, H, W = image.shape
            pts3d = sfm_points["pts3d"].to(device=image.device, dtype=torch.float32)
            proj2d = sfm_points["proj2d"].to(device=image.device, dtype=torch.float32)
            mask = sfm_points["mask"].to(device=image.device, dtype=torch.bool)
            if pts3d.ndim != 3 or pts3d.shape[-1] != 3:
                raise AssertionError(f"sfm pts3d must be (B,M,3), got {tuple(pts3d.shape)}.")
            if proj2d.shape != pts3d.shape[:2] + (2,):
                raise AssertionError(f"sfm proj2d shape mismatch: {tuple(proj2d.shape)} vs {tuple(pts3d.shape)}.")
            if mask.shape != pts3d.shape[:2]:
                raise AssertionError(f"sfm mask shape mismatch: {tuple(mask.shape)} vs {tuple(pts3d.shape)}.")
            if pts3d.shape[0] != B:
                raise AssertionError(f"sfm batch size {pts3d.shape[0]} does not match image batch size {B}.")

            # Pointmap ablations rasterize the same pair-reference 3D scaffold
            # that normal Scaffold3D point tokens see. Unlike the Pow3R-depth
            # ablation, this path intentionally does not need cameras/poses.
            pts_norm = self._normalize_point_inputs(pts3d, mask)
            valid = (
                mask
                & torch.isfinite(pts_norm).all(dim=-1)
                & torch.isfinite(proj2d).all(dim=-1)
            )
            xy = torch.round(proj2d).to(torch.long)
            x = xy[..., 0]
            y = xy[..., 1]
            in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            bad = valid & (~in_bounds)
            if bad.any():
                bm = torch.nonzero(bad, as_tuple=False)[0]
                b = int(bm[0].item())
                m = int(bm[1].item())
                raise AssertionError(
                    "sfm proj2d out of image bounds for Pow3R-style sparse-pointmap rasterization: "
                    f"b={b} m={m} proj2d=({float(proj2d[b, m, 0].item())},"
                    f"{float(proj2d[b, m, 1].item())}) image=(H={H},W={W})."
                )
            valid = valid & in_bounds
            valid_rows = valid.any(dim=1)
            if not bool(valid_rows.all().item()):
                bad_rows = torch.nonzero(~valid_rows, as_tuple=False).flatten().tolist()[:8]
                raw_counts = mask.sum(dim=1).detach().cpu().tolist()
                raise AssertionError(
                    "Pow3R-style sparse-pointmap rasterization produced zero valid support pixels "
                    f"for batch rows {bad_rows}; raw SfM mask counts={raw_counts}."
                )

            flat_size = B * H * W
            xyz_sum = torch.zeros((flat_size, 3), device=image.device, dtype=torch.float32)
            count = torch.zeros((flat_size,), device=image.device, dtype=torch.float32)
            if valid.any():
                batch_offset = torch.arange(B, device=image.device, dtype=torch.long)[:, None] * (H * W)
                lin = batch_offset + y.clamp(min=0, max=max(H - 1, 0)) * W + x.clamp(min=0, max=max(W - 1, 0))
                lin_v = lin[valid]
                xyz_sum.index_add_(0, lin_v, pts_norm[valid])
                count.index_add_(0, lin_v, torch.ones_like(count[lin_v], dtype=torch.float32))

            xyz_img = xyz_sum.view(B, H, W, 3) / count.view(B, H, W, 1).clamp(min=1.0)
            mask_img = count.view(B, H, W) > 0
            xyz_img = xyz_img.permute(0, 3, 1, 2).contiguous()
            return torch.cat((xyz_img, mask_img[:, None].to(dtype=torch.float32)), dim=1)

    def _encode_pow3r_point_patch(
            self,
            sfm_points,
            image,
            true_shape,
            patch_embed,
            *,
            source_camera_pose=None,
            target_camera_pose=None,
    ):
        if patch_embed is None:
            return None, None
        if self.pow3r_point_condition_kind == "depth":
            condition = self._sfm_points_to_pow3r_depth_image(
                sfm_points,
                image,
                source_camera_pose=source_camera_pose,
                target_camera_pose=target_camera_pose,
            )
        elif self.pow3r_point_condition_kind == "pointmap":
            condition = self._sfm_points_to_pow3r_pointmap_image(sfm_points, image)
        else:
            raise AssertionError(f"Unknown pow3r_point_condition_kind={self.pow3r_point_condition_kind!r}.")
        if condition is None:
            return None, None
        feats, pos = patch_embed(condition.to(dtype=image.dtype), true_shape=true_shape)
        return feats, pos

    @staticmethod
    def _assert_same_token_positions(name, pos_a, pos_b):
        if pos_a is None or pos_b is None:
            return
        if pos_a.shape != pos_b.shape or not torch.equal(pos_a, pos_b):
            raise AssertionError(
                f"{name} token positions do not match image token positions: "
                f"{tuple(pos_a.shape)} vs {tuple(pos_b.shape)}."
            )

    def _encode_image_pow3r_points(self, image, true_shape, sfm_points, source_camera_pose=None, target_camera_pose=None):
        x, pos = self.patch_embed(image, true_shape=true_shape)
        cond, cond_pos = self._encode_pow3r_point_patch(
            sfm_points,
            image,
            true_shape,
            self.pow3r_point_encoder_patch_embed,
            source_camera_pose=source_camera_pose,
            target_camera_pose=target_camera_pose,
        )
        self._assert_same_token_positions(f"Pow3R encoder sparse-{self.pow3r_point_condition_kind}", pos, cond_pos)

        assert self.enc_pos_embed is None
        for blk_idx, blk in enumerate(self.enc_blocks):
            if cond is not None and blk_idx == self.pow3r_point_inject_block_idx:
                # Pow3R-style ablations inject a patchified sparse condition into an
                # encoder block rather than creating separate sparse point tokens.
                # Keeping the same patch-grid contract isolates tokenization/injection style.
                x = x + blk.drop_path(blk.attn(blk.norm1(x), pos))
                x = x + self.pow3r_point_encoder_embed(cond.to(dtype=x.dtype))
                x = x + blk.drop_path(blk.mlp(blk.norm2(x)))
            else:
                x = blk(x, pos)
        x = self.enc_norm(x)
        return x, pos, None

    def _encode_image_pairs_pow3r_points(
            self,
            img1,
            img2,
            true_shape1,
            true_shape2,
            sfm_points1,
            sfm_points2,
            camera_pose1=None,
            camera_pose2=None,
    ):
        if (
            self.pow3r_point_condition_kind == "depth"
            and (sfm_points1 is not None or sfm_points2 is not None)
            and (camera_pose1 is None or camera_pose2 is None)
        ):
            raise AssertionError(
                "Pow3R-style depth injection requires camera_pose on both views so view2 points can be "
                "converted from the pair reference frame to view2's own depth frame."
            )
        if img1.shape[-2:] != img2.shape[-2:]:
            raise AssertionError(
                "Pow3R-style encoder conditioning only supports equal image tensor sizes in the fixed H17 protocol; "
                f"got view1={tuple(img1.shape[-2:])}, view2={tuple(img2.shape[-2:])}."
            )
        sfm_points = self._cat_sfm_points(sfm_points1, sfm_points2)
        source_pose = None
        target_pose = None
        if self.pow3r_point_condition_kind == "depth":
            source_pose = self._cat_optional_tensor(camera_pose1, camera_pose1, name="pow3r_source_camera_pose")
            target_pose = self._cat_optional_tensor(camera_pose1, camera_pose2, name="pow3r_target_camera_pose")
        out, pos, _ = self._encode_image_pow3r_points(
            torch.cat((img1, img2), dim=0),
            torch.cat((true_shape1, true_shape2), dim=0),
            sfm_points,
            source_camera_pose=source_pose,
            target_camera_pose=target_pose,
        )
        out, out2 = out.chunk(2, dim=0)
        pos, pos2 = pos.chunk(2, dim=0)
        return out, out2, pos, pos2

    def _encode_symmetrized_pow3r_points(self, view1, view2):
        img1 = view1['img']
        img2 = view2['img']
        B = img1.shape[0]
        shape1 = view1.get('true_shape', torch.tensor(img1.shape[-2:], device=img1.device)[None].repeat(B, 1))
        shape2 = view2.get('true_shape', torch.tensor(img2.shape[-2:], device=img2.device)[None].repeat(B, 1))
        sfm_points1 = extract_pow3r_sfm_points(view1)
        sfm_points2 = extract_pow3r_sfm_points(view2)
        camera_pose1 = None
        camera_pose2 = None
        if self.pow3r_point_condition_kind == "depth":
            camera_pose1 = extract_pow3r_sfm_camera_pose(view1)
            camera_pose2 = extract_pow3r_sfm_camera_pose(view2)

        # Standard MASt3R can encode only the even half of a symmetrized batch
        # and interleave features, because image-only encoder features are
        # direction-invariant. Pow3R-style encoder conditioning is not: the
        # sparse condition is row-specific, so the reverse row must receive its
        # own condition instead of reusing the forward-row fast path.
        feat1, feat2, pos1, pos2 = self._encode_image_pairs_pow3r_points(
            img1,
            img2,
            shape1,
            shape2,
            sfm_points1,
            sfm_points2,
            camera_pose1=camera_pose1,
            camera_pose2=camera_pose2,
        )
        return (shape1, shape2), (feat1, feat2), (pos1, pos2)

    def _prepare_point_tokens(self, sfm_points, pos_ref):
        with torch.amp.autocast('cuda', enabled=False):
            feats, pos, mask = super()._prepare_point_tokens(sfm_points, pos_ref)
            active_batches = mask.any(dim=1)
            if active_batches.any():
                feats_active = feats[active_batches]
                pos_active = pos[active_batches]
                mask_active = mask[active_batches]
                for _, blk in enumerate(self.point_blocks):
                    feats_active = blk(feats_active, pos_active, mask=mask_active)
                feats[active_batches] = feats_active
            feats = self._maybe_shuffle_point_features(feats, mask)
        return feats, pos, mask

    def _maybe_shuffle_point_features(self, feats, mask):
        if self.point_shuffle_mode == "none":
            return feats
        assert self.point_shuffle_mode == "permute_within_sample"
        B = feats.shape[0]
        out = feats.clone()
        for b in range(B):
            valid = torch.nonzero(mask[b], as_tuple=False).squeeze(1)
            n = int(valid.numel())
            if n <= 1:
                continue
            perm = torch.randperm(n, device=feats.device)
            out[b, valid] = out[b, valid[perm]]
        return out

    def _extract_iter_idx(self, view1, view2):
        val1 = view1.get("sfm_iter_idx", None)
        val2 = view2.get("sfm_iter_idx", None)
        if val1 is None and val2 is None:
            return 0
        if val1 is None or val2 is None:
            raise AssertionError("sfm_iter_idx must be present in both views or neither.")

        def _to_int(name, val):
            if isinstance(val, int):
                return int(val)
            if isinstance(val, torch.Tensor):
                if val.numel() == 0:
                    raise AssertionError(f"{name} is an empty tensor.")
                vals = torch.unique(val.detach().to(torch.long))
                if vals.numel() != 1:
                    raise AssertionError(f"{name} must be constant across batch, got {vals.tolist()}.")
                return int(vals.item())
            raise AssertionError(f"{name} must be int or torch.Tensor, got {type(val)}.")

        i1 = _to_int("view1.sfm_iter_idx", val1)
        i2 = _to_int("view2.sfm_iter_idx", val2)
        if i1 != i2:
            raise AssertionError(f"sfm_iter_idx mismatch: view1={i1}, view2={i2}.")
        return i1

    @staticmethod
    def _pow3r_sfm_valid_counts(sfm_points, *, name):
        if sfm_points is None:
            return None
        missing = [key for key in ("pts3d", "proj2d", "mask") if key not in sfm_points]
        if missing:
            raise AssertionError(f"{name} is missing required SfM fields for Pow3R conditioning: {missing}.")
        pts3d = sfm_points["pts3d"]
        proj2d = sfm_points["proj2d"]
        mask = sfm_points["mask"]
        if not torch.is_tensor(pts3d) or not torch.is_tensor(proj2d) or not torch.is_tensor(mask):
            raise AssertionError(f"{name} SfM fields must be tensors.")
        if pts3d.ndim != 3 or pts3d.shape[-1] != 3:
            raise AssertionError(f"{name}.pts3d must be [B,M,3], got {tuple(pts3d.shape)}.")
        if proj2d.shape != pts3d.shape[:2] + (2,):
            raise AssertionError(f"{name}.proj2d shape mismatch: {tuple(proj2d.shape)} vs {tuple(pts3d.shape)}.")
        if mask.shape != pts3d.shape[:2]:
            raise AssertionError(f"{name}.mask shape mismatch: {tuple(mask.shape)} vs {tuple(pts3d.shape)}.")
        valid = mask.to(dtype=torch.bool) & torch.isfinite(pts3d).all(dim=-1) & torch.isfinite(proj2d).all(dim=-1)
        return valid.sum(dim=1)

    def _validate_pow3r_sfm_points_for_iter(self, sfm_points1, sfm_points2, iter_idx):
        if self.pow3r_point_inject_mode == "none":
            return
        if int(iter_idx) not in (0, 1):
            raise AssertionError(
                f"Pow3R-style conditioning only supports the fixed iter00/iter01 protocol; got iter_idx={iter_idx}."
            )
        if int(iter_idx) == 0:
            return
        if self._pow3r_eval_should_use_image_only_fallback(sfm_points1, sfm_points2, iter_idx):
            return
        if sfm_points1 is None or sfm_points2 is None:
            raise AssertionError(
                f"pow3r_point_inject_mode={self.pow3r_point_inject_mode!r} requires SfM points on iter01; "
                f"got view1={sfm_points1 is not None}, view2={sfm_points2 is not None}."
            )
        counts1 = self._pow3r_sfm_valid_counts(sfm_points1, name="view1")
        counts2 = self._pow3r_sfm_valid_counts(sfm_points2, name="view2")
        if (counts1 <= 0).any() or (counts2 <= 0).any():
            bad1 = torch.nonzero(counts1 <= 0, as_tuple=False).flatten().tolist()
            bad2 = torch.nonzero(counts2 <= 0, as_tuple=False).flatten().tolist()
            raise AssertionError(
                "Pow3R-style conditioning requires non-empty SfM support for every iter01 batch row; "
                f"empty view1 rows={bad1}, empty view2 rows={bad2}."
            )

    def _pow3r_eval_should_use_image_only_fallback(self, sfm_points1, sfm_points2, iter_idx):
        if self.training or self.pow3r_point_inject_mode == "none" or int(iter_idx) != 1:
            return False
        if sfm_points1 is None or sfm_points2 is None:
            return True
        counts1 = self._pow3r_sfm_valid_counts(sfm_points1, name="view1")
        counts2 = self._pow3r_sfm_valid_counts(sfm_points2, name="view2")
        return bool((counts1 <= 0).any().item() or (counts2 <= 0).any().item())

    def _apply_iter_adapter(self, toks, iter_idx):
        if self.iter_adapter_mode == "none":
            return toks
        if iter_idx < 0:
            raise AssertionError(f"iter_idx must be >= 0, got {iter_idx}.")
        idx = min(int(iter_idx), self.iter_adapter_num_iters - 1)
        emb = self.iter_adapter_embed.weight[idx:idx + 1]
        gb = self.iter_adapter_proj(emb.to(torch.float32))[0]
        g, b = torch.chunk(gb, 2, dim=0)
        g = g.to(dtype=toks.dtype)[None, None, :]
        b = b.to(dtype=toks.dtype)[None, None, :]
        return toks * (1.0 + g) + b

    def _point_force_debug_enabled(self):
        flag = os.environ.get("POINT_FORCE_DEBUG", "0").strip()
        if flag != "1":
            return False
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return False
        max_s = os.environ.get("POINT_FORCE_DEBUG_MAX", "128").strip()
        max_n = int(max_s)
        if max_n <= 0:
            return False
        if not hasattr(self, "_point_force_debug_count"):
            self._point_force_debug_count = 0
        if int(self._point_force_debug_count) >= max_n:
            return False
        return True

    def _point_force_debug_dump(self, img_before, img_after, img_pos, point_feats, point_mask_before, point_mask_after,
                                dense_pts, has_point, selected_img_mask, dropped_img_mask, force_status):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        if not hasattr(self, "_point_force_debug_count"):
            self._point_force_debug_count = 0
        dump_idx = int(self._point_force_debug_count)
        self._point_force_debug_count = dump_idx + 1

        if not hasattr(self, "_point_force_debug_out_dir"):
            configured_out_dir = os.environ.get("POINT_FORCE_DEBUG_DIR", "").strip()
            if configured_out_dir == "":
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_dir = os.path.join("logs", "point_force_debug", ts)
            else:
                out_dir = configured_out_dir
            self._point_force_debug_out_dir = out_dir
        out_dir = self._point_force_debug_out_dir
        os.makedirs(out_dir, exist_ok=True)

        b = 0
        xb_before = img_before[b].detach().to(torch.float32)
        xb_after = img_after[b].detach().to(torch.float32)
        xb_dense = dense_pts[b].detach().to(torch.float32)
        xb_point = point_feats[b].detach().to(torch.float32)
        pos_b = img_pos[b].detach().to(torch.long)
        m_before = point_mask_before[b].detach().to(torch.bool)
        m_after = point_mask_after[b].detach().to(torch.bool)
        m_has = has_point[b].detach().to(torch.bool)
        m_sel = selected_img_mask[b].detach().to(torch.bool)
        m_drop_img = dropped_img_mask[b].detach().to(torch.bool)
        st = force_status[b].detach().to(torch.uint8)

        all_x = torch.cat([xb_before, xb_after, xb_dense], dim=0)
        mu = all_x.mean(dim=0, keepdim=True)
        xc = all_x - mu
        q = min(3, int(xc.shape[0]), int(xc.shape[1]))
        if q <= 0:
            raise AssertionError("PCA debug dump got empty features.")
        U, S, V = torch.pca_lowrank(xc, q=q, center=False)
        basis = V[:, :q]
        if q < 3:
            pad = torch.zeros((basis.shape[0], 3 - q), dtype=basis.dtype, device=basis.device)
            basis = torch.cat([basis, pad], dim=1)

        proj_all = (all_x - mu) @ basis
        lo = torch.quantile(proj_all, 0.01, dim=0)
        hi = torch.quantile(proj_all, 0.99, dim=0)
        den = (hi - lo).clamp(min=1e-6)

        def pca_rgb(x):
            y = (x - mu) @ basis
            y = ((y - lo[None]) / den[None]).clamp(0.0, 1.0)
            y = (255.0 * y).to(torch.uint8)
            return y.detach().cpu().numpy()

        rgb_before = pca_rgb(xb_before)
        rgb_after = pca_rgb(xb_after)
        rgb_dense = pca_rgb(xb_dense)

        H = int(pos_b[:, 0].max().item()) + 1
        W = int(pos_b[:, 1].max().item()) + 1
        S_tok = int(pos_b.shape[0])
        lin = pos_b[:, 0] * W + pos_b[:, 1]
        if int(torch.unique(lin).numel()) != S_tok:
            raise AssertionError("img_pos contains duplicate token coordinates in debug dump.")

        ys = pos_b[:, 0].cpu().numpy()
        xs = pos_b[:, 1].cpu().numpy()

        def make_grid(colors, white_mask=None):
            g = np.full((H, W, 3), 255, dtype=np.uint8)
            g[ys, xs] = colors
            if white_mask is not None:
                wm = white_mask.cpu().numpy()
                g[ys[wm], xs[wm]] = 255
            return g

        g_before = make_grid(rgb_before)
        g_after = make_grid(rgb_after)
        g_dense = make_grid(rgb_dense, white_mask=(~m_has))

        target = int(os.environ.get("POINT_FORCE_DEBUG_GRID_RES", "1024").strip())
        scale = max(1, target // max(H, W))

        def upsample(g):
            return np.repeat(np.repeat(g, scale, axis=0), scale, axis=1)

        gb_before = upsample(g_before)
        gb_after = upsample(g_after)
        gb_dense = upsample(g_dense)

        gb_status = gb_after.copy()
        edge_th = max(1, scale // 8)
        col_has = np.array([44, 160, 44], dtype=np.uint8)
        col_sel_mask = np.array([255, 127, 14], dtype=np.uint8)
        col_sel_replace = np.array([214, 39, 40], dtype=np.uint8)
        col_sel_add = np.array([148, 103, 189], dtype=np.uint8)
        col_sel_gate = np.array([23, 190, 207], dtype=np.uint8)
        col_drop = np.array([31, 119, 180], dtype=np.uint8)
        has_np = m_has.cpu().numpy()
        sel_np = m_sel.cpu().numpy()
        drop_np = m_drop_img.cpu().numpy()
        for i in range(S_tok):
            c = None
            if drop_np[i]:
                c = col_drop
            elif sel_np[i]:
                st_i = int(st[i].item())
                if st_i == 1:
                    c = col_sel_mask
                elif st_i == 2:
                    c = col_sel_replace
                elif st_i == 3:
                    c = col_sel_add
                elif st_i == 4:
                    c = col_sel_gate
                else:
                    raise AssertionError(f"selected token has unsupported point_force status {st_i}.")
            elif has_np[i]:
                c = col_has
            if c is None:
                continue
            y0 = int(ys[i] * scale)
            x0 = int(xs[i] * scale)
            y1 = y0 + scale
            x1 = x0 + scale
            gb_status[y0:y0 + edge_th, x0:x1] = c
            gb_status[y1 - edge_th:y1, x0:x1] = c
            gb_status[y0:y1, x0:x0 + edge_th] = c
            gb_status[y0:y1, x1 - edge_th:x1] = c

        fig, axs = plt.subplots(2, 2, figsize=(14, 14), dpi=130)
        axs[0, 0].imshow(gb_before)
        axs[0, 0].set_title("img tokens before (PCA color)")
        axs[0, 1].imshow(gb_after)
        axs[0, 1].set_title("img tokens after (PCA color)")
        axs[1, 0].imshow(gb_dense)
        axs[1, 0].set_title("dense mapped point feats (PCA color, white=missing)")
        axs[1, 1].imshow(gb_status)
        axs[1, 1].set_title(
            "status edges: has(green) / selected(mask=orange,replace=red,add=purple,gate=cyan) / dropped(blue)"
        )

        for row in axs:
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect("equal", adjustable="box")
        fig.tight_layout()

        base = f"force_debug_{dump_idx:04d}_mode_{self.point_force_mode}"
        png_path = os.path.join(out_dir, base + ".png")
        pt_path = os.path.join(out_dir, base + ".pt")
        fig.savefig(png_path)
        plt.close(fig)
        torch.save(
            {
                "img_before": xb_before.cpu(),
                "img_after": xb_after.cpu(),
                "point_feats": xb_point.cpu(),
                "img_pos": pos_b.cpu(),
                "point_mask_before": m_before.cpu(),
                "point_mask_after": m_after.cpu(),
                "dense_feats": xb_dense.cpu(),
                "has_point": m_has.cpu(),
                "selected_img_mask": m_sel.cpu(),
                "dropped_img_mask": m_drop_img.cpu(),
                "force_status": st.cpu(),
                "pca_basis": basis.cpu(),
                "pca_mean": mu.cpu(),
                "pca_lo": lo.cpu(),
                "pca_hi": hi.cpu(),
            },
            pt_path,
        )

    def _build_dense_point_features(self, point_feats, point_pos, point_mask, img_pos):
        assert point_feats is not None
        assert point_pos is not None
        assert point_mask is not None
        assert img_pos is not None
        B, S, _ = img_pos.shape
        _, M, D = point_feats.shape
        assert point_pos.shape == (B, M, 2)
        assert point_mask.shape == (B, M)

        Htok_b = img_pos[..., 0].amax(dim=1).to(torch.int64) + 1
        Wtok_b = img_pos[..., 1].amax(dim=1).to(torch.int64) + 1
        HW_b = Htok_b * Wtok_b
        if not torch.all(HW_b == S):
            raise AssertionError(f"img_pos token grid mismatch: HW={HW_b.tolist()} vs S={S}")

        dense = point_feats.new_zeros((B, S, D))
        cnt = point_feats.new_zeros((B, S, 1))
        pt_to_img_idx = torch.full((B, M), -1, device=point_feats.device, dtype=torch.long)

        lin_img = img_pos[..., 0].to(torch.long) * Wtok_b[:, None] + img_pos[..., 1].to(torch.long)
        idx_img = torch.arange(S, device=point_feats.device, dtype=torch.long)

        for b in range(B):
            lut = torch.full((S,), -1, device=point_feats.device, dtype=torch.long)
            lut[lin_img[b]] = idx_img
            if bool((lut < 0).any().item()):
                raise AssertionError(
                    "img_pos does not cover the full token grid; cannot map point tokens to image tokens."
                )

            valid_pt = point_mask[b]
            if bool(valid_pt.any().item()) is False:
                continue

            valid_pt_idx = torch.nonzero(valid_pt, as_tuple=False).squeeze(1)
            pos_b = point_pos[b, valid_pt_idx].to(torch.long)
            lin_pt = pos_b[:, 0] * Wtok_b[b] + pos_b[:, 1]
            if bool((lin_pt < 0).any().item()) or bool((lin_pt >= S).any().item()):
                raise AssertionError(
                    "point_pos out of image token grid. This usually indicates a portrait/landscape "
                    "orientation mismatch between point tokens and image tokens."
                )
            img_idx = lut[lin_pt]
            if bool((img_idx < 0).any().item()):
                raise AssertionError(
                    "point_pos token not found in image token grid. This usually indicates a "
                    "portrait/landscape orientation mismatch."
                )
            pt_to_img_idx[b, valid_pt_idx] = img_idx

            dense[b].index_add_(0, img_idx, point_feats[b, valid_pt_idx])
            cnt[b].index_add_(
                0,
                img_idx,
                torch.ones((img_idx.shape[0], 1), device=point_feats.device, dtype=cnt.dtype)
            )

        has_point = cnt.squeeze(-1) > 0
        dense = dense / cnt.clamp(min=1.0)
        return dense, has_point, pt_to_img_idx

    def _maybe_drop_point_tokens(self, point_mask):
        if point_mask is None:
            return point_mask
        should_drop = self.point_token_drop_ratio_max > 0.0
        if should_drop is False:
            return point_mask
        if self.training is False and self.point_token_drop_apply_in_eval is False:
            return point_mask

        out = point_mask.clone()
        B = out.shape[0]
        for b in range(B):
            valid = torch.nonzero(out[b], as_tuple=False).squeeze(1)
            n_valid = int(valid.numel())
            if n_valid == 0:
                continue
            r = float(
                torch.empty((), device=out.device).uniform_(
                    self.point_token_drop_ratio_min, self.point_token_drop_ratio_max
                ).item()
            )
            k = int(math.floor(r * n_valid))
            if k <= 0:
                continue
            if k > n_valid:
                k = n_valid
            perm = torch.randperm(n_valid, device=out.device)
            drop = valid[perm[:k]]
            out[b, drop] = False
        return out

    def _force_point_usage_layer0(
            self,
            img_tokens,
            img_pos,
            point_feats,
            point_pos,
            point_mask,
            point_force_add_only=None,
    ):
        if point_feats is None or point_pos is None or point_mask is None:
            return img_tokens, point_mask, None

        do_dbg = self._point_force_debug_enabled()
        if do_dbg:
            img_before = img_tokens.detach().clone()
            point_mask_before = point_mask.detach().clone()

        dense_pts, has_point, pt_to_img_idx = self._build_dense_point_features(
            point_feats, point_pos, point_mask, img_pos
        )
        point_mask = point_mask.clone()
        B, S, _ = img_tokens.shape
        assert has_point.shape == (B, S)
        if point_force_add_only is not None:
            if not torch.is_tensor(point_force_add_only):
                raise TypeError(
                    f"point_force_add_only must be a tensor or None, got {type(point_force_add_only)!r}."
                )
            point_force_add_only = point_force_add_only.to(device=img_tokens.device, dtype=torch.bool).reshape(-1)
            if int(point_force_add_only.numel()) != B:
                raise ValueError(
                    f"point_force_add_only must have one value per batch item; "
                    f"got {int(point_force_add_only.numel())} values for batch size {B}."
                )
        selected_img_mask = torch.zeros((B, S), device=img_tokens.device, dtype=torch.bool)
        dropped_img_mask = torch.zeros((B, S), device=img_tokens.device, dtype=torch.bool)
        force_status = torch.zeros((B, S), device=img_tokens.device, dtype=torch.uint8)
        for b in range(B):
            eligible = torch.nonzero(has_point[b], as_tuple=False).squeeze(1)
            n_eligible = int(eligible.numel())
            if n_eligible == 0:
                continue

            r = float(
                torch.empty((), device=img_tokens.device).uniform_(
                    self.point_force_ratio_min, self.point_force_ratio_max
                ).item()
            )
            if self.point_force_ratio_basis == "eligible_tokens":
                k_base = n_eligible
            else:
                k_base = S
            k = int(math.floor(r * k_base))
            if k > n_eligible:
                k = n_eligible
            if k <= 0:
                continue

            perm = torch.randperm(n_eligible, device=img_tokens.device)
            sel_img_idx = eligible[perm[:k]]
            selected_img_mask[b, sel_img_idx] = True

            if self.point_force_mode == "mask_rgb":
                img_tokens[b, sel_img_idx] = self.point_force_mask_token[0, 0].to(dtype=img_tokens.dtype)
                force_status[b, sel_img_idx] = 1
            elif self.point_force_mode == "replace_with_points":
                img_tokens[b, sel_img_idx] = dense_pts[b, sel_img_idx].to(dtype=img_tokens.dtype)
                force_status[b, sel_img_idx] = 2
            elif self.point_force_mode == "add_with_points":
                img_tokens[b, sel_img_idx] = img_tokens[b, sel_img_idx] + dense_pts[b, sel_img_idx].to(
                    dtype=img_tokens.dtype)
                force_status[b, sel_img_idx] = 3
            elif self.point_force_mode == "add_or_replace_with_points":
                pt_sel = dense_pts[b, sel_img_idx].to(dtype=img_tokens.dtype)
                if self.training:
                    # The clean/add-only gate is sampled once per sequence in the
                    # training loop and shared by all views/pairs for that sample.
                    if point_force_add_only is not None:
                        add_only = bool(point_force_add_only[b].item())
                    else:
                        add_only = (
                            torch.rand((), device=img_tokens.device).item()
                            < self.point_force_add_only_probability
                        )
                    if add_only:
                        replace = torch.zeros((int(sel_img_idx.numel()),), device=img_tokens.device, dtype=torch.bool)
                    else:
                        replace_ratio = float(
                            torch.empty((), device=img_tokens.device).uniform_(
                                self.point_force_replace_ratio_min,
                                self.point_force_replace_ratio_max,
                            ).item()
                        )
                        n_replace = int(math.floor(replace_ratio * int(sel_img_idx.numel())))
                        replace = torch.zeros((int(sel_img_idx.numel()),), device=img_tokens.device, dtype=torch.bool)
                        if n_replace > 0:
                            replace[torch.randperm(int(sel_img_idx.numel()), device=img_tokens.device)[:n_replace]] = True
                else:
                    replace = torch.zeros((int(sel_img_idx.numel()),), device=img_tokens.device, dtype=torch.bool)
                add = ~replace
                if replace.any():
                    replace_idx = sel_img_idx[replace]
                    img_tokens[b, replace_idx] = pt_sel[replace]
                    force_status[b, replace_idx] = 2
                if add.any():
                    add_idx = sel_img_idx[add]
                    img_tokens[b, add_idx] = img_tokens[b, add_idx] + pt_sel[add]
                    force_status[b, add_idx] = 3
            elif self.point_force_mode == "gate_with_points":
                img_sel = img_tokens[b, sel_img_idx]
                pt_sel = dense_pts[b, sel_img_idx].to(dtype=img_tokens.dtype)
                gate_in = torch.cat([img_sel.to(torch.float32), pt_sel.to(torch.float32)], dim=-1)
                gate = torch.sigmoid(self.point_force_gate(gate_in)).to(dtype=img_tokens.dtype)
                img_tokens[b, sel_img_idx] = (1.0 - gate) * img_sel + gate * pt_sel
                force_status[b, sel_img_idx] = 4
            else:
                raise AssertionError(f"unsupported point_force_mode={self.point_force_mode!r}")

            selected_img = torch.zeros((S,), device=img_tokens.device, dtype=torch.bool)
            selected_img[sel_img_idx] = True
            mapped = pt_to_img_idx[b]
            valid_map = mapped >= 0
            if valid_map.any():
                mapped_safe = mapped.clamp(min=0)
                drop = valid_map & selected_img[mapped_safe]
                if drop.any():
                    drop_img_idx = mapped[drop]
                    dropped_img_mask[b, drop_img_idx] = True
                    point_mask[b, drop] = False

        if do_dbg:
            self._point_force_debug_dump(
                img_before=img_before,
                img_after=img_tokens.detach(),
                img_pos=img_pos.detach(),
                point_feats=point_feats.detach(),
                point_mask_before=point_mask_before,
                point_mask_after=point_mask.detach(),
                dense_pts=dense_pts.detach(),
                has_point=has_point.detach(),
                selected_img_mask=selected_img_mask.detach(),
                dropped_img_mask=dropped_img_mask.detach(),
                force_status=force_status.detach(),
            )

        return img_tokens, point_mask, force_status

    def _decoder(
            self,
            f1,
            pos1,
            f2,
            pos2,
            sfm_points1=None,
            sfm_points2=None,
            iter_idx=0,
            point_force_add_only1=None,
            point_force_add_only2=None,
            image1=None,
            image2=None,
            true_shape1=None,
            true_shape2=None,
            camera_pose1=None,
            camera_pose2=None,
    ):
        final_output = [(f1, f2)]  # before projection

        # project to decoder dim
        f1 = self.decoder_embed(f1)
        f2 = self.decoder_embed(f2)
        f1 = self._apply_iter_adapter(f1, iter_idx)
        f2 = self._apply_iter_adapter(f2, iter_idx)

        orig_seq_len = f1.shape[1]  # original number of image tokens (same for both)
        assert f2.shape[1] == orig_seq_len, "we assumed both images have same number of tokens below"
        img_pos1 = pos1[:, :orig_seq_len]
        img_pos2 = pos2[:, :orig_seq_len]

        point_feats1 = None
        point_pos1 = None
        point_mask1 = None
        point_feats2 = None
        point_pos2 = None
        point_mask2 = None

        use_standard_point_tokens = self.pow3r_point_inject_mode == "none"
        if use_standard_point_tokens and sfm_points1 is not None:
            point_feats1, point_pos1, point_mask1 = self._prepare_point_tokens(sfm_points1, pos1)
            if self.iter_adapter_on_points:
                point_feats1 = self._apply_iter_adapter(point_feats1, iter_idx)
            point_mask1 = self._maybe_drop_point_tokens(point_mask1)

        if use_standard_point_tokens and sfm_points2 is not None:
            point_feats2, point_pos2, point_mask2 = self._prepare_point_tokens(sfm_points2, pos2)
            if self.iter_adapter_on_points:
                point_feats2 = self._apply_iter_adapter(point_feats2, iter_idx)
            point_mask2 = self._maybe_drop_point_tokens(point_mask2)

        pow3r_feats1 = None
        pow3r_feats2 = None
        if self.pow3r_point_inject_location == "decoder":
            if image1 is None or image2 is None or true_shape1 is None or true_shape2 is None:
                raise AssertionError("Pow3R-style decoder injection requires images and true_shape tensors.")
            if (
                self.pow3r_point_condition_kind == "depth"
                and (sfm_points1 is not None or sfm_points2 is not None)
                and (camera_pose1 is None or camera_pose2 is None)
            ):
                raise AssertionError(
                    "Pow3R-style decoder depth injection requires camera_pose on both views so view2 points can be "
                    "converted from the pair reference frame to view2's own depth frame."
                )
            pow3r_feats1, pow3r_pos1 = self._encode_pow3r_point_patch(
                sfm_points1,
                image1,
                true_shape1,
                self.pow3r_point_decoder_patch_embed,
                source_camera_pose=camera_pose1,
                target_camera_pose=camera_pose1,
            )
            pow3r_feats2, pow3r_pos2 = self._encode_pow3r_point_patch(
                sfm_points2,
                image2,
                true_shape2,
                self.pow3r_point_decoder_patch_embed,
                source_camera_pose=camera_pose1,
                target_camera_pose=camera_pose2,
            )
            self._assert_same_token_positions(
                f"Pow3R decoder sparse-{self.pow3r_point_condition_kind} view1",
                img_pos1,
                pow3r_pos1,
            )
            self._assert_same_token_positions(
                f"Pow3R decoder sparse-{self.pow3r_point_condition_kind} view2",
                img_pos2,
                pow3r_pos2,
            )

        point_force_status1 = None
        point_force_status2 = None
        should_force = (
            use_standard_point_tokens
            and self.point_force_mode != "none"
            and (self.training or self.point_force_apply_in_eval)
        )
        if should_force:
            f1, point_mask1, point_force_status1 = self._force_point_usage_layer0(
                f1, pos1, point_feats1, point_pos1, point_mask1,
                point_force_add_only=point_force_add_only1,
            )
            f2, point_mask2, point_force_status2 = self._force_point_usage_layer0(
                f2, pos2, point_feats2, point_pos2, point_mask2,
                point_force_add_only=point_force_add_only2,
            )
        self._last_point_force_status1 = point_force_status1
        self._last_point_force_status2 = point_force_status2
        if point_force_status1 is not None:
            self._last_point_force_pos1 = img_pos1.detach()
        else:
            self._last_point_force_pos1 = None
        if point_force_status2 is not None:
            self._last_point_force_pos2 = img_pos2.detach()
        else:
            self._last_point_force_pos2 = None

        mask1 = None
        mask2 = None
        final_output.append((f1, f2))
        for blk_idx, (blk1, blk2) in enumerate(zip(self.dec_blocks, self.dec_blocks2)):
            if self.pow3r_point_inject_location == "decoder" and blk_idx == self.pow3r_point_inject_block_idx:
                if pow3r_feats1 is not None:
                    f1 = f1 + self.pow3r_point_decoder_embed(pow3r_feats1.to(dtype=f1.dtype))
                    pow3r_feats1 = None
                if pow3r_feats2 is not None:
                    f2 = f2 + self.pow3r_point_decoder_embed(pow3r_feats2.to(dtype=f2.dtype))
                    pow3r_feats2 = None
                final_output[-1] = (f1, f2)

            if blk_idx == self.point_inject_block_idx:
                if point_feats1 is not None:
                    point_feats1 = point_feats1.to(dtype=f1.dtype)
                    f1 = torch.cat([f1, point_feats1], dim=1)
                    pos1 = torch.cat([pos1, point_pos1], dim=1)
                    mask1 = torch.ones((f1.shape[0], orig_seq_len), device=f1.device, dtype=torch.bool)
                    mask1 = torch.cat([mask1, point_mask1], dim=1)
                if point_feats2 is not None:
                    point_feats2 = point_feats2.to(dtype=f2.dtype)
                    f2 = torch.cat([f2, point_feats2], dim=1)
                    pos2 = torch.cat([pos2, point_pos2], dim=1)
                    mask2 = torch.ones((f2.shape[0], orig_seq_len), device=f2.device, dtype=torch.bool)
                    mask2 = torch.cat([mask2, point_mask2], dim=1)
                final_output[-1] = (f1, f2)

            # img1 side
            f1, _ = blk1(*final_output[-1][::+1], pos1, pos2, self_mask=mask1, cross_mask=mask2)
            # img2 side
            f2, _ = blk2(*final_output[-1][::-1], pos2, pos1, self_mask=mask2, cross_mask=mask1)
            # store the result
            final_output.append((f1, f2))

        # normalize last output
        del final_output[1]  # duplicate with final_output[0]
        final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))

        # Slice all intermediate outputs back to original image token length
        final_output = [(f1_[:, :orig_seq_len, :], f2_[:, :orig_seq_len, :])
                        for f1_, f2_ in final_output]

        return zip(*final_output)

    def forward(self, view1, view2):
        iter_idx = self._extract_iter_idx(view1, view2)
        if self.use_external_model_for_iter(iter_idx):
            return self._run_external_iter_forward(view1, view2, iter_idx=iter_idx)
        if self.pow3r_point_inject_mode == "none":
            sfm_points1 = extract_sfm_points(view1)
            sfm_points2 = extract_sfm_points(view2)
        else:
            sfm_points1 = extract_pow3r_sfm_points(view1)
            sfm_points2 = extract_pow3r_sfm_points(view2)
        pow3r_eval_image_only = self._pow3r_eval_should_use_image_only_fallback(sfm_points1, sfm_points2, iter_idx)
        if pow3r_eval_image_only:
            sfm_points1 = None
            sfm_points2 = None
        self._validate_pow3r_sfm_points_for_iter(sfm_points1, sfm_points2, iter_idx)
        if self.pow3r_point_inject_location == "encoder":
            if pow3r_eval_image_only:
                view1_for_encode = dict(view1)
                view2_for_encode = dict(view2)
                for key in ("sfm_points_pts3d", "sfm_points_proj2d", "sfm_points_mask", "sfm_points_score"):
                    view1_for_encode.pop(key, None)
                    view2_for_encode.pop(key, None)
                (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encode_symmetrized_pow3r_points(
                    view1_for_encode,
                    view2_for_encode,
                )
            else:
                (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encode_symmetrized_pow3r_points(view1, view2)
        else:
            (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encode_symmetrized(view1, view2)

        self._last_point_force_status1 = None
        self._last_point_force_status2 = None
        self._last_point_force_pos1 = None
        self._last_point_force_pos2 = None

        dec1, dec2 = self._decoder(
            feat1,
            pos1,
            feat2,
            pos2,
            sfm_points1,
            sfm_points2,
            iter_idx=iter_idx,
            point_force_add_only1=view1.get("point_force_add_only_sequence"),
            point_force_add_only2=view2.get("point_force_add_only_sequence"),
            image1=view1["img"],
            image2=view2["img"],
            true_shape1=shape1,
            true_shape2=shape2,
            camera_pose1=extract_pow3r_sfm_camera_pose(view1)
            if self.pow3r_point_inject_location == "decoder"
            and self.pow3r_point_condition_kind == "depth" else None,
            camera_pose2=extract_pow3r_sfm_camera_pose(view2)
            if self.pow3r_point_inject_location == "decoder"
            and self.pow3r_point_condition_kind == "depth" else None,
        )
        if self._last_point_force_status1 is not None:
            view1["point_force_status_tok"] = self._last_point_force_status1
            view1["point_force_status_pos"] = self._last_point_force_pos1
        if self._last_point_force_status2 is not None:
            view2["point_force_status_tok"] = self._last_point_force_status2
            view2["point_force_status_pos"] = self._last_point_force_pos2

        with torch.amp.autocast('cuda', enabled=False):
            res1 = self._downstream_head(1, [tok.float() for tok in dec1], shape1)
            res2 = self._downstream_head(2, [tok.float() for tok in dec2], shape2)
        if getattr(self, "_last_point_force_status1", None) is not None:
            res1["point_force_status_tok"] = self._last_point_force_status1
            res1["point_force_status_pos"] = self._last_point_force_pos1
        if getattr(self, "_last_point_force_status2", None) is not None:
            res2["point_force_status_tok"] = self._last_point_force_status2
            res2["point_force_status_pos"] = self._last_point_force_pos2

        res2['pts3d_in_other_view'] = res2.pop('pts3d')
        return res1, res2


class Pow3RTrainingAdapter(nn.Module):
    """Train official Pow3R inside the GGPT two-iteration SfM-conditioning loop."""

    pow3r_point_inject_mode = "official"

    def __init__(
            self,
            repo_root=".",
            desc_dim=3,
            require_sfm_iter1=True,
            init_source="official",
            init_checkpoint="",
            scaffold_fusion_mode="depth_encoder",
            pointmap_decoder_block_idx=4,
            pointmap_norm_eps=1e-6,
    ):
        super().__init__()
        from ggpt_evaluation.utils.pow3r_official import _load_pow3r_model

        self.desc_dim = int(desc_dim)
        if self.desc_dim < 3:
            raise ValueError("Pow3RTrainingAdapter desc_dim must be >= 3 for rerun descriptor PCA.")
        self.scaffold_fusion_mode = str(scaffold_fusion_mode)
        if self.scaffold_fusion_mode not in {"depth_encoder", "depth_decoder", "pointmap_decoder"}:
            raise ValueError(
                f"Unknown scaffold_fusion_mode={self.scaffold_fusion_mode!r}; "
                "expected 'depth_encoder', 'depth_decoder', or 'pointmap_decoder'."
            )
        self.pointmap_norm_eps = float(pointmap_norm_eps)
        if self.pointmap_norm_eps <= 0:
            raise ValueError(f"pointmap_norm_eps must be positive, got {pointmap_norm_eps}.")
        self.model = _load_pow3r_model(
            repo_root,
            torch.device("cpu"),
            init_source=str(init_source),
            init_checkpoint=str(init_checkpoint).strip() or None,
            reconcile_eval_pts3d_in_other_view=False,
            scaffold_fusion_mode=self.scaffold_fusion_mode,
            pointmap_decoder_block_idx=int(pointmap_decoder_block_idx),
        )
        self.model.desc_dim = self.desc_dim
        self.require_sfm_iter1 = bool(require_sfm_iter1)
        self._checkpoint_scaffold_score_variant = "cache_default"
        self._checkpoint_scaffold_score_variant_ckpt = getattr(
            self.model, "_checkpoint_scaffold_score_variant_ckpt", ""
        )
        self._pow3r_checkpoint_path = getattr(self.model, "_pow3r_checkpoint_path", "")
        self._pow3r_init_source = getattr(self.model, "_pow3r_init_source", str(init_source))
        self._pow3r_init_checkpoint_path = getattr(self.model, "_pow3r_init_checkpoint_path", "")
        self._pow3r_scaffold_fusion_mode = self.scaffold_fusion_mode
        self._pow3r_pointmap_decoder_block_idx = int(pointmap_decoder_block_idx)
        self._eval_unconditioned_fallback_warn_count = 0

    @staticmethod
    def _extract_iter_idx(view1, view2):
        val1 = view1.get("sfm_iter_idx", 0)
        val2 = view2.get("sfm_iter_idx", 0)

        def _to_int(name, val):
            if isinstance(val, int):
                return int(val)
            if torch.is_tensor(val):
                if val.numel() == 0:
                    raise AssertionError(f"{name} is empty.")
                vals = val.detach().reshape(-1).to(device="cpu", dtype=torch.long).unique()
                if vals.numel() != 1:
                    raise AssertionError(f"{name} must be constant across batch, got {vals.tolist()}.")
                return int(vals.item())
            raise AssertionError(f"{name} must be int or torch.Tensor, got {type(val)}.")

        i1 = _to_int("view1.sfm_iter_idx", val1)
        i2 = _to_int("view2.sfm_iter_idx", val2)
        if i1 != i2:
            raise AssertionError(f"sfm_iter_idx mismatch: view1={i1}, view2={i2}.")
        if i1 not in (0, 1):
            raise AssertionError(f"Official Pow3R training supports only iter00/iter01, got iter_idx={i1}.")
        return i1

    @staticmethod
    def _minimal_view(view):
        out = {"img": view["img"]}
        if "true_shape" in view:
            out["true_shape"] = view["true_shape"]
        # Official Pow3R uses matching `instance` strings to trigger DUSt3R's
        # symmetrized half-batch encoder fast path. H17_06 attaches row-specific
        # SfM priors after symmetrization, so that fast path would reuse the
        # forward-row rays/depth for the reverse row. Omit `instance` here so
        # every row is encoded with its own conditioning payload.
        return out

    @staticmethod
    def _is_missing_estimated_scaffold_error(exc):
        msg = str(exc)
        return any(
            needle in msg
            for needle in (
                "Official Pow3R iter01 requires SfM points on both views",
                "Official Pow3R iter01 requires non-empty SfM support",
                "Official Pow3R sparse-depth rasterization produced zero valid support pixels",
                "Official Pow3R sparse-pointmap rasterization produced zero valid support pixels",
            )
        )

    def _eval_image_only_views_after_missing_scaffold(self, view1, view2, exc):
        if self.training:
            raise exc
        # Evaluation rows must stay complete and non-oracle. If the estimated
        # DLT/SfM scaffold cannot produce even one rasterizable support pixel,
        # use the same image-only Pow3R path as iter00 instead of leaking GT.
        warn_count = int(self._eval_unconditioned_fallback_warn_count)
        if warn_count < 8:
            print(
                "WARNING:::pow3r-training-adapter eval-unconditioned-fallback "
                f"count={warn_count + 1} reason={str(exc)}",
                flush=True,
            )
        self._eval_unconditioned_fallback_warn_count = warn_count + 1
        return self._minimal_view(view1), self._minimal_view(view2)

    @staticmethod
    def _valid_counts(sfm_points, *, name):
        if sfm_points is None:
            return None
        for key in ("pts3d", "proj2d", "mask"):
            if key not in sfm_points:
                raise AssertionError(f"{name} is missing {key!r}.")
        pts3d = sfm_points["pts3d"]
        proj2d = sfm_points["proj2d"]
        mask = sfm_points["mask"]
        if pts3d.ndim != 3 or pts3d.shape[-1] != 3:
            raise AssertionError(f"{name}.pts3d must be [B,M,3], got {tuple(pts3d.shape)}.")
        if proj2d.shape != pts3d.shape[:2] + (2,):
            raise AssertionError(f"{name}.proj2d shape mismatch: {tuple(proj2d.shape)} vs {tuple(pts3d.shape)}.")
        if mask.shape != pts3d.shape[:2]:
            raise AssertionError(f"{name}.mask shape mismatch: {tuple(mask.shape)} vs {tuple(pts3d.shape)}.")
        valid = mask.to(dtype=torch.bool) & torch.isfinite(pts3d).all(dim=-1) & torch.isfinite(proj2d).all(dim=-1)
        return valid.sum(dim=1)

    @classmethod
    def _require_sfm_points(cls, sfm_points1, sfm_points2):
        if sfm_points1 is None or sfm_points2 is None:
            raise AssertionError(
                "Official Pow3R iter01 requires SfM points on both views; "
                f"got view1={sfm_points1 is not None}, view2={sfm_points2 is not None}."
            )
        counts1 = cls._valid_counts(sfm_points1, name="view1")
        counts2 = cls._valid_counts(sfm_points2, name="view2")
        if (counts1 <= 0).any() or (counts2 <= 0).any():
            bad1 = torch.nonzero(counts1 <= 0, as_tuple=False).flatten().tolist()
            bad2 = torch.nonzero(counts2 <= 0, as_tuple=False).flatten().tolist()
            raise AssertionError(
                "Official Pow3R iter01 requires non-empty SfM support for every batch row; "
                f"empty view1 rows={bad1}, empty view2 rows={bad2}."
            )

    @staticmethod
    def _select_pow3r_intrinsics(view, sfm_points, *, name):
        fallback = view.get("camera_intrinsics")
        sfm_intr = view.get("sfm_camera_intrinsics")
        if fallback is None and sfm_intr is None:
            raise AssertionError(f"{name} needs camera intrinsics for official Pow3R conditioning.")

        batch_size = int(view["img"].shape[0])
        device = view["img"].device
        needs_sfm = _cached_sfm_rows_requiring_sfm_pose(view, device=device, batch_size=batch_size)
        if sfm_intr is None:
            if bool(needs_sfm.any().item()):
                bad_rows = torch.nonzero(needs_sfm, as_tuple=False).flatten().tolist()
                raise AssertionError(
                    f"{name} cached SfM rows require sfm_camera_intrinsics; "
                    f"refusing GT-intrinsics fallback for rows={bad_rows}."
                )
            return fallback

        valid = view.get("sfm_camera_intrinsics_valid")
        if valid is None:
            raise AssertionError(f"{name} has sfm_camera_intrinsics but no sfm_camera_intrinsics_valid.")
        valid = torch.as_tensor(valid, device=sfm_intr.device, dtype=torch.bool).reshape(-1)
        if valid.shape != (batch_size,):
            raise AssertionError(f"{name}.sfm_camera_intrinsics_valid must be [B], got {tuple(valid.shape)}.")
        bad_cached = needs_sfm.to(device=valid.device) & (~valid)
        if bool(bad_cached.any().item()):
            bad_rows = torch.nonzero(bad_cached, as_tuple=False).flatten().tolist()
            raise AssertionError(
                f"{name} cached SfM rows require valid sfm_camera_intrinsics; "
                f"refusing GT-intrinsics fallback for rows={bad_rows}."
            )
        if bool(valid.all().item()):
            return sfm_intr
        if fallback is None:
            bad_rows = torch.nonzero(~valid, as_tuple=False).flatten().tolist()
            raise AssertionError(
                f"{name} has invalid sfm_camera_intrinsics rows and no GT fallback intrinsics: rows={bad_rows}."
            )
        out = fallback.to(device=sfm_intr.device, dtype=sfm_intr.dtype).clone()
        out[valid] = sfm_intr[valid]
        return out

    @staticmethod
    def _scale_camera_pose_for_pow3r(pose, sfm_points):
        if pose is None:
            return None
        out = pose.clone()
        scale = sfm_points.get("camera_pose_scale") if sfm_points is not None else None
        if scale is None:
            return out
        scale = scale.to(device=out.device, dtype=out.dtype).reshape(-1)
        if scale.shape != (out.shape[0],):
            raise AssertionError(f"camera_pose_scale must be [B], got {tuple(scale.shape)}.")
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        if not torch.isfinite(scale).all():
            raise AssertionError("camera_pose_scale contains non-finite values.")
        out[:, :3, 3] = out[:, :3, 3] * scale[:, None]
        return out

    @staticmethod
    def _sfm_points_to_official_pow3r_depth_map(
            sfm_points,
            image,
            *,
            source_camera_pose=None,
            target_camera_pose=None,
    ):
        if sfm_points is None:
            return None
        with torch.amp.autocast('cuda', enabled=False):
            if image.ndim != 4 or image.shape[1] != 3:
                raise AssertionError(f"expected image shape (B,3,H,W), got {tuple(image.shape)}.")
            B, _, H, W = image.shape
            pts3d = sfm_points["pts3d"].to(device=image.device, dtype=torch.float32)
            proj2d = sfm_points["proj2d"].to(device=image.device, dtype=torch.float32)
            mask = sfm_points["mask"].to(device=image.device, dtype=torch.bool)
            if pts3d.ndim != 3 or pts3d.shape[-1] != 3:
                raise AssertionError(f"sfm pts3d must be [B,M,3], got {tuple(pts3d.shape)}.")
            if proj2d.shape != pts3d.shape[:2] + (2,):
                raise AssertionError(f"sfm proj2d shape mismatch: {tuple(proj2d.shape)} vs {tuple(pts3d.shape)}.")
            if mask.shape != pts3d.shape[:2]:
                raise AssertionError(f"sfm mask shape mismatch: {tuple(mask.shape)} vs {tuple(pts3d.shape)}.")
            if pts3d.shape[0] != B:
                raise AssertionError(f"sfm batch size {pts3d.shape[0]} does not match image batch size {B}.")

            # Training tensors store pair SfM points in the pair-reference camera.
            # Official Pow3R consumes each view's own sparse camera-frame depth, so
            # view2 must be transformed through the SfM/GT camera pair before rasterization.
            pts3d = AsymmetricMASt3RWithPointsInputV4._transform_sfm_points_to_camera_frame(
                pts3d,
                sfm_points,
                source_camera_pose,
                target_camera_pose,
            )
            depth = pts3d[..., 2]
            valid = (
                mask
                & torch.isfinite(pts3d).all(dim=-1)
                & torch.isfinite(proj2d).all(dim=-1)
                & torch.isfinite(depth)
                & (depth > 0.0)
            )
            xy = torch.round(proj2d).to(torch.long)
            x = xy[..., 0]
            y = xy[..., 1]
            in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            bad = valid & (~in_bounds)
            if bool(bad.any().item()):
                bm = torch.nonzero(bad, as_tuple=False)[0]
                b = int(bm[0].item())
                m = int(bm[1].item())
                raise AssertionError(
                    "sfm proj2d out of image bounds for official Pow3R sparse-depth rasterization: "
                    f"b={b} m={m} proj2d=({float(proj2d[b, m, 0].item())},"
                    f"{float(proj2d[b, m, 1].item())}) image=(H={H},W={W})."
                )
            valid = valid & in_bounds
            valid_rows = valid.any(dim=1)
            if not bool(valid_rows.all().item()):
                bad_rows = torch.nonzero(~valid_rows, as_tuple=False).flatten().tolist()[:8]
                raw_counts = mask.sum(dim=1).detach().cpu().tolist()
                raise AssertionError(
                    "Official Pow3R sparse-depth rasterization produced zero valid support pixels "
                    f"for batch rows {bad_rows}; raw SfM mask counts={raw_counts}."
                )

            flat_size = B * H * W
            depth_sum = torch.zeros((flat_size,), device=image.device, dtype=torch.float32)
            count = torch.zeros((flat_size,), device=image.device, dtype=torch.float32)
            batch_offset = torch.arange(B, device=image.device, dtype=torch.long)[:, None] * (H * W)
            lin = batch_offset + y.clamp(min=0, max=max(H - 1, 0)) * W + x.clamp(min=0, max=max(W - 1, 0))
            lin_v = lin[valid]
            depth_sum.index_add_(0, lin_v, depth[valid])
            count.index_add_(0, lin_v, torch.ones_like(depth[valid], dtype=torch.float32))
            return depth_sum.view(B, H, W) / count.view(B, H, W).clamp(min=1.0)

    @classmethod
    def _sfm_points_to_official_pow3r_depth_condition(
            cls,
            sfm_points,
            image,
            *,
            source_camera_pose=None,
            target_camera_pose=None,
    ):
        depth = cls._sfm_points_to_official_pow3r_depth_map(
            sfm_points,
            image,
            source_camera_pose=source_camera_pose,
            target_camera_pose=target_camera_pose,
        )
        if depth is None:
            return None
        mask = depth > 0
        depth_norm = torch.zeros_like(depth)
        for b in range(int(depth.shape[0])):
            valid = mask[b]
            if not bool(valid.any().item()):
                continue
            depth_norm[b, valid] = depth[b, valid] / depth[b, valid].mean().clamp(min=1e-6)
        return torch.stack((depth_norm, mask.to(dtype=torch.float32)), dim=1)

    @staticmethod
    def _normalize_sparse_pointmap(pts3d, mask, *, eps):
        pts = pts3d.to(dtype=torch.float32)
        valid_mask = mask.to(dtype=torch.bool) & torch.isfinite(pts).all(dim=-1)
        out = torch.zeros_like(pts)
        for b in range(int(pts.shape[0])):
            valid = valid_mask[b]
            if not bool(valid.any().item()):
                continue
            p = pts[b, valid]
            center = p.median(dim=0).values
            q = p - center[None]
            rms = torch.sqrt((q * q).sum(dim=-1).mean().clamp(min=float(eps)))
            out[b, valid] = q / rms
        return out

    def _sfm_points_to_official_pow3r_pointmap(
            self,
            sfm_points,
            image,
    ):
        if sfm_points is None:
            return None
        with torch.amp.autocast('cuda', enabled=False):
            if image.ndim != 4 or image.shape[1] != 3:
                raise AssertionError(f"expected image shape (B,3,H,W), got {tuple(image.shape)}.")
            B, _, H, W = image.shape
            pts3d = sfm_points["pts3d"].to(device=image.device, dtype=torch.float32)
            proj2d = sfm_points["proj2d"].to(device=image.device, dtype=torch.float32)
            mask = sfm_points["mask"].to(device=image.device, dtype=torch.bool)
            if pts3d.ndim != 3 or pts3d.shape[-1] != 3:
                raise AssertionError(f"sfm pts3d must be [B,M,3], got {tuple(pts3d.shape)}.")
            if proj2d.shape != pts3d.shape[:2] + (2,):
                raise AssertionError(f"sfm proj2d shape mismatch: {tuple(proj2d.shape)} vs {tuple(pts3d.shape)}.")
            if mask.shape != pts3d.shape[:2]:
                raise AssertionError(f"sfm mask shape mismatch: {tuple(mask.shape)} vs {tuple(pts3d.shape)}.")
            if pts3d.shape[0] != B:
                raise AssertionError(f"sfm batch size {pts3d.shape[0]} does not match image batch size {B}.")

            pts_norm = self._normalize_sparse_pointmap(pts3d, mask, eps=self.pointmap_norm_eps)
            valid = (
                mask
                & torch.isfinite(pts_norm).all(dim=-1)
                & torch.isfinite(proj2d).all(dim=-1)
            )
            xy = torch.round(proj2d).to(torch.long)
            x = xy[..., 0]
            y = xy[..., 1]
            in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            bad = valid & (~in_bounds)
            if bool(bad.any().item()):
                bm = torch.nonzero(bad, as_tuple=False)[0]
                b = int(bm[0].item())
                m = int(bm[1].item())
                raise AssertionError(
                    "sfm proj2d out of image bounds for official Pow3R sparse-pointmap rasterization: "
                    f"b={b} m={m} proj2d=({float(proj2d[b, m, 0].item())},"
                    f"{float(proj2d[b, m, 1].item())}) image=(H={H},W={W})."
                )
            valid = valid & in_bounds
            valid_rows = valid.any(dim=1)
            if not bool(valid_rows.all().item()):
                bad_rows = torch.nonzero(~valid_rows, as_tuple=False).flatten().tolist()[:8]
                raw_counts = mask.sum(dim=1).detach().cpu().tolist()
                raise AssertionError(
                    "Official Pow3R sparse-pointmap rasterization produced zero valid support pixels "
                    f"for batch rows {bad_rows}; raw SfM mask counts={raw_counts}."
                )

            flat_size = B * H * W
            xyz_sum = torch.zeros((flat_size, 3), device=image.device, dtype=torch.float32)
            count = torch.zeros((flat_size,), device=image.device, dtype=torch.float32)
            batch_offset = torch.arange(B, device=image.device, dtype=torch.long)[:, None] * (H * W)
            lin = batch_offset + y.clamp(min=0, max=max(H - 1, 0)) * W + x.clamp(min=0, max=max(W - 1, 0))
            lin_v = lin[valid]
            xyz_sum.index_add_(0, lin_v, pts_norm[valid])
            count.index_add_(0, lin_v, torch.ones_like(count[lin_v], dtype=torch.float32))
            xyz_img = xyz_sum.view(B, H, W, 3) / count.view(B, H, W, 1).clamp(min=1.0)
            mask_img = count.view(B, H, W) > 0
            xyz_img = xyz_img.permute(0, 3, 1, 2).contiguous()
            return torch.cat((xyz_img, mask_img[:, None].to(dtype=torch.float32)), dim=1)

    def _build_conditioned_views(self, view1, view2):
        sfm_points1 = extract_pow3r_sfm_points(view1)
        sfm_points2 = extract_pow3r_sfm_points(view2)
        self._require_sfm_points(sfm_points1, sfm_points2)

        pose1 = extract_pow3r_sfm_camera_pose(view1)
        pose2 = extract_pow3r_sfm_camera_pose(view2)
        if pose1 is None or pose2 is None:
            raise AssertionError("Official Pow3R iter01 requires camera poses for relative-pose conditioning.")

        out1 = self._minimal_view(view1)
        out2 = self._minimal_view(view2)
        out1["camera_intrinsics"] = self._select_pow3r_intrinsics(view1, sfm_points1, name="view1")
        out2["camera_intrinsics"] = self._select_pow3r_intrinsics(view2, sfm_points2, name="view2")
        out1["camera_pose"] = self._scale_camera_pose_for_pow3r(pose1, sfm_points1)
        out2["camera_pose"] = self._scale_camera_pose_for_pow3r(pose2, sfm_points2)
        if self.scaffold_fusion_mode == "depth_encoder":
            out1["depthmap"] = self._sfm_points_to_official_pow3r_depth_map(
                sfm_points1,
                view1["img"],
                source_camera_pose=pose1,
                target_camera_pose=pose1,
            )
            out2["depthmap"] = self._sfm_points_to_official_pow3r_depth_map(
                sfm_points2,
                view2["img"],
                source_camera_pose=pose1,
                target_camera_pose=pose2,
            )
        elif self.scaffold_fusion_mode == "depth_decoder":
            out1["known_depth_decoder"] = self._sfm_points_to_official_pow3r_depth_condition(
                sfm_points1,
                view1["img"],
                source_camera_pose=pose1,
                target_camera_pose=pose1,
            )
            out2["known_depth_decoder"] = self._sfm_points_to_official_pow3r_depth_condition(
                sfm_points2,
                view2["img"],
                source_camera_pose=pose1,
                target_camera_pose=pose2,
            )
        elif self.scaffold_fusion_mode == "pointmap_decoder":
            out1["known_pointmap"] = self._sfm_points_to_official_pow3r_pointmap(sfm_points1, view1["img"])
            out2["known_pointmap"] = self._sfm_points_to_official_pow3r_pointmap(sfm_points2, view2["img"])
        else:
            raise AssertionError(f"Unknown scaffold_fusion_mode={self.scaffold_fusion_mode!r}.")
        return out1, out2

    def forward(self, view1, view2):
        iter_idx = self._extract_iter_idx(view1, view2)
        if iter_idx == 0:
            pow3r_view1 = self._minimal_view(view1)
            pow3r_view2 = self._minimal_view(view2)
        else:
            if not self.require_sfm_iter1:
                raise AssertionError("require_sfm_iter1=False is intentionally unsupported in the H17_06 path.")
            try:
                pow3r_view1, pow3r_view2 = self._build_conditioned_views(view1, view2)
            except AssertionError as exc:
                if not self._is_missing_estimated_scaffold_error(exc):
                    raise
                pow3r_view1, pow3r_view2 = self._eval_image_only_views_after_missing_scaffold(view1, view2, exc)
        self.model.train(self.training)
        return self.model(pow3r_view1, pow3r_view2)


class AsymmetricMASt3RWithPointsInputV5(AsymmetricMASt3R):
    """V5: dense geometry maps (depth+precision) encoded with a shallow ViT path."""

    def __init__(
            self,
            dense_encoder_depth=3,
            dense_pair_decoder_depth=2,
            dense_inject_block_idx=0,
            dense_use_pair_decoder=True,
            dense_log_precision=True,
            dense_patch_embed_dim=None,
            dense_num_heads=None,
            **kwargs,
    ):
        super().__init__(**kwargs)
        self._init_dense_path(
            dense_encoder_depth=dense_encoder_depth,
            dense_pair_decoder_depth=dense_pair_decoder_depth,
            dense_inject_block_idx=dense_inject_block_idx,
            dense_use_pair_decoder=dense_use_pair_decoder,
            dense_log_precision=dense_log_precision,
            dense_patch_embed_dim=dense_patch_embed_dim,
            dense_num_heads=dense_num_heads,
        )

    def _init_dense_path(
            self,
            dense_encoder_depth,
            dense_pair_decoder_depth,
            dense_inject_block_idx,
            dense_use_pair_decoder,
            dense_log_precision,
            dense_patch_embed_dim,
            dense_num_heads,
    ):
        self.dense_inject_block_idx = int(dense_inject_block_idx)
        assert 0 <= self.dense_inject_block_idx < len(self.dec_blocks), (
            self.dense_inject_block_idx, len(self.dec_blocks)
        )
        self.dense_log_precision = bool(dense_log_precision)
        self.dense_use_pair_decoder = bool(dense_use_pair_decoder)

        dense_dim = int(self.decoder_embed.out_features if dense_patch_embed_dim is None else dense_patch_embed_dim)
        if dense_num_heads is None:
            dense_num_heads = getattr(self.dec_blocks[0].attn, "num_heads", 12)
        dense_num_heads = int(dense_num_heads)
        assert dense_dim % dense_num_heads == 0, (dense_dim, dense_num_heads)

        patch_size = int(self.patch_embed.patch_size[0])
        assert self.patch_embed_cls == "ManyAR_PatchEmbed"
        self.dense_patch_embed = ManyAR_PatchEmbed(
            img_size=self.patch_embed.img_size,
            patch_size=patch_size,
            in_chans=4,
            embed_dim=dense_dim,
        )

        self.dense_encoder_blocks = nn.ModuleList([
            Block(dim=dense_dim, num_heads=dense_num_heads, rope=self.rope, qkv_bias=True)
            for _ in range(int(dense_encoder_depth))
        ])
        self.dense_encoder_norm = nn.LayerNorm(dense_dim)

        self.dense_pair_blocks = nn.ModuleList()
        self.dense_pair_blocks2 = nn.ModuleList()
        if self.dense_use_pair_decoder:
            self.dense_pair_blocks = nn.ModuleList([
                DecoderBlock(dim=dense_dim, num_heads=dense_num_heads, rope=self.rope, qkv_bias=True)
                for _ in range(int(dense_pair_decoder_depth))
            ])
            self.dense_pair_blocks2 = nn.ModuleList([
                DecoderBlock(dim=dense_dim, num_heads=dense_num_heads, rope=self.rope, qkv_bias=True)
                for _ in range(int(dense_pair_decoder_depth))
            ])

        if dense_dim != self.decoder_embed.out_features:
            self.dense_to_decoder = nn.Linear(dense_dim, self.decoder_embed.out_features)
        else:
            self.dense_to_decoder = nn.Identity()

    def _normalize_dense_inputs(self, pts3d, precision, mask):
        with torch.amp.autocast('cuda', enabled=False):
            pts3d = pts3d.float()
            precision = precision.float()
            pts3d = torch.nan_to_num(pts3d, nan=0.0, posinf=0.0, neginf=0.0)
            pts3d = torch.clamp(pts3d, min=-1e4, max=1e4)
            precision = torch.nan_to_num(precision, nan=0.0, posinf=0.0, neginf=0.0)
            precision = torch.clamp(precision, min=0.0)
            if self.dense_log_precision:
                precision = torch.log1p(precision)
            valid = mask.bool() & torch.isfinite(pts3d).all(dim=-1) & torch.isfinite(precision) & (precision >= 0.0)
            pts_out = torch.zeros_like(pts3d)
            pts_out[valid] = pts3d[valid]
            precision = precision * valid.float()
        return pts_out, precision, valid

    def _token_mask_from_pixel_mask(self, pixel_mask, true_shape):
        B, H, W = pixel_mask.shape
        p = int(self.patch_embed.patch_size[0])
        assert H % p == 0 and W % p == 0
        tok_mask = torch.zeros((B, (H // p) * (W // p)), dtype=torch.bool, device=pixel_mask.device)
        for b in range(B):
            mb = pixel_mask[b]
            if self.patch_embed_cls == "ManyAR_PatchEmbed":
                h0 = int(true_shape[b, 0].item())
                w0 = int(true_shape[b, 1].item())
                if w0 < h0:
                    mb = mb.swapaxes(0, 1)
            pooled = F.max_pool2d(mb.float()[None, None], kernel_size=p, stride=p).squeeze(0).squeeze(0) > 0
            tok_mask[b] = pooled.flatten()
            if not tok_mask[b].any():
                tok_mask[b, 0] = True
        return tok_mask

    def _encode_dense_maps(self, dense_maps, true_shape):
        pts3d = dense_maps["pts3d"]
        precision = dense_maps["precision"]
        assert pts3d.ndim == 4 and pts3d.shape[-1] == 3
        assert precision.ndim == 3
        assert pts3d.shape[:3] == precision.shape
        if "mask" in dense_maps:
            pixel_mask = dense_maps["mask"].bool()
            assert pixel_mask.shape == precision.shape
        else:
            pixel_mask = torch.ones_like(precision, dtype=torch.bool)

        pts3d, precision, valid = self._normalize_dense_inputs(pts3d, precision, pixel_mask)
        x = torch.cat([pts3d, precision.unsqueeze(-1)], dim=-1).permute(0, 3, 1, 2)
        feats, pos = self.dense_patch_embed(x, true_shape=true_shape)
        tok_mask = self._token_mask_from_pixel_mask(valid, true_shape)
        for blk in self.dense_encoder_blocks:
            feats = blk(feats, pos, mask=tok_mask)
        feats = self.dense_encoder_norm(feats)
        feats = self.dense_to_decoder(feats)
        return feats, pos, tok_mask

    def _run_dense_pair_decoder(self, f1, p1, m1, f2, p2, m2):
        if not self.dense_use_pair_decoder:
            return f1, f2
        for blk1, blk2 in zip(self.dense_pair_blocks, self.dense_pair_blocks2):
            out1, _ = blk1(f1, f2, p1, p2, self_mask=m1, cross_mask=m2)
            out2, _ = blk2(f2, f1, p2, p1, self_mask=m2, cross_mask=m1)
            f1, f2 = out1, out2
        return f1, f2

    def _decoder(self, f1, pos1, f2, pos2, dense_maps1=None, dense_maps2=None, true_shape1=None, true_shape2=None):
        final_output = [(f1, f2)]
        f1 = self.decoder_embed(f1)
        f2 = self.decoder_embed(f2)
        orig_seq_len = f1.shape[1]
        assert f2.shape[1] == orig_seq_len

        dense_feats1 = dense_pos1 = dense_mask1 = None
        dense_feats2 = dense_pos2 = dense_mask2 = None
        if dense_maps1 is not None:
            dense_feats1, dense_pos1, dense_mask1 = self._encode_dense_maps(dense_maps1, true_shape1)
        if dense_maps2 is not None:
            dense_feats2, dense_pos2, dense_mask2 = self._encode_dense_maps(dense_maps2, true_shape2)
        if dense_feats1 is not None and dense_feats2 is not None:
            dense_feats1, dense_feats2 = self._run_dense_pair_decoder(
                dense_feats1, dense_pos1, dense_mask1, dense_feats2, dense_pos2, dense_mask2
            )

        mask1 = None
        mask2 = None
        final_output.append((f1, f2))
        for blk_idx, (blk1, blk2) in enumerate(zip(self.dec_blocks, self.dec_blocks2)):
            if blk_idx == self.dense_inject_block_idx:
                if dense_feats1 is not None:
                    dense_feats1 = dense_feats1.to(dtype=f1.dtype)
                    f1 = torch.cat([f1, dense_feats1], dim=1)
                    pos1 = torch.cat([pos1, dense_pos1], dim=1)
                    mask1 = torch.ones((f1.shape[0], orig_seq_len), device=f1.device, dtype=torch.bool)
                    mask1 = torch.cat([mask1, dense_mask1], dim=1)
                if dense_feats2 is not None:
                    dense_feats2 = dense_feats2.to(dtype=f2.dtype)
                    f2 = torch.cat([f2, dense_feats2], dim=1)
                    pos2 = torch.cat([pos2, dense_pos2], dim=1)
                    mask2 = torch.ones((f2.shape[0], orig_seq_len), device=f2.device, dtype=torch.bool)
                    mask2 = torch.cat([mask2, dense_mask2], dim=1)
                final_output[-1] = (f1, f2)

            f1, _ = blk1(*final_output[-1][::+1], pos1, pos2, self_mask=mask1, cross_mask=mask2)
            f2, _ = blk2(*final_output[-1][::-1], pos2, pos1, self_mask=mask2, cross_mask=mask1)
            final_output.append((f1, f2))

        del final_output[1]
        final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))
        final_output = [(f1_[:, :orig_seq_len, :], f2_[:, :orig_seq_len, :]) for f1_, f2_ in final_output]
        return zip(*final_output)

    def forward(self, view1, view2):
        (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encode_symmetrized(view1, view2)
        dense1 = extract_dense_sfm_maps(view1)
        dense2 = extract_dense_sfm_maps(view2)
        dec1, dec2 = self._decoder(
            feat1, pos1, feat2, pos2,
            dense_maps1=dense1, dense_maps2=dense2,
            true_shape1=shape1, true_shape2=shape2,
        )
        with torch.amp.autocast('cuda', enabled=False):
            res1 = self._downstream_head(1, [tok.float() for tok in dec1], shape1)
            res2 = self._downstream_head(2, [tok.float() for tok in dec2], shape2)
        if getattr(self, "_last_point_force_status1", None) is not None:
            res1["point_force_status_tok"] = self._last_point_force_status1
            res1["point_force_status_pos"] = self._last_point_force_pos1
        if getattr(self, "_last_point_force_status2", None) is not None:
            res2["point_force_status_tok"] = self._last_point_force_status2
            res2["point_force_status_pos"] = self._last_point_force_pos2
        res2['pts3d_in_other_view'] = res2.pop('pts3d')
        return res1, res2


class AsymmetricMASt3RWithPointsInputV6(AsymmetricMASt3RWithPointsInputV4, AsymmetricMASt3RWithPointsInputV5):
    """V6: V4 sparse-token injection + V5 dense-map injection in the same decoder."""

    def __init__(
            self,
            dense_encoder_depth=3,
            dense_pair_decoder_depth=2,
            dense_inject_block_idx=4,
            dense_use_pair_decoder=True,
            dense_log_precision=True,
            dense_patch_embed_dim=None,
            dense_num_heads=None,
            dense_token_drop_ratio_min=0.0,
            dense_token_drop_ratio_max=0.0,
            dense_token_drop_apply_in_eval=False,
            dense_force_mode="none",
            dense_force_ratio_min=1.0,
            dense_force_ratio_max=1.0,
            dense_force_apply_in_eval=False,
            **kwargs,
    ):
        AsymmetricMASt3RWithPointsInputV4.__init__(self, **kwargs)
        AsymmetricMASt3RWithPointsInputV5._init_dense_path(
            self,
            dense_encoder_depth=dense_encoder_depth,
            dense_pair_decoder_depth=dense_pair_decoder_depth,
            dense_inject_block_idx=dense_inject_block_idx,
            dense_use_pair_decoder=dense_use_pair_decoder,
            dense_log_precision=dense_log_precision,
            dense_patch_embed_dim=dense_patch_embed_dim,
            dense_num_heads=dense_num_heads,
        )
        self.dense_token_drop_ratio_min = float(dense_token_drop_ratio_min)
        self.dense_token_drop_ratio_max = float(dense_token_drop_ratio_max)
        if self.dense_token_drop_ratio_min < 0.0 or self.dense_token_drop_ratio_min > 1.0:
            raise ValueError(
                f"dense_token_drop_ratio_min must be in [0,1], got {self.dense_token_drop_ratio_min}."
            )
        if self.dense_token_drop_ratio_max < 0.0 or self.dense_token_drop_ratio_max > 1.0:
            raise ValueError(
                f"dense_token_drop_ratio_max must be in [0,1], got {self.dense_token_drop_ratio_max}."
            )
        if self.dense_token_drop_ratio_max < self.dense_token_drop_ratio_min:
            raise ValueError(
                f"dense_token_drop_ratio_max ({self.dense_token_drop_ratio_max}) must be >= "
                f"dense_token_drop_ratio_min ({self.dense_token_drop_ratio_min})."
            )
        self.dense_token_drop_apply_in_eval = bool(dense_token_drop_apply_in_eval)

        self.dense_force_mode = str(dense_force_mode)
        allowed_dense_force_modes = {"none", "add_with_dense"}
        if self.dense_force_mode not in allowed_dense_force_modes:
            raise ValueError(
                f"Unknown dense_force_mode={self.dense_force_mode!r}; "
                f"expected one of {sorted(list(allowed_dense_force_modes))}."
            )
        self.dense_force_ratio_min = float(dense_force_ratio_min)
        self.dense_force_ratio_max = float(dense_force_ratio_max)
        if self.dense_force_ratio_min < 0.0 or self.dense_force_ratio_min > 1.0:
            raise ValueError(
                f"dense_force_ratio_min must be in [0,1], got {self.dense_force_ratio_min}."
            )
        if self.dense_force_ratio_max < 0.0 or self.dense_force_ratio_max > 1.0:
            raise ValueError(
                f"dense_force_ratio_max must be in [0,1], got {self.dense_force_ratio_max}."
            )
        if self.dense_force_ratio_max < self.dense_force_ratio_min:
            raise ValueError(
                f"dense_force_ratio_max ({self.dense_force_ratio_max}) must be >= "
                f"dense_force_ratio_min ({self.dense_force_ratio_min})."
            )
        self.dense_force_apply_in_eval = bool(dense_force_apply_in_eval)

    def _maybe_drop_dense_tokens(self, dense_mask):
        if dense_mask is None:
            return dense_mask
        should_drop = self.dense_token_drop_ratio_max > 0.0
        if should_drop is False:
            return dense_mask
        if self.training is False and self.dense_token_drop_apply_in_eval is False:
            return dense_mask

        out = dense_mask.clone()
        B = out.shape[0]
        for b in range(B):
            valid = torch.nonzero(out[b], as_tuple=False).squeeze(1)
            n_valid = int(valid.numel())
            if n_valid == 0:
                continue
            r = float(
                torch.empty((), device=out.device).uniform_(
                    self.dense_token_drop_ratio_min, self.dense_token_drop_ratio_max
                ).item()
            )
            k = int(math.floor(r * n_valid))
            if k <= 0:
                continue
            if k > n_valid:
                k = n_valid
            perm = torch.randperm(n_valid, device=out.device)
            drop = valid[perm[:k]]
            out[b, drop] = False
        return out

    def _force_dense_usage_layer0(self, img_tokens, dense_feats, dense_mask):
        if dense_feats is None or dense_mask is None:
            return img_tokens, dense_feats, dense_mask
        if self.dense_force_mode == "none":
            return img_tokens, dense_feats, dense_mask

        B, S, _ = img_tokens.shape
        if dense_feats.shape[:2] != (B, S):
            raise AssertionError(
                f"dense_feats shape mismatch for dense_force: got {tuple(dense_feats.shape[:2])}, expected {(B, S)}"
            )
        if dense_mask.shape != (B, S):
            raise AssertionError(
                f"dense_mask shape mismatch for dense_force: got {tuple(dense_mask.shape)}, expected {(B, S)}"
            )

        for b in range(B):
            eligible = torch.nonzero(dense_mask[b], as_tuple=False).squeeze(1)
            n_eligible = int(eligible.numel())
            if n_eligible == 0:
                continue

            r = float(
                torch.empty((), device=img_tokens.device).uniform_(
                    self.dense_force_ratio_min, self.dense_force_ratio_max
                ).item()
            )
            n_take = int(math.floor(r * n_eligible))
            if n_take <= 0:
                continue
            if n_take > n_eligible:
                n_take = n_eligible
            if n_take < n_eligible:
                perm = torch.randperm(n_eligible, device=img_tokens.device)
                selected = eligible[perm[:n_take]]
            else:
                selected = eligible

            if self.dense_force_mode == "add_with_dense":
                img_tokens[b, selected] = (
                    img_tokens[b, selected] + dense_feats[b, selected].to(dtype=img_tokens.dtype)
                )
            else:
                raise AssertionError(f"unsupported dense_force_mode={self.dense_force_mode!r}")

        return img_tokens, None, None

    def _decoder(
            self,
            f1,
            pos1,
            f2,
            pos2,
            sfm_points1=None,
            sfm_points2=None,
            dense_maps1=None,
            dense_maps2=None,
            true_shape1=None,
            true_shape2=None,
            iter_idx=0,
            point_force_add_only1=None,
            point_force_add_only2=None,
    ):
        final_output = [(f1, f2)]  # before projection

        # project to decoder dim
        f1 = self.decoder_embed(f1)
        f2 = self.decoder_embed(f2)
        f1 = self._apply_iter_adapter(f1, iter_idx)
        f2 = self._apply_iter_adapter(f2, iter_idx)

        orig_seq_len = f1.shape[1]  # original number of image tokens (same for both)
        assert f2.shape[1] == orig_seq_len, "we assumed both images have same number of tokens below"
        img_pos1 = pos1[:, :orig_seq_len]
        img_pos2 = pos2[:, :orig_seq_len]

        point_feats1 = None
        point_pos1 = None
        point_mask1 = None
        point_feats2 = None
        point_pos2 = None
        point_mask2 = None
        if sfm_points1 is not None:
            point_feats1, point_pos1, point_mask1 = self._prepare_point_tokens(sfm_points1, pos1)
            if self.iter_adapter_on_points:
                point_feats1 = self._apply_iter_adapter(point_feats1, iter_idx)
            point_mask1 = self._maybe_drop_point_tokens(point_mask1)
        if sfm_points2 is not None:
            point_feats2, point_pos2, point_mask2 = self._prepare_point_tokens(sfm_points2, pos2)
            if self.iter_adapter_on_points:
                point_feats2 = self._apply_iter_adapter(point_feats2, iter_idx)
            point_mask2 = self._maybe_drop_point_tokens(point_mask2)

        dense_feats1 = dense_pos1 = dense_mask1 = None
        dense_feats2 = dense_pos2 = dense_mask2 = None
        if dense_maps1 is not None:
            dense_feats1, dense_pos1, dense_mask1 = self._encode_dense_maps(dense_maps1, true_shape1)
            dense_mask1 = self._maybe_drop_dense_tokens(dense_mask1)
        if dense_maps2 is not None:
            dense_feats2, dense_pos2, dense_mask2 = self._encode_dense_maps(dense_maps2, true_shape2)
            dense_mask2 = self._maybe_drop_dense_tokens(dense_mask2)
        if dense_feats1 is not None and dense_feats2 is not None:
            dense_feats1, dense_feats2 = self._run_dense_pair_decoder(
                dense_feats1, dense_pos1, dense_mask1, dense_feats2, dense_pos2, dense_mask2
            )

        point_force_status1 = None
        point_force_status2 = None
        should_force = self.point_force_mode != "none" and (self.training or self.point_force_apply_in_eval)
        if should_force:
            f1, point_mask1, point_force_status1 = self._force_point_usage_layer0(
                f1, pos1, point_feats1, point_pos1, point_mask1,
                point_force_add_only=point_force_add_only1,
            )
            f2, point_mask2, point_force_status2 = self._force_point_usage_layer0(
                f2, pos2, point_feats2, point_pos2, point_mask2,
                point_force_add_only=point_force_add_only2,
            )
        should_force_dense = self.dense_force_mode != "none" and (self.training or self.dense_force_apply_in_eval)
        if should_force_dense:
            f1, dense_feats1, dense_mask1 = self._force_dense_usage_layer0(f1, dense_feats1, dense_mask1)
            f2, dense_feats2, dense_mask2 = self._force_dense_usage_layer0(f2, dense_feats2, dense_mask2)
        self._last_point_force_status1 = point_force_status1
        self._last_point_force_status2 = point_force_status2
        if point_force_status1 is not None:
            self._last_point_force_pos1 = img_pos1.detach()
        else:
            self._last_point_force_pos1 = None
        if point_force_status2 is not None:
            self._last_point_force_pos2 = img_pos2.detach()
        else:
            self._last_point_force_pos2 = None

        mask1 = None
        mask2 = None
        final_output.append((f1, f2))
        for blk_idx, (blk1, blk2) in enumerate(zip(self.dec_blocks, self.dec_blocks2)):
            if blk_idx == self.point_inject_block_idx or blk_idx == self.dense_inject_block_idx:
                if point_feats1 is not None and blk_idx == self.point_inject_block_idx:
                    point_feats1 = point_feats1.to(dtype=f1.dtype)
                    f1 = torch.cat([f1, point_feats1], dim=1)
                    pos1 = torch.cat([pos1, point_pos1], dim=1)
                    if mask1 is None:
                        mask1 = torch.ones((f1.shape[0], orig_seq_len), device=f1.device, dtype=torch.bool)
                    mask1 = torch.cat([mask1, point_mask1], dim=1)
                    point_feats1 = None
                if dense_feats1 is not None and blk_idx == self.dense_inject_block_idx:
                    dense_feats1 = dense_feats1.to(dtype=f1.dtype)
                    f1 = torch.cat([f1, dense_feats1], dim=1)
                    pos1 = torch.cat([pos1, dense_pos1], dim=1)
                    if mask1 is None:
                        mask1 = torch.ones((f1.shape[0], orig_seq_len), device=f1.device, dtype=torch.bool)
                    mask1 = torch.cat([mask1, dense_mask1], dim=1)
                    dense_feats1 = None
                if point_feats2 is not None and blk_idx == self.point_inject_block_idx:
                    point_feats2 = point_feats2.to(dtype=f2.dtype)
                    f2 = torch.cat([f2, point_feats2], dim=1)
                    pos2 = torch.cat([pos2, point_pos2], dim=1)
                    if mask2 is None:
                        mask2 = torch.ones((f2.shape[0], orig_seq_len), device=f2.device, dtype=torch.bool)
                    mask2 = torch.cat([mask2, point_mask2], dim=1)
                    point_feats2 = None
                if dense_feats2 is not None and blk_idx == self.dense_inject_block_idx:
                    dense_feats2 = dense_feats2.to(dtype=f2.dtype)
                    f2 = torch.cat([f2, dense_feats2], dim=1)
                    pos2 = torch.cat([pos2, dense_pos2], dim=1)
                    if mask2 is None:
                        mask2 = torch.ones((f2.shape[0], orig_seq_len), device=f2.device, dtype=torch.bool)
                    mask2 = torch.cat([mask2, dense_mask2], dim=1)
                    dense_feats2 = None
                final_output[-1] = (f1, f2)

            # img1 side
            f1, _ = blk1(*final_output[-1][::+1], pos1, pos2, self_mask=mask1, cross_mask=mask2)
            # img2 side
            f2, _ = blk2(*final_output[-1][::-1], pos2, pos1, self_mask=mask2, cross_mask=mask1)
            # store the result
            final_output.append((f1, f2))

        # normalize last output
        del final_output[1]  # duplicate with final_output[0]
        final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))

        # Slice all intermediate outputs back to original image token length
        final_output = [(f1_[:, :orig_seq_len, :], f2_[:, :orig_seq_len, :])
                        for f1_, f2_ in final_output]

        return zip(*final_output)

    def forward(self, view1, view2):
        iter_idx = self._extract_iter_idx(view1, view2)
        if self.use_external_model_for_iter(iter_idx):
            return self._run_external_iter_forward(view1, view2, iter_idx=iter_idx)
        (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encode_symmetrized(view1, view2)

        self._last_point_force_status1 = None
        self._last_point_force_status2 = None
        self._last_point_force_pos1 = None
        self._last_point_force_pos2 = None

        dec1, dec2 = self._decoder(
            feat1,
            pos1,
            feat2,
            pos2,
            sfm_points1=extract_sfm_points(view1),
            sfm_points2=extract_sfm_points(view2),
            dense_maps1=extract_dense_sfm_maps(view1),
            dense_maps2=extract_dense_sfm_maps(view2),
            true_shape1=shape1,
            true_shape2=shape2,
            iter_idx=iter_idx,
            point_force_add_only1=view1.get("point_force_add_only_sequence"),
            point_force_add_only2=view2.get("point_force_add_only_sequence"),
        )
        if self._last_point_force_status1 is not None:
            view1["point_force_status_tok"] = self._last_point_force_status1
            view1["point_force_status_pos"] = self._last_point_force_pos1
        if self._last_point_force_status2 is not None:
            view2["point_force_status_tok"] = self._last_point_force_status2
            view2["point_force_status_pos"] = self._last_point_force_pos2

        with torch.amp.autocast('cuda', enabled=False):
            res1 = self._downstream_head(1, [tok.float() for tok in dec1], shape1)
            res2 = self._downstream_head(2, [tok.float() for tok in dec2], shape2)
        if self._last_point_force_status1 is not None:
            res1["point_force_status_tok"] = self._last_point_force_status1
            res1["point_force_status_pos"] = self._last_point_force_pos1
        if self._last_point_force_status2 is not None:
            res2["point_force_status_tok"] = self._last_point_force_status2
            res2["point_force_status_pos"] = self._last_point_force_pos2
        res2['pts3d_in_other_view'] = res2.pop('pts3d')
        return res1, res2
