"""Training-branch forward head for the public Pi3X checkpoint, plus the
strict-fp32 guard for the loss/GT path.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import MethodType

import torch


@contextmanager
def strict_fp32_matmul():
    """Keep TF32 out of the loss/GT path.

    Under `set_float32_matmul_precision("high")`, the CUDA einsums in
    `Pi3XLoss.prepare_gt` run in TF32 (~5e-4 error). The GT cam0-relative
    rotations become non-orthonormal at ~1e-4, and acos((trace-1)/2)
    sqrt-amplifies that into a ~1.2 degree phantom rotation error that the
    SVD-orthonormalized predictions can never reach: rot_loss_prior floors at
    0.021 rad. The GT point targets and gt_rays get the same ~1e-4 noise. The
    model forward keeps the global setting; only loss values/targets need
    exact fp32.
    """
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev)


def patch_pi3x_forward_head_for_training(model: torch.nn.Module) -> None:
    """Use Pi3X training-head semantics with the public inference checkpoint.

    The public `main` forward head is inference-oriented: it scales camera
    translations in-place, which breaks autograd when the camera head is
    trained. The public `training` branch instead returns raw local points,
    raw camera poses, image-plane `xy`, and a separate metric scalar.
    `Pi3XLoss` expects that contract, so this instance-level patch mirrors it.
    """

    def forward_head_no_inplace(self, hidden, pos, batch, num_views, height, width, patch_h, patch_w):
        hw = patch_h * patch_w + self.patch_start_idx
        ret_point = self.point_decoder(hidden, xpos=pos)
        ret_camera = self.camera_decoder(hidden, xpos=pos)
        pos_hw = pos.reshape(batch, num_views * hw, -1)
        ret_metric = self.metric_decoder(
            self.metric_token.repeat(batch, 1, 1),
            hidden.reshape(batch, num_views * hw, -1),
            xpos=pos_hw[:, 0:1],
            ypos=pos_hw,
        )
        ret_conf = self.conf_decoder(hidden, xpos=pos)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            xy, z = self.point_head(ret_point[:, self.patch_start_idx:].float(), patch_h=patch_h, patch_w=patch_w)
            xy = xy.permute(0, 2, 3, 1).reshape(batch, num_views, height, width, -1)
            z = z.permute(0, 2, 3, 1).reshape(batch, num_views, height, width, -1)

            z = torch.exp(z.clamp(max=15.0))
            local_points_raw = torch.cat([xy * z, z], dim=-1)

            camera_poses_raw = self.camera_head(
                ret_camera[:, self.patch_start_idx:].float(),
                patch_h,
                patch_w,
            ).reshape(batch, num_views, 4, 4)
            metric = self.metric_head(ret_metric.float()).reshape(batch).exp()

            conf = self.conf_head(ret_conf[:, self.patch_start_idx:].float(), patch_h=patch_h, patch_w=patch_w)[0]
            conf = conf.permute(0, 2, 3, 1).reshape(batch, num_views, height, width, -1)

        return {
            "local_points": local_points_raw,
            "xy": xy,
            "conf": conf,
            "camera_poses": camera_poses_raw,
            "metric": metric,
        }

    model.forward_head = MethodType(forward_head_no_inplace, model)


def patch_pi3x_decode_with_checkpointing(model: torch.nn.Module, strategy: str = "global_only") -> None:
    """Gradient-checkpoint the decoder like upstream pi3x_dirty_training.

    Upstream's training decode() wraps decoder blocks (and pose-inject blocks)
    in torch.utils.checkpoint: 'all' checkpoints every block, 'global_only'
    only the odd (global-attention) blocks. Without this, fp32 training at
    6 views x 392x518 peaks at ~61 GiB for batch 1 and OOMs at batch 3 on
    141 GiB. use_reentrant=False is required for DDP unused-parameter
    detection to keep working.
    """
    if strategy not in ("all", "global_only"):
        raise ValueError(f"unknown checkpoint strategy: {strategy}")
    from torch.utils.checkpoint import checkpoint

    def decode_checkpointed(self, hidden, N, H, W, poses, use_pose_mask):
        if len(hidden.shape) == 4:
            B, N, hw, _ = hidden.shape
        else:
            BN, hw, _ = hidden.shape
            B = BN // N

        hidden = hidden.reshape(B * N, hw, -1)
        register_token = self.register_token.repeat(B, N, 1, 1).reshape(B * N, *self.register_token.shape[-2:])
        hidden = torch.cat([register_token, hidden], dim=1)
        hw = hidden.shape[1]
        pose_inject_blk_idx = 0

        pos = self.position_getter(B * N, H // self.patch_size, W // self.patch_size, hidden.device)
        if self.patch_start_idx > 0:
            pos_patch = pos + 1
            pos_special = torch.zeros(B * N, self.patch_start_idx, 2).to(hidden.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos_patch], dim=1)

        if self.use_multimodal:
            if use_pose_mask.sum() == B * N:
                pose_inject_mask = None
            else:
                view_interaction_mask = use_pose_mask.unsqueeze(2) & use_pose_mask.unsqueeze(1)
                token_interaction_mask = view_interaction_mask.repeat_interleave(hw - self.patch_start_idx, dim=1)
                token_interaction_mask = token_interaction_mask.repeat_interleave(hw - self.patch_start_idx, dim=2)
                pose_inject_mask = token_interaction_mask[:, None]

        for i in range(len(self.decoder)):
            blk = self.decoder[i]
            do_checkpoint = self.training and (strategy == "all" or i % 2 != 0)

            if i % 2 == 0:
                pos = pos.reshape(B * N, hw, -1)
                hidden = hidden.reshape(B * N, hw, -1)
            else:
                pos = pos.reshape(B, N * hw, -1)
                hidden = hidden.reshape(B, N * hw, -1)

            if do_checkpoint:
                hidden = checkpoint(blk, hidden, xpos=pos, use_reentrant=False)
            else:
                hidden = blk(hidden, xpos=pos)

            if self.use_multimodal:
                if i in [1, 9, 17, 25, 33] and use_pose_mask.sum() > 0:
                    hidden = hidden.reshape(B, N, -1, 1024)
                    inject = self.pose_inject_blk[pose_inject_blk_idx]
                    inject_args = (
                        hidden[..., self.patch_start_idx:, :].reshape(B, N * (hw - self.patch_start_idx), -1),
                        poses, H, W, H // 14, W // 14,
                    )
                    if self.training:
                        poses_feat = checkpoint(
                            inject, *inject_args, attn_mask=pose_inject_mask, use_reentrant=False
                        ).reshape(B, N, -1, 1024)
                    else:
                        poses_feat = inject(*inject_args, attn_mask=pose_inject_mask).reshape(B, N, -1, 1024)
                    hidden[..., self.patch_start_idx:, :] += poses_feat * use_pose_mask.view(B, N, 1, 1)

                    hidden = hidden.reshape(B, N * hw, -1)
                    pose_inject_blk_idx += 1

            if i == len(self.decoder) - 2:
                temp_features = hidden.clone().reshape(B * N, hw, -1)

        concatenated = torch.cat((temp_features, hidden.reshape(B * N, hw, -1)), dim=-1)
        return concatenated, pos.reshape(B * N, hw, -1)

    model.decode = MethodType(decode_checkpointed, model)


def configure_trainable_parameters(model: torch.nn.Module, freeze: str) -> list[torch.nn.Parameter]:
    """Select trainable parameters. `freeze='encoder'` matches the validated
    overfit regime (DINOv2 image encoder frozen, everything else trained)."""
    if freeze == "encoder":
        frozen_prefixes = ("encoder.",)
    elif freeze == "none":
        frozen_prefixes = ()
    else:
        raise ValueError(f"unknown freeze policy: {freeze}")
    for name, param in model.named_parameters():
        param.requires_grad = not name.startswith(frozen_prefixes) if frozen_prefixes else True
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("freeze policy selected zero trainable parameters")
    return params
