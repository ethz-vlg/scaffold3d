from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict

import torch

from .common import (
    _build_dense_eval_scene,
    _build_eval_canvas_stride_center_mask,
    _prepare_geom_for_eval_input,
    _build_stride_center_eval_mask,
    _stride4_grid_flat_to_dense,
    _stride4_grid_flat_to_mapped_dense,
    _shuffle_vggt_eval_features,
)

if TYPE_CHECKING:
    from .ggpt_pipeline import GgptPipelineRunner


def _maybe_write_dense_post_train_rrd(
        self: "GgptPipelineRunner",
        *,
        dense_scene: Dict[str, Any],
        ff_pts_out_dense: torch.Tensor,
        ff_pts_conf_out_dense: torch.Tensor,
        dlt_pts_out_dense: torch.Tensor,
        dlt_pts_conf_out_dense: torch.Tensor,
) -> None:
    debug_dir = os.environ.get("GGPT_POST_DEBUG_TRAIN_RRD_DIR", "").strip()
    if debug_dir == "":
        return
    try:
        from ggpt.train_rerun import log_train_step_rrd
    except Exception as e:
        raise RuntimeError(
            "GGPT_POST_DEBUG_TRAIN_RRD_DIR requires the bundled ggpt.train_rerun helper to be importable."
        ) from e

    dataset_name = str(dense_scene.get("dataset_name", "unknown"))
    prefix = os.environ.get("GGPT_POST_DEBUG_TRAIN_RRD_PREFIX", "").strip() or str(self.name)
    view_count = int(dense_scene["view_count"])
    height = int(dense_scene["height"])
    width = int(dense_scene["width"])
    debug_scene = dict(dense_scene)
    debug_scene["ff_pts"] = dense_scene["ff_pts_dense"]
    debug_scene["geo_pts"] = dense_scene["geo_pts_dense"]
    debug_scene["gt_pts"] = dense_scene["gt_pts_dense"]
    debug_scene["geo_msks"] = dense_scene["geo_msks_dense"]
    debug_scene["gt_msks"] = dense_scene["gt_msks_dense"]
    if "gt_pts_metric" in debug_scene and torch.as_tensor(debug_scene["gt_pts_metric"]).ndim == 2:
        debug_scene["gt_pts_metric"] = torch.as_tensor(debug_scene["gt_pts_metric"]).reshape(view_count, height, width, 3)
    log_train_step_rrd(
        run_dir=debug_dir,
        step=0,
        batch_idx=0,
        rank=0,
        chunk=dense_scene,
        scene=debug_scene,
        ff_pts_out=ff_pts_out_dense.reshape(-1, 3).detach().cpu(),
        ff_pts_conf_out=ff_pts_conf_out_dense.reshape(-1).detach().cpu(),
        dlt_pts_out=dlt_pts_out_dense.reshape(-1, 3).detach().cpu(),
        dlt_pts_conf_out=dlt_pts_conf_out_dense.reshape(-1).detach().cpu(),
        laplacian_beta=1.0,
        laplacian_gamma=0.2,
        out_dir_override=os.path.join(debug_dir, dataset_name),
        filename_prefix=prefix,
    )


def _mask_scene_geo_with_gt(scene: Dict[str, Any]) -> Dict[str, Any]:
    geo_pts = torch.as_tensor(scene["geo_pts"]).detach().cpu().float()
    geo_msks = torch.as_tensor(scene["geo_msks"]).detach().cpu().bool()
    gt_msks = torch.as_tensor(scene["gt_msks"]).detach().cpu().bool()
    if geo_pts.ndim != 4 or geo_pts.shape[-1] != 3:
        raise ValueError(f"geo_pts must be [V,H,W,3], got {tuple(geo_pts.shape)}")
    if geo_msks.shape != geo_pts.shape[:-1]:
        raise ValueError(f"geo_msks shape {tuple(geo_msks.shape)} does not match geo_pts {tuple(geo_pts.shape)}")
    if gt_msks.shape != geo_msks.shape:
        raise ValueError(f"gt_msks shape {tuple(gt_msks.shape)} does not match geo_msks {tuple(geo_msks.shape)}")
    keep = (geo_msks & gt_msks).contiguous()
    out = dict(scene)
    out["geo_msks"] = keep
    out["geo_pts"] = torch.where(keep.unsqueeze(-1), geo_pts, torch.zeros_like(geo_pts)).contiguous()
    if "geo_point_scores" in out and out["geo_point_scores"] is not None:
        geo_scores = torch.as_tensor(out["geo_point_scores"]).detach().cpu().float()
        if geo_scores.shape != keep.shape:
            raise ValueError(f"geo_point_scores shape {tuple(geo_scores.shape)} does not match geo_msks {tuple(keep.shape)}")
        out["geo_point_scores"] = torch.where(keep, geo_scores, torch.zeros_like(geo_scores)).contiguous()
    geo_variants = out.get("geo_point_score_variants")
    if isinstance(geo_variants, dict):
        masked_variants: Dict[str, torch.Tensor] = {}
        for name, values in geo_variants.items():
            vv = torch.as_tensor(values).detach().cpu().float()
            if vv.shape != keep.shape:
                raise ValueError(
                    f"geo_point_score_variants[{name!r}] shape {tuple(vv.shape)} does not match geo_msks {tuple(keep.shape)}"
                )
            masked_variants[str(name)] = torch.where(keep, vv, torch.zeros_like(vv)).contiguous()
        out["geo_point_score_variants"] = masked_variants
    return out




def build_post_prediction(
        self: "GgptPipelineRunner",
        batch: Dict[str, torch.Tensor],
        cache: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    post_cache_name = self.post_cache_name()
    if post_cache_name in cache:
        return
    self.load_or_build_ff_stage(batch, cache)
    ff = cache["ff"]
    if self.ggpt_model is None or self.ggpt_dataset_kwargs is None:
        raise AssertionError("GGPT post cache requested without a loaded GGPT post model/config.")

    eval_h = int(ff["eval_h"])
    eval_w = int(ff["eval_w"])
    model_h = int(ff["model_h"])
    model_w = int(ff["model_w"])
    internal_resize = bool(ff["internal_resize"])
    dense_post_stride4_layout: Dict[str, Any] | None = None

    if self.post_uses_dense_scene():
        self.load_or_build_geom_stage(batch, cache)
        geom = _prepare_geom_for_eval_input(
            cache["geom"],
            gt_mask_geo_input=bool(self.gt_mask_geo_input),
            gt_sfm_geo_input=bool(getattr(self, "gt_sfm_geo_input", False)),
            gt_points_at_dlt_support=bool(getattr(self, "gt_points_at_dlt_support", False)),
            dlt_reproj_min=getattr(self, "dlt_reproj_min", None),
            match_cycle_min=getattr(self, "match_cycle_min", None),
            match_score_min=getattr(self, "match_score_min", None),
        )
        ff_points_scene = ff["ff_points_dev"].detach().cpu().float().clone()
        ff_mask_scene = ff["ff_mask_dev"].detach().cpu().bool().clone()
        ff_conf_scene = ff["ff_conf_dev"].detach().cpu().float().clone()
        geo_points_scene = geom["dlt_points_internal"].detach().cpu().float()
        geo_mask_scene = geom["dlt_mask_internal"].detach().cpu().bool()
        geo_score_variants_scene = {
            str(name): values.detach().cpu().float()
            for name, values in geom.get("dlt_score_variants_internal", {}).items()
        }
        geo_score_default_key = str(geom.get("dlt_score_default_key", "reproj_inv1p"))
        if "dlt_scores_internal" in geom and geo_score_default_key not in geo_score_variants_scene:
            geo_score_variants_scene[geo_score_default_key] = geom["dlt_scores_internal"].detach().cpu().float()
        if "track_length_ratio" not in geo_score_variants_scene:
            geo_score_variants_scene["track_length_ratio"] = (
                    geo_mask_scene.to(dtype=geo_points_scene.dtype) * (
                        2.0 / float(max(int(geo_mask_scene.shape[0]), 1)))
            ).contiguous()

        scene = {
            "dataset_name": str(batch.get("dataset_name", "unknown")),
            "scene_name": str(batch.get("seq_name", "unknown")),
            "ff_pts": ff_points_scene,
            "ff_msks": ff_mask_scene,
            "ff_conf": ff_conf_scene,
            "ff_extrinsics": ff["ff_extr_dev"].detach().cpu().float(),
            "ff_intrinsics": ff["ff_intr_dev"].detach().cpu().float(),
            "geo_pts": geo_points_scene,
            "geo_msks": geo_mask_scene,
            "geo_extrinsics": geom["camera_extrinsics"].detach().cpu().float(),
            "geo_intrinsics": geom["camera_intrinsics_internal"].detach().cpu().float(),
            "gt_pts": geom["gt_points_model"].detach().cpu().float(),
            "gt_msks": geom["gt_mask_model"].detach().cpu().bool(),
            "gt_extrinsics": geom["gt_extr4"].detach().cpu().float(),
            "gt_intrinsics": geom["gt_intr_model"].detach().cpu().float(),
            "images": ff["images_ff_dev"].detach().cpu().float(),
        }
        if "dlt_scores_internal" in geom:
            scene["geo_point_scores"] = geom["dlt_scores_internal"].detach().cpu().float()
        if geo_score_variants_scene:
            scene["geo_point_score_variants"] = geo_score_variants_scene
        if self.gt_mask_geo_input:
            scene = _mask_scene_geo_with_gt(scene)
        if self._post_dense_require_vggt_features:
            if self.ggpt_model.image_feature_mode in {"vggt__cnn_upsample", "vggt__anyup_upsample"}:
                vggt_features = ff.get("vggt_cnn_features")
            elif self.ggpt_model.image_feature_mode == "vggt__dpt_upsample":
                vggt_features = ff.get("vggt_dpt_tokens")
            else:
                vggt_features = None
            if vggt_features is None:
                raise AssertionError(
                    f"GGPT post row requires VGGT features for image_feature_mode={self.ggpt_model.image_feature_mode!r}, "
                    "but the feedforward cache did not provide them."
                )
            if self.shuffle_vggt_features:
                vggt_features = _shuffle_vggt_eval_features(
                    vggt_features,
                    scene_name=str(scene["scene_name"]),
                )
        else:
            vggt_features = None
        scene = self.load_aligned_single_ggpt_scene(
            base_dataset_cls=self._ggpt_base_dataset_cls,
            scene=scene,
            dataset_kwargs=self.ggpt_dataset_kwargs,
            mode="demo",
        )
        dense_scene = _build_dense_eval_scene(
            scene=scene,
            stride=int(self._post_dense_stride),
            vggt_features=vggt_features,
        )
        dense_batch = self._move_to_device([dense_scene], self.device)
        with torch.no_grad():
            out = self.ggpt_model(dense_batch)
        v = int(dense_scene["view_count"])
        h = int(dense_scene["height"])
        w = int(dense_scene["width"])
        grid_height = int(dense_scene["grid_height"])
        grid_width = int(dense_scene["grid_width"])
        prediction_resolution = str(out.get("prediction_resolution", "dense")).strip().lower()
        ff_points_n = int(out["ff_pts_out"].shape[0])
        dense_points_n = int(v * h * w)
        stride4_points_n = int(v * grid_height * grid_width)
        if ff_points_n == stride4_points_n:
            prediction_resolution = "stride4"
        elif ff_points_n == dense_points_n:
            prediction_resolution = "dense"
        else:
            raise AssertionError(
                "GGPT post output cardinality does not match dense or stride4 layout: "
                f"ff_pts_out={ff_points_n}, dense_points={dense_points_n}, stride4_points={stride4_points_n}, "
                f"dataset={scene['dataset_name']} scene={scene['scene_name']}"
            )
        if prediction_resolution == "stride4":
            grid_y_idx = torch.as_tensor(dense_scene["grid_y_idx"], device=self.device, dtype=torch.long)
            grid_x_idx = torch.as_tensor(dense_scene["grid_x_idx"], device=self.device, dtype=torch.long)
            dense_post_stride4_layout = {
                "ff_pts_out": out["ff_pts_out"],
                "view_count": int(v),
                "model_height": int(h),
                "model_width": int(w),
                "grid_height": int(grid_height),
                "grid_width": int(grid_width),
                "grid_y_idx": grid_y_idx,
                "grid_x_idx": grid_x_idx,
            }

            pred_pts = _stride4_grid_flat_to_dense(
                out["ff_pts_out"],
                view_count=v,
                height=h,
                width=w,
                grid_height=grid_height,
                grid_width=grid_width,
                grid_y_idx=grid_y_idx,
                grid_x_idx=grid_x_idx,
            ).float()
            pred_conf = _stride4_grid_flat_to_dense(
                out["ff_pts_conf_out"],
                view_count=v,
                height=h,
                width=w,
                grid_height=grid_height,
                grid_width=grid_width,
                grid_y_idx=grid_y_idx,
                grid_x_idx=grid_x_idx,
            ).reshape(v, h, w).float()
            pred_chunk_mask = _build_stride_center_eval_mask(
                view_count=v,
                height=h,
                width=w,
                stride=int(self._post_dense_stride),
                device=pred_pts.device,
            )
            pred_mask = pred_chunk_mask & torch.isfinite(pred_pts).all(dim=-1)
            geo_msks = _stride4_grid_flat_to_dense(
                out.get("geo_msks", out["dlt_msks"]).to(dtype=pred_pts.dtype),
                view_count=v,
                height=h,
                width=w,
                grid_height=grid_height,
                grid_width=grid_width,
                grid_y_idx=grid_y_idx,
                grid_x_idx=grid_x_idx,
            ).reshape(v, h, w) > 0.5
            geo_pts_out = _stride4_grid_flat_to_dense(
                out.get("geo_pts_out", out["dlt_pts_out"]),
                view_count=v,
                height=h,
                width=w,
                grid_height=grid_height,
                grid_width=grid_width,
                grid_y_idx=grid_y_idx,
                grid_x_idx=grid_x_idx,
            ).float()
            geo_pts_conf_out = _stride4_grid_flat_to_dense(
                out.get("geo_pts_conf_out", out["dlt_pts_conf_out"]),
                view_count=v,
                height=h,
                width=w,
                grid_height=grid_height,
                grid_width=grid_width,
                grid_y_idx=grid_y_idx,
                grid_x_idx=grid_x_idx,
            ).reshape(v, h, w).float()
        else:
            pred_pts = out["ff_pts_out"].reshape(v, h, w, 3).float()
            pred_conf = out["ff_pts_conf_out"].reshape(v, h, w).float()
            pred_chunk_mask = torch.ones((v, h, w), dtype=torch.bool, device=pred_pts.device)
            pred_mask = torch.isfinite(pred_pts).all(dim=-1)
            geo_msks = out.get("geo_msks", out["dlt_msks"]).reshape(v, h, w) > 0.5
            geo_pts_out = out.get("geo_pts_out", out["dlt_pts_out"]).reshape(v, h, w, 3).float()
            geo_pts_conf_out = out.get("geo_pts_conf_out", out["dlt_pts_conf_out"]).reshape(v, h, w).float()
        _maybe_write_dense_post_train_rrd(
            self,
            dense_scene=dense_scene,
            ff_pts_out_dense=pred_pts,
            ff_pts_conf_out_dense=pred_conf,
            dlt_pts_out_dense=geo_pts_out,
            dlt_pts_conf_out_dense=geo_pts_conf_out,
        )
    else:
        gt = self.build_geom_gt_inputs(batch=batch, ff=ff)
        shared_geom = self.geom_init_backend_override is not None
        prepared_geom = (
            shared_geom
            or bool(getattr(self, "gt_mask_geo_input", False))
            or bool(getattr(self, "gt_sfm_geo_input", False))
            or bool(getattr(self, "gt_points_at_dlt_support", False))
            or any(getattr(self, key, None) is not None for key in
                   ("dlt_reproj_min", "match_cycle_min", "match_score_min"))
        )
        if prepared_geom:
            # Filter estimated and oracle inputs through the same geometry path.
            # The cached raw geometry is reusable; filtering never mutates it.
            self.load_or_build_geom_stage(batch, cache)
            geom = cache["geom"]
        else:
            sfm_outputs = self.run_geom_stage(batch=batch, ff=ff, gt=gt)
            if sfm_outputs.get("points_success", False) is False:
                raise RuntimeError("GGPT post pipeline failed: SfM returned no valid points.")
        if prepared_geom:
            geom = _prepare_geom_for_eval_input(
                geom,
                gt_mask_geo_input=bool(getattr(self, "gt_mask_geo_input", False)),
                gt_sfm_geo_input=bool(getattr(self, "gt_sfm_geo_input", False)),
                gt_points_at_dlt_support=bool(getattr(self, "gt_points_at_dlt_support", False)),
                dlt_reproj_min=getattr(self, "dlt_reproj_min", None),
                match_cycle_min=getattr(self, "match_cycle_min", None),
                match_score_min=getattr(self, "match_score_min", None),
            )
            geo_pts_scene = geom["dlt_points_internal"].detach().cpu().float()
            geo_msks_scene = geom["dlt_mask_internal"].detach().cpu().bool()
            geo_extrinsics_scene = geom["camera_extrinsics"].detach().cpu().float()
            geo_intrinsics_scene = geom["camera_intrinsics_internal"].detach().cpu().float()
            if shared_geom:
                # Source backbones may construct geometry on a different grid
                # (e.g. Pi3 at 518 versus MASt3R at 512). Use the existing
                # evaluation-grid mapping rather than mixing pixel indices.
                aligned_geom = self.materialize_geom_eval_payload(ff=ff, geom=geom, finite_dense_dlt=True)
                geo_pts_scene = aligned_geom["dlt_points"].detach().cpu().float()
                geo_msks_scene = aligned_geom["dlt_mask"].detach().cpu().bool()
                geo_extrinsics_scene = aligned_geom["camera_extrinsics"].detach().cpu().float()
                geo_intrinsics_scene = aligned_geom["camera_intrinsics"].detach().cpu().float()
                if (model_h, model_w) != (eval_h, eval_w):
                    # Match the prior's native image grid, not the source
                    # scaffold's grid (e.g. Pi3's 392x518 versus 384x512).
                    geo_pts_scene = self._resize_hw_last_tensor(
                        geo_pts_scene, model_h, model_w, mode="nearest")
                    geo_msks_scene = self._resize_hw_last_tensor(
                        geo_msks_scene.float(), model_h, model_w, mode="nearest") > 0.5
                    geo_intrinsics_scene = self._resize_intrinsics(
                        geo_intrinsics_scene, eval_h, eval_w, model_h, model_w)
        else:
            geo_pts_scene = sfm_outputs["points"].detach().cpu().float()
            geo_msks_scene = sfm_outputs["point_masks"].detach().cpu().bool()
            geo_extrinsics_scene = (
                sfm_outputs["extrinsics"].detach().cpu().float()
                if "extrinsics" in sfm_outputs
                else None
            )
            # Keep the legacy chunked benchmark contract intact here: the old
            # H10/H16 canonical post rows fed the raw SfM intrinsics tensor into
            # the EvalDataset path, not the normalized cached camera payload.
            geo_intrinsics_scene = (
                sfm_outputs["intrinsics"].detach().cpu().float()
                if "intrinsics" in sfm_outputs
                else None
            )
        scene = {
            "dataset_name": str(batch.get("dataset_name", "unknown")),
            "scene_name": str(batch.get("seq_name", "unknown")),
            "ff_pts": ff["ff_points_dev"].detach().cpu().float().clone(),
            "ff_msks": ff["ff_mask_dev"].detach().cpu().bool().clone(),
            "ff_conf": ff["ff_conf_dev"].detach().cpu().float().clone(),
            "ff_extrinsics": ff["ff_extr_dev"].detach().cpu().float(),
            "ff_intrinsics": ff["ff_intr_dev"].detach().cpu().float(),
            "geo_pts": geo_pts_scene,
            "geo_msks": geo_msks_scene,
            "geo_extrinsics": geo_extrinsics_scene,
            "geo_intrinsics": geo_intrinsics_scene,
            "gt_pts": gt["gt_points_model"].detach().cpu().float(),
            "gt_msks": gt["gt_mask_model"].detach().cpu().bool(),
            "gt_extrinsics": gt["gt_extr4"].detach().cpu().float(),
            "gt_intrinsics": gt["gt_intr_model"].detach().cpu().float(),
            "images": ff["images_ff_dev"].detach().cpu().float(),
        }
        legacy_scene_ds_cls = self.make_legacy_val_single_scene_ggpt_dataset(self._ggpt_base_dataset_cls)
        dataset_kwargs = dict(self.ggpt_dataset_kwargs)
        dataset_kwargs["disable_gt_input_filters"] = bool(self.mode == "ggpt_post_no_gt_input_filters")
        scene_ds = legacy_scene_ds_cls(
            scene=scene,
            **dataset_kwargs,
        )
        scene_chunks, scene_processed = scene_ds[0]
        if len(scene_chunks) == 0:
            if not bool(dataset_kwargs.get("disable_gt_input_filters", False)):
                dataset_kwargs_retry = dict(dataset_kwargs)
                dataset_kwargs_retry["disable_gt_input_filters"] = True
                scene_ds = legacy_scene_ds_cls(
                    scene=scene,
                    **dataset_kwargs_retry,
                )
                scene_chunks, scene_processed = scene_ds[0]
            if len(scene_chunks) == 0:
                raise AssertionError(
                    "GGPT post produced zero chunks even after retry with GT input filters disabled. "
                    f"dataset={scene['dataset_name']} scene={scene['scene_name']}"
                )
        pts_collect = []
        conf_collect = []
        for chunk in scene_chunks:
            chunk_batch = self._move_to_device([chunk], self.device)
            with torch.no_grad():
                out = self.ggpt_model(chunk_batch)
            pts_collect.append(scene_ds.unnormalize_pts(chunk_batch[0], out["ff_pts_out"]))
            conf_collect.append(out["ff_pts_conf_out"])
        ff_pts_all = torch.cat(pts_collect, dim=0)
        ff_conf_all = torch.cat(conf_collect, dim=0)
        msks_in_scene = torch.stack([chunk["msks_in_scene"] for chunk in scene_chunks], dim=0).to(self.device)
        pred_pts, pred_conf, pred_chunk_mask = self._aggregate_chunks(
            ff_pts_all,
            ff_conf_all,
            msks_in_scene,
            {"ff_pts": scene_processed["ff_pts"].to(self.device)},
        )
        pred_mask = torch.isfinite(pred_pts).all(dim=-1)
        if not prepared_geom:
            camera_payload = self.resolve_geom_camera_payload(
                ff=ff,
                sfm_outputs=sfm_outputs,
                model_h=int(gt["model_h"]),
                model_w=int(gt["model_w"]),
            )
            dense_score_payload = self.sanitize_dense_dlt_scores(sfm_outputs=sfm_outputs)
            sparse_payload = self.sanitize_sparse_sfm_outputs(sfm_outputs=sfm_outputs)
            geom = self.build_geom_stage_payload(
                gt=gt,
                sfm_outputs=sfm_outputs,
                camera_payload=camera_payload,
                dense_score_payload=dense_score_payload,
                sparse_payload=sparse_payload,
            )

    geom_payload = self.materialize_geom_eval_payload(ff=ff, geom=geom, finite_dense_dlt=True)
    if internal_resize:
        if dense_post_stride4_layout is not None:
            pred_pts_eval = _stride4_grid_flat_to_mapped_dense(
                dense_post_stride4_layout["ff_pts_out"],
                view_count=int(dense_post_stride4_layout["view_count"]),
                src_height=int(dense_post_stride4_layout["model_height"]),
                src_width=int(dense_post_stride4_layout["model_width"]),
                dst_height=int(eval_h),
                dst_width=int(eval_w),
                grid_height=int(dense_post_stride4_layout["grid_height"]),
                grid_width=int(dense_post_stride4_layout["grid_width"]),
                grid_y_idx=dense_post_stride4_layout["grid_y_idx"],
                grid_x_idx=dense_post_stride4_layout["grid_x_idx"],
            ).float()
            pred_chunk_mask_eval = _build_eval_canvas_stride_center_mask(
                view_count=int(dense_post_stride4_layout["view_count"]),
                height=int(eval_h),
                width=int(eval_w),
                stride=int(self._post_dense_stride),
                device=pred_pts_eval.device,
            )
            pred_mask_eval = pred_chunk_mask_eval & torch.isfinite(pred_pts_eval).all(dim=-1)
        else:
            pred_pts_eval = self._resize_hw_last_tensor(pred_pts, eval_h, eval_w, mode="nearest")
            pred_mask_eval = self._resize_hw_last_tensor(pred_mask.float(), eval_h, eval_w, mode="nearest") > 0.5
            pred_chunk_mask_eval = (
                    self._resize_hw_last_tensor(pred_chunk_mask.float(), eval_h, eval_w, mode="nearest") > 0.5
            )
    else:
        pred_pts_eval = pred_pts
        pred_mask_eval = pred_mask
        pred_chunk_mask_eval = pred_chunk_mask
    pred_pts_eval = pred_pts_eval.detach().cpu().float()
    pred_mask_eval = pred_mask_eval.detach().cpu().bool()
    pred_chunk_mask_eval = pred_chunk_mask_eval.detach().cpu().bool()
    dlt_pts_eval = geom_payload["dlt_points"]
    dlt_mask_eval = geom_payload["dlt_mask"]
    cam_extr = geom_payload["camera_extrinsics"]
    if dlt_pts_eval.ndim != 4 or dlt_pts_eval.shape[-1] != 3:
        raise AssertionError(f"GGPT SfM dense points must be [V,H,W,3], got {tuple(dlt_pts_eval.shape)}")
    if dlt_mask_eval.ndim != 3:
        raise AssertionError(f"GGPT SfM dense mask must be [V,H,W], got {tuple(dlt_mask_eval.shape)}")
    if dlt_pts_eval.shape[:3] != dlt_mask_eval.shape:
        raise AssertionError(
            f"GGPT SfM dense points/mask shape mismatch: {tuple(dlt_pts_eval.shape)} vs {tuple(dlt_mask_eval.shape)}"
        )
    post_eval_mask = None
    post_eval_mask_kind = None
    if dense_post_stride4_layout is not None:
        post_eval_mask = _build_eval_canvas_stride_center_mask(
            view_count=int(pred_pts_eval.shape[0]),
            height=int(pred_pts_eval.shape[1]),
            width=int(pred_pts_eval.shape[2]),
            stride=int(self._post_dense_stride),
        ).detach().cpu().bool()
        post_eval_mask_kind = "stride4_centers"
    cache[post_cache_name] = self.cache_result(
        points=pred_pts_eval,
        mask=pred_mask_eval,
        payload=geom_payload,
        camera_extrinsics=cam_extr,
        extra={
            "chunk_mask": pred_chunk_mask_eval,
            "images": batch["images"].detach().cpu().float(),
        },
    )
    if post_eval_mask is not None:
        cache[post_cache_name]["eval_mask"] = post_eval_mask
        cache[post_cache_name]["eval_mask_kind"] = str(post_eval_mask_kind)
