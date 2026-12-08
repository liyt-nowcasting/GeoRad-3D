import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor
from torch.optim import AdamW
from torch.utils.checkpoint import checkpoint
from transformers import get_cosine_schedule_with_warmup

from common.cfm.cfm import ConditionalFlowMatcher
from diff_gaussian_rasterization_radar import GaussianRasterizationSettings, GaussianRasterizer
from models.MambaGRU import MixerModel
from models.variants import canonical_variant
from utils.losses import WeightedHuberLoss, pooled_csi
from utils.metrics import Evaluator


GEOM_DIM = 10
RAD_DIM = 6
POINT_DIM = 16

VARIANT_PRESETS: Dict[str, Dict[str, object]] = {
    "georad3d": {
        "use_state_split": True,
        "geometry_mode": "transport_field_lite",
        "radiometry_mode": "direct_cfm",
        "cfm_target": "radiometry",
        "transport_use_height": True,
        "transport_use_shear": True,
        "transport_use_token_residual": True,
    },
    "hybrid": {
        "use_state_split": True,
        "geometry_mode": "transport",
        "radiometry_mode": "direct_cfm",
        "cfm_target": "radiometry",
    },
    "radiometry_cfm": {
        "use_state_split": True,
        "geometry_mode": "transport",
        "radiometry_mode": "cfm",
        "cfm_target": "radiometry",
    },
    "full_state_cfm": {
        "use_state_split": True,
        "geometry_mode": "transport",
        "radiometry_mode": "cfm",
        "cfm_target": "full_state",
    },
}


class FlowFieldMLP(nn.Module):
    def __init__(self, target_dim: int, cond_dim: int, hidden_dim: int, chunk_size: int = 16384) -> None:
        super().__init__()
        self.target_dim = target_dim
        self.chunk_size = max(0, int(chunk_size))
        self.time_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.net = nn.Sequential(
            nn.Linear(target_dim + cond_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, target_dim),
        )

    def _forward_flat(self, x_flat: Tensor, t_flat: Tensor, cond_flat: Tensor) -> Tensor:
        t_embed = self.time_proj(t_flat[:, None].to(dtype=x_flat.dtype))
        h = torch.cat([x_flat, cond_flat, t_embed], dim=-1)
        return self.net(h)

    def forward(self, x_t: Tensor, t: Tensor, cond: Tensor, chunk_size: Optional[int] = None) -> Tensor:
        b, l, n, c = x_t.shape
        total = b * l * n
        chunk = self.chunk_size if chunk_size is None else max(0, int(chunk_size))

        x_flat = x_t.reshape(total, c)
        cond_flat = cond.reshape(total, cond.shape[-1])
        t_flat = t.repeat_interleave(l * n)

        if chunk <= 0 or total <= chunk:
            out = self._forward_flat(x_flat, t_flat, cond_flat)
            return out.reshape(b, l, n, self.target_dim)

        outs = []
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            outs.append(self._forward_flat(x_flat[start:end], t_flat[start:end], cond_flat[start:end]))
        return torch.cat(outs, dim=0).reshape(b, l, n, self.target_dim)


class GeoRad3D(LightningModule):
    def __init__(
        self,
        seq_in: int,
        seq_out: int,
        image_size: Tuple[int, int],
        view_depth: int,
        point_dim: int,
        d_model: int,
        n_layer: int,
        d_intermediate: int,
        ssm_cfg,
        attn_layer_idx,
        attn_cfg,
        rms_norm,
        residual_in_fp32,
        fused_add_norm,
        initializer_cfg=None,
        device=None,
        dtype=None,
        lr: float = 5e-4,
        value_scale: float = 70.0,
        model_variant: str = "georad3d",
        cfm_sigma: float = 0.15,
        cfm_solver_steps: int = 8,
        geometry_loss_weight: float = 1.0,
        radiometry_loss_weight: float = 1.0,
        cfm_loss_weight: float = 0.75,
        render_loss_weight: float = 0.0,
        proj_loss_weight: float = 0.0,
        smooth_loss_weight: float = 0.05,
        summary_method: str = "quantile",
        summary_quantile: float = 0.80,
        summary_blend_alpha: float = 0.65,
        summary_anchor: str = "base",
        eval_num_samples: int = 6,
        train_render_view_depths: Optional[Sequence[int]] = None,
        val_render_metrics: bool = False,
        intensity_weight_alpha: float = 2.0,
        intensity_weight_beta: float = 1.5,
        intensity_weight_clamp: float = 6.0,
        max_render_batches_for_val: int = 1,
        flow_token_chunk_size: int = 16384,
        train_det_solver_steps: int = 0,
        transport_basis_dim: int = 4,
        transport_basis_type: str = "poly3",
        transport_residual_weight: float = 0.15,
        transport_field_smooth_weight: float = 0.02,
        transport_residual_reg_weight: float = 0.01,
        transport_field_xyz_loss_weight: float = 0.0,
        transport_center_mode: str = "mean",
        direct_geom_hidden_dim: int = 200,
    ) -> None:
        super().__init__()
        model_variant = canonical_variant(model_variant)
        if model_variant not in VARIANT_PRESETS:
            raise ValueError(f"Unknown model_variant={model_variant}. Choices: {sorted(VARIANT_PRESETS)}")
        preset = VARIANT_PRESETS[model_variant]
        self.model_variant = model_variant
        self.use_state_split = bool(preset["use_state_split"])
        self.geometry_mode = str(preset["geometry_mode"])
        self.radiometry_mode = str(preset["radiometry_mode"])
        self.cfm_target = str(preset["cfm_target"])
        self.transport_use_height = bool(preset.get("transport_use_height", True))
        self.transport_use_shear = bool(preset.get("transport_use_shear", True))
        self.transport_use_token_residual = bool(preset.get("transport_use_token_residual", True))

        self.seq_in = seq_in
        self.seq_out = seq_out
        self.image_height, self.image_width = image_size
        self.view_depths = [i for i in range(view_depth)]
        self.train_render_view_depths = list(train_render_view_depths or [2, 4, 8])
        self.lr = lr
        self.value_scale = value_scale
        self.eval_num_samples = int(eval_num_samples)
        self.summary_method = summary_method
        self.summary_quantile = float(summary_quantile)
        self.summary_blend_alpha = float(summary_blend_alpha)
        self.summary_anchor = str(summary_anchor)
        if self.summary_anchor not in {"det", "base"}:
            raise ValueError(f"summary_anchor must be 'det' or 'base', got {self.summary_anchor}")
        self.cfm_solver_steps = int(cfm_solver_steps)
        self.geometry_loss_weight = float(geometry_loss_weight)
        self.radiometry_loss_weight = float(radiometry_loss_weight)
        self.cfm_loss_weight = float(cfm_loss_weight)
        self.render_loss_weight = float(render_loss_weight)
        self.proj_loss_weight = float(proj_loss_weight)
        self.smooth_loss_weight = float(smooth_loss_weight)
        self.val_render_metrics = bool(val_render_metrics)
        self.max_render_batches_for_val = int(max_render_batches_for_val)
        self.flow_token_chunk_size = max(0, int(flow_token_chunk_size))
        self.train_det_solver_steps = max(0, int(train_det_solver_steps))
        self.transport_basis_dim = max(1, int(transport_basis_dim))
        self.transport_basis_type = str(transport_basis_type)
        if self.transport_basis_type not in {"poly3", "hat4"}:
            raise ValueError(
                f"transport_basis_type must be one of ['poly3', 'hat4'], got {self.transport_basis_type}"
            )
        if self.transport_basis_type == "hat4" and self.transport_basis_dim != 4:
            raise ValueError("hat4 is defined as a matched four-function basis and requires transport_basis_dim=4")
        self.transport_residual_weight = float(transport_residual_weight)
        self.transport_field_smooth_weight = float(transport_field_smooth_weight)
        self.transport_residual_reg_weight = float(transport_residual_reg_weight)
        self.transport_field_xyz_loss_weight = float(transport_field_xyz_loss_weight)
        self.transport_center_mode = str(transport_center_mode)
        self.direct_geom_hidden_dim = int(direct_geom_hidden_dim)
        if self.direct_geom_hidden_dim <= 0:
            raise ValueError("direct_geom_hidden_dim must be positive")
        self.weighted_huber = WeightedHuberLoss(
            delta=1.0,
            alpha=float(intensity_weight_alpha),
            beta=float(intensity_weight_beta),
            clamp_max=float(intensity_weight_clamp),
        )
        self.flow_matcher = ConditionalFlowMatcher(sigma=float(cfm_sigma))

        factory_kwargs = {"device": device, "dtype": dtype}

        if self.use_state_split:
            self.geom_in = nn.Sequential(
                nn.Linear(GEOM_DIM, d_model, **factory_kwargs),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.rad_in = nn.Sequential(
                nn.Linear(RAD_DIM, d_model, **factory_kwargs),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.state_fuse = nn.Sequential(
                nn.Linear(d_model * 2, d_model, **factory_kwargs),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
        else:
            self.linear_in = nn.Sequential(
                nn.Linear(point_dim, d_model, **factory_kwargs),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

        self.embed = MixerModel(
            d_model=d_model,
            n_layer=n_layer,
            d_intermediate=d_intermediate,
            ssm_cfg=ssm_cfg,
            attn_layer_idx=attn_layer_idx,
            attn_cfg=attn_cfg,
            rms_norm=rms_norm,
            initializer_cfg=initializer_cfg,
            fused_add_norm=fused_add_norm,
            residual_in_fp32=residual_in_fp32,
            **factory_kwargs,
        )

        if self.geometry_mode == "direct_multihorizon":
            self.direct_lead_embed = nn.Embedding(self.seq_out, d_model, **factory_kwargs)
            self.direct_geom_head = nn.Sequential(
                nn.Linear(d_model, self.direct_geom_hidden_dim, **factory_kwargs),
                nn.LayerNorm(self.direct_geom_hidden_dim, **factory_kwargs),
                nn.GELU(),
                nn.Linear(self.direct_geom_hidden_dim, GEOM_DIM, **factory_kwargs),
            )
        else:
            self.geom_head = nn.Linear(d_model, GEOM_DIM, **factory_kwargs)

        if self.geometry_mode == "transport_field_lite":
            self.transport_field_head = nn.Sequential(
                nn.Linear(d_model, d_model, **factory_kwargs),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, self.transport_basis_dim * 7, **factory_kwargs),
            )

        if self.radiometry_mode in {"direct", "direct_cfm"}:
            self.rad_head = nn.Linear(d_model, RAD_DIM, **factory_kwargs)
        if self.radiometry_mode in {"cfm", "direct_cfm"}:
            target_dim = RAD_DIM if self.cfm_target == "radiometry" else POINT_DIM
            cond_dim = d_model + POINT_DIM
            self.flow_field = FlowFieldMLP(
                target_dim=target_dim,
                cond_dim=cond_dim,
                hidden_dim=d_model,
                chunk_size=self.flow_token_chunk_size,
            )

        self.save_hyperparameters(ignore=["initializer_cfg", "ssm_cfg", "attn_layer_idx", "attn_cfg", "device", "dtype"])

    # ------------------------------------------------------------------
    # Dataset normalization hooks
    # ------------------------------------------------------------------
    def set_norm_denorm(self, dataset):
        self.norm_points = dataset.norm_points
        self.denorm_points = dataset.denorm_points
        self.norm_delta = dataset.norm_delta
        self.denorm_delta = dataset.denorm_delta
        self.split_state = dataset.split_state
        self.compose_state = dataset.compose_state
        self.norm_geom = dataset.norm_geom
        self.denorm_geom = dataset.denorm_geom
        self.norm_rad = dataset.norm_rad
        self.denorm_rad = dataset.denorm_rad
        self.norm_geom_step = dataset.norm_geom_step
        self.denorm_geom_step = dataset.denorm_geom_step
        self.norm_rad_step = dataset.norm_rad_step
        self.denorm_rad_step = dataset.denorm_rad_step
        self.geom_mean_abs = dataset.geom_mean.clone()
        self.geom_std_abs = dataset.geom_std.clone()
        self.geom_step_mean_abs = dataset.geom_step_mean.clone()
        self.geom_step_std_abs = dataset.geom_step_std.clone()

    # ------------------------------------------------------------------
    # Core state-space model
    # ------------------------------------------------------------------
    def encode_state(self, points_abs: Tensor) -> Tensor:
        if points_abs.ndim == 3:
            points_abs = points_abs[:, None]
            squeeze = True
        else:
            squeeze = False

        if self.use_state_split:
            geom, rad = self.split_state(points_abs)
            geom_emb = self.geom_in(self.norm_geom(geom))
            rad_emb = self.rad_in(self.norm_rad(rad))
            emb = self.state_fuse(torch.cat([geom_emb, rad_emb], dim=-1))
        else:
            emb = self.linear_in(self.norm_points(points_abs))

        if squeeze:
            return emb[:, 0]
        return emb

    def _embed_step(self, step_embedding: Tensor, pre_hidden_states_list=None, inference_params=None, **mixer_kwargs):
        if self.training and step_embedding.requires_grad:
            return checkpoint(
                self.embed,
                step_embedding,
                pre_hidden_states_list,
                inference_params=inference_params,
                use_reentrant=False,
                **mixer_kwargs,
            )
        return self.embed(step_embedding, pre_hidden_states_list, inference_params=inference_params, **mixer_kwargs)

    @staticmethod
    def _normalize_geom_quaternion(geom: Tensor) -> Tensor:
        xyz = geom[..., :3]
        scales = geom[..., 3:6]
        quat = F.normalize(geom[..., 6:], dim=-1)
        return torch.cat([xyz, scales, quat], dim=-1)

    @staticmethod
    def _split_geom_components(geom: Tensor) -> Tuple[Tensor, Tensor]:
        return geom[..., :3], geom[..., 3:]

    def _normalize_z_for_field(self, z: Tensor) -> Tensor:
        z_mean = self.geom_mean_abs[2].to(device=z.device, dtype=z.dtype)
        z_std = self.geom_std_abs[2].to(device=z.device, dtype=z.dtype)
        z_norm = (z - z_mean) / (3.0 * z_std.clamp_min(1e-6))
        return torch.clamp(z_norm, -1.0, 1.0)

    def _height_basis(self, z_norm: Tensor) -> Tensor:
        if not self.transport_use_height:
            basis = [torch.ones_like(z_norm)]
            for _ in range(1, self.transport_basis_dim):
                basis.append(torch.zeros_like(z_norm))
            return torch.stack(basis, dim=-1)

        # The default (paper) path uses a bounded polynomial basis.  Keep the
        # first four functions bit-for-bit identical for backward compatibility.
        if self.transport_basis_type == "poly3":
            candidates = [
                torch.ones_like(z_norm),
                z_norm,
                z_norm * z_norm,
                z_norm * z_norm * z_norm,
                torch.sin(np.pi * z_norm),
                torch.cos(np.pi * z_norm),
            ]
            basis = candidates[: self.transport_basis_dim]
            power = 4
            while len(basis) < self.transport_basis_dim:
                basis.append(z_norm.pow(power))
                power += 1
            return torch.stack(basis, dim=-1)

        if self.transport_basis_type == "hat4":
            # Matched-capacity local-support basis on the same clipped height
            # domain as the default cubic basis.  It introduces no learned
            # parameters or bandwidth hyperparameter.
            z = z_norm.clamp(-1.0, 1.0)
            centers = z.new_tensor([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
            width = 2.0 / 3.0
            phi = torch.clamp(1.0 - (z[..., None] - centers).abs() / width, min=0.0)
            return phi / phi.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        raise ValueError(f"Unsupported transport_basis_type={self.transport_basis_type}")

    def _pool_context(self, hidden_states: Tensor) -> Tensor:
        return hidden_states.mean(dim=1)

    def _norm_xyz_step(self, xyz_step: Tensor) -> Tensor:
        mean = self.geom_step_mean_abs[:3].to(device=xyz_step.device, dtype=xyz_step.dtype)
        std = self.geom_step_std_abs[:3].to(device=xyz_step.device, dtype=xyz_step.dtype).clamp_min(1e-6)
        return (xyz_step - mean) / std

    def _transport_scales(self, device, dtype) -> Tuple[Tensor, Tensor]:
        step_std = self.geom_step_std_abs.to(device=device, dtype=dtype)
        geom_std = self.geom_std_abs.to(device=device, dtype=dtype)
        trans_scale = step_std[:3].clamp_min(1e-4)
        xy_step = step_std[:2].mean()
        xy_extent = geom_std[:2].mean().clamp_min(1e-4)
        affine_scale = torch.clamp(xy_step / xy_extent, min=1e-4, max=1.0)
        return trans_scale, affine_scale

    def _predict_transport_field(self, global_ctx: Tensor) -> Tensor:
        coeffs = self.transport_field_head(global_ctx).view(global_ctx.shape[0], self.transport_basis_dim, 7)
        trans_scale, affine_scale = self._transport_scales(global_ctx.device, global_ctx.dtype)
        coeffs = coeffs.clone()
        coeffs[..., :3] = torch.tanh(coeffs[..., :3]) * trans_scale.view(1, 1, 3)
        coeffs[..., 3:] = torch.tanh(coeffs[..., 3:]) * affine_scale
        if not self.transport_use_height and coeffs.shape[1] > 1:
            coeffs[:, 1:] = 0.0
        if not self.transport_use_shear:
            coeffs[..., 3:] = 0.0
        return coeffs

    def _compute_xy_center(self, prev_xyz: Tensor) -> Tensor:
        if self.transport_center_mode != "mean":
            raise ValueError(f"Unsupported transport_center_mode={self.transport_center_mode}")
        return prev_xyz[..., :2].mean(dim=1, keepdim=True)

    def _evaluate_transport_field(self, field_coeffs: Tensor, prev_xyz: Tensor) -> Tuple[Tensor, Tensor]:
        z_norm = self._normalize_z_for_field(prev_xyz[..., 2])
        basis = self._height_basis(z_norm)
        params = torch.einsum("bnk,bkp->bnp", basis, field_coeffs)
        tx, ty, tz, d, e1, e2, omega = params.unbind(dim=-1)
        if self.transport_use_shear:
            center_xy = self._compute_xy_center(prev_xyz)
            rel_xy = prev_xyz[..., :2] - center_xy
            dx = tx + (d + e1) * rel_xy[..., 0] + (e2 - omega) * rel_xy[..., 1]
            dy = ty + (e2 + omega) * rel_xy[..., 0] + (d - e1) * rel_xy[..., 1]
        else:
            dx = tx
            dy = ty
        delta_xyz = torch.stack([dx, dy, tz], dim=-1)
        return delta_xyz, params

    def _update_geometry_with_field(self, hidden_states: Tensor, prev_geom_abs: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        token_geom_step_abs = self.denorm_geom_step(self.geom_head(hidden_states))
        token_delta_xyz = token_geom_step_abs[..., :3]
        shape_step_abs = token_geom_step_abs[..., 3:]
        global_ctx = self._pool_context(hidden_states)
        field_coeffs = self._predict_transport_field(global_ctx)
        prev_xyz, _ = self._split_geom_components(prev_geom_abs)
        delta_xyz_field, field_params = self._evaluate_transport_field(field_coeffs, prev_xyz)
        if self.transport_use_token_residual and self.transport_residual_weight > 0:
            delta_xyz_res = self.transport_residual_weight * token_delta_xyz
        else:
            delta_xyz_res = torch.zeros_like(token_delta_xyz)
        geom_step_abs = torch.cat([delta_xyz_field + delta_xyz_res, shape_step_abs], dim=-1)
        geom_abs = prev_geom_abs + geom_step_abs
        geom_abs = self._normalize_geom_quaternion(geom_abs)
        return geom_abs, geom_step_abs, {
            "field_coeffs": field_coeffs,
            "field_params": field_params,
            "delta_xyz_field": delta_xyz_field,
            "delta_xyz_res": delta_xyz_res,
        }

    def _encode_observed_history(
        self,
        past_points_abs: Tensor,
        inference_params=None,
        **mixer_kwargs,
    ) -> Tuple[Tensor, object]:
        """Encode the observed sequence once and return the final token features.

        This helper is shared by the autoregressive models and the direct
        multi-horizon geometry control.  The latter predicts every future
        geometry from this observed-history representation plus a lead
        embedding, before any future-state feedback is consumed.
        """
        pre_hidden_states_list = None
        hidden_states = None
        for i in range(self.seq_in):
            step_embedding = self.encode_state(past_points_abs[:, i])
            hidden_states, pre_hidden_states_list = self._embed_step(
                step_embedding,
                pre_hidden_states_list,
                inference_params=inference_params,
                **mixer_kwargs,
            )
        if hidden_states is None:
            raise RuntimeError("Observed-history encoder received an empty sequence")
        return hidden_states, pre_hidden_states_list

    def _predict_direct_multihorizon_geometry(self, history_hidden: Tensor) -> Tensor:
        """Predict all absolute future geometries in parallel.

        The dependency graph is intentionally restricted to observed history
        and the lead index.  No predicted future geometry or radiometry is an
        input to this decoder.
        """
        if self.geometry_mode != "direct_multihorizon":
            raise RuntimeError("Direct multi-horizon geometry requested for a different geometry mode")
        lead_ids = torch.arange(self.seq_out, device=history_hidden.device)
        lead_emb = self.direct_lead_embed(lead_ids).to(dtype=history_hidden.dtype)
        direct_ctx = history_hidden[:, None, :, :] + lead_emb[None, :, None, :]
        geom_norm = self.direct_geom_head(direct_ctx)
        geom_abs = self.denorm_geom(geom_norm)
        return self._normalize_geom_quaternion(geom_abs)

    def rollout_base(self, past_points_abs: Tensor, inference_params=None, **mixer_kwargs) -> Dict[str, Tensor]:
        b, l, n, c = past_points_abs.shape
        assert l == self.seq_in, f"Expected {self.seq_in} input steps, got {l}"

        history_hidden, pre_hidden_states_list = self._encode_observed_history(
            past_points_abs,
            inference_params=inference_params,
            **mixer_kwargs,
        )
        direct_geom_all = None
        if self.geometry_mode == "direct_multihorizon":
            direct_geom_all = self._predict_direct_multihorizon_geometry(history_hidden)

        last_state_abs = past_points_abs[:, -1]
        last_geom_abs, last_rad_abs = self.split_state(last_state_abs)
        prev_state_abs = last_state_abs
        prev_geom_abs = last_geom_abs

        future_contexts: List[Tensor] = []
        geom_base_list: List[Tensor] = []
        rad_base_list: List[Tensor] = []
        state_base_list: List[Tensor] = []
        geom_step_list: List[Tensor] = []
        field_coeff_list: List[Tensor] = []
        geom_residual_xyz_list: List[Tensor] = []
        field_delta_xyz_list: List[Tensor] = []

        for tau in range(self.seq_out):
            step_embedding = self.encode_state(prev_state_abs)
            hidden_states, pre_hidden_states_list = self._embed_step(
                step_embedding,
                pre_hidden_states_list,
                inference_params=inference_params,
                **mixer_kwargs,
            )
            future_contexts.append(hidden_states)

            if self.geometry_mode == "direct_multihorizon":
                if direct_geom_all is None:
                    raise RuntimeError("direct_geom_all was not constructed")
                geom_abs = direct_geom_all[:, tau]
                geom_step_abs = geom_abs - prev_geom_abs
                geom_step_list.append(geom_step_abs)
            elif self.geometry_mode == "transport":
                geom_pred = self.geom_head(hidden_states)
                geom_step_abs = self.denorm_geom_step(geom_pred)
                geom_abs = prev_geom_abs + geom_step_abs
                geom_step_list.append(geom_step_abs)
            elif self.geometry_mode == "transport_field_lite":
                geom_abs, geom_step_abs, field_aux = self._update_geometry_with_field(hidden_states, prev_geom_abs)
                geom_step_list.append(geom_step_abs)
                field_coeff_list.append(field_aux["field_coeffs"])
                geom_residual_xyz_list.append(field_aux["delta_xyz_res"])
                field_delta_xyz_list.append(field_aux["delta_xyz_field"])
            else:
                geom_pred = self.geom_head(hidden_states)
                geom_abs = self.denorm_geom(geom_pred)
                geom_step_list.append(geom_abs - prev_geom_abs)
            geom_abs = self._normalize_geom_quaternion(geom_abs)

            if self.radiometry_mode in {"direct", "direct_cfm"}:
                rad_abs = self.denorm_rad(self.rad_head(hidden_states))
            else:
                rad_abs = last_rad_abs

            state_abs = self.compose_state(geom_abs, rad_abs)
            geom_base_list.append(geom_abs)
            rad_base_list.append(rad_abs)
            state_base_list.append(state_abs)
            prev_geom_abs = geom_abs
            prev_state_abs = state_abs

        geom_base = torch.stack(geom_base_list, dim=1)
        rad_base = torch.stack(rad_base_list, dim=1)
        state_base = torch.stack(state_base_list, dim=1)
        contexts = torch.stack(future_contexts, dim=1)
        geom_steps = torch.stack(geom_step_list, dim=1)
        field_coeffs = torch.stack(field_coeff_list, dim=1) if field_coeff_list else None
        geom_residual_xyz = torch.stack(geom_residual_xyz_list, dim=1) if geom_residual_xyz_list else None
        field_delta_xyz = torch.stack(field_delta_xyz_list, dim=1) if field_delta_xyz_list else None
        return {
            "geom_base": geom_base,
            "rad_base": rad_base,
            "state_base": state_base,
            "contexts": contexts,
            "geom_steps": geom_steps,
            "field_coeffs": field_coeffs,
            "geom_residual_xyz": geom_residual_xyz,
            "field_delta_xyz": field_delta_xyz,
            "history_hidden": history_hidden,
        }

    def _flow_field_forward(self, x_t: Tensor, t: Tensor, cond: Tensor) -> Tensor:
        return self.flow_field(x_t, t, cond, chunk_size=self.flow_token_chunk_size)

    def _flow_field_forward_checkpointed(self, x_t: Tensor, t: Tensor, cond: Tensor, track_grad: bool = True) -> Tensor:
        if track_grad and self.training and (x_t.requires_grad or cond.requires_grad):
            return checkpoint(self._flow_field_forward, x_t, t, cond, use_reentrant=False)
        return self._flow_field_forward(x_t, t, cond)

    def build_flow_condition(self, contexts: Tensor, state_base_abs: Tensor) -> Tensor:
        return torch.cat([contexts, self.norm_points(state_base_abs)], dim=-1)

    def compute_cfm_training(
        self,
        base_outputs: Dict[str, Tensor],
        future_points_abs: Tensor,
        return_cond: bool = False,
    ) -> Dict[str, Tensor]:
        state_base_abs = base_outputs["state_base"]
        cond = self.build_flow_condition(base_outputs["contexts"], state_base_abs)
        if self.cfm_target == "radiometry":
            _, future_rad_abs = self.split_state(future_points_abs)
            y1 = self.norm_rad(future_rad_abs) - self.norm_rad(base_outputs["rad_base"])
            weight_src = future_rad_abs[..., 0]
        elif self.cfm_target == "full_state":
            y1 = self.norm_points(future_points_abs) - self.norm_points(state_base_abs)
            weight_src = future_points_abs[..., 3]
        else:
            raise ValueError(f"Unsupported cfm_target={self.cfm_target}")

        x0 = torch.randn_like(y1)
        t, x_t, u_t = self.flow_matcher.sample_location_and_conditional_flow(x0, y1)
        v_t = self._flow_field_forward_checkpointed(x_t, t, cond, track_grad=True)
        cfm_loss = self.weighted_huber(v_t, u_t, intensity_abs=weight_src)
        result = {
            "cfm_loss": cfm_loss,
            "flow_target": y1,
        }
        if return_cond:
            result["flow_cond"] = cond
        return result

    def integrate_flow(
        self,
        cond: Tensor,
        num_samples: int = 1,
        track_grad: bool = False,
        solver_steps: Optional[int] = None,
        initial_state: Optional[Tensor] = None,
    ) -> Tensor:
        target_dim = RAD_DIM if self.cfm_target == "radiometry" else POINT_DIM
        if num_samples == 0:
            return torch.empty(0, device=cond.device, dtype=cond.dtype)

        steps = self.cfm_solver_steps if solver_steps is None else int(solver_steps)
        steps = max(1, steps)
        dt = 1.0 / steps

        expected_shape = (cond.shape[0], num_samples, self.seq_out, cond.shape[2], target_dim)
        if initial_state is not None:
            if tuple(initial_state.shape) != expected_shape:
                raise ValueError(
                    f"initial_state has shape {tuple(initial_state.shape)}, expected {expected_shape}"
                )
            initial_state = initial_state.to(device=cond.device, dtype=cond.dtype)

        with torch.set_grad_enabled(track_grad):
            samples = []
            for sample_idx in range(num_samples):
                if initial_state is not None:
                    y = initial_state[:, sample_idx].clone()
                elif sample_idx == 0:
                    y = torch.zeros(cond.shape[0], self.seq_out, cond.shape[2], target_dim, device=cond.device, dtype=cond.dtype)
                else:
                    y = torch.randn(cond.shape[0], self.seq_out, cond.shape[2], target_dim, device=cond.device, dtype=cond.dtype)
                for step in range(steps):
                    t = torch.full((cond.shape[0],), (step + 0.5) / steps, device=cond.device, dtype=cond.dtype)
                    dy = self._flow_field_forward_checkpointed(y, t, cond, track_grad=track_grad)
                    y = y + dt * dy
                samples.append(y)
        return torch.stack(samples, dim=1)

    def decode_flow_samples(self, base_outputs: Dict[str, Tensor], residual_samples: Tensor) -> Tuple[Tensor, Tensor]:
        state_base_abs = base_outputs["state_base"]
        if self.cfm_target == "radiometry":
            base_norm = self.norm_rad(base_outputs["rad_base"])[:, None]
            rad_norm = base_norm + residual_samples
            rad_abs = self.denorm_rad(rad_norm)
            geom_base = base_outputs["geom_base"][:, None].expand(-1, residual_samples.shape[1], -1, -1, -1)
            states = self.compose_state(geom_base, rad_abs)
            return rad_abs, states
        base_norm = self.norm_points(state_base_abs)[:, None]
        state_abs = self.denorm_points(base_norm + residual_samples)
        geom_abs, rad_abs = self.split_state(state_abs)
        geom_abs = self._normalize_geom_quaternion(geom_abs)
        state_abs = self.compose_state(geom_abs, rad_abs)
        return rad_abs, state_abs

    def forward(
        self,
        past_points_abs: Tensor,
        num_samples: Optional[int] = None,
        solver_steps: Optional[int] = None,
        initial_state: Optional[Tensor] = None,
        inference_params=None,
        **mixer_kwargs,
    ):
        base_outputs = self.rollout_base(past_points_abs, inference_params=inference_params, **mixer_kwargs)
        outputs = {
            "geom_base": base_outputs["geom_base"],
            "rad_base": base_outputs["rad_base"],
            "state_base": base_outputs["state_base"],
            "geom_steps": base_outputs["geom_steps"],
        }
        if base_outputs.get("field_coeffs") is not None:
            outputs["field_coeffs"] = base_outputs["field_coeffs"]
            outputs["geom_residual_xyz"] = base_outputs["geom_residual_xyz"]
            outputs["field_delta_xyz"] = base_outputs["field_delta_xyz"]
        if self.radiometry_mode == "direct":
            outputs["state_det"] = base_outputs["state_base"]
            outputs["state_samples"] = base_outputs["state_base"][:, None]
            outputs["rad_det"] = base_outputs["rad_base"]
            outputs["rad_samples"] = base_outputs["rad_base"][:, None]
            return outputs

        cond = self.build_flow_condition(base_outputs["contexts"], base_outputs["state_base"])
        sample_count = self.eval_num_samples if num_samples is None else int(num_samples)
        residual_samples = self.integrate_flow(
            cond,
            num_samples=max(1, sample_count),
            solver_steps=solver_steps,
            initial_state=initial_state,
        )
        rad_samples, state_samples = self.decode_flow_samples(base_outputs, residual_samples)
        outputs["rad_samples"] = rad_samples
        outputs["state_samples"] = state_samples
        outputs["rad_det"] = rad_samples[:, 0]
        outputs["state_det"] = state_samples[:, 0]
        return outputs

    # ------------------------------------------------------------------
    # Losses and training logic
    # ------------------------------------------------------------------
    def _extract_points_raw_seq(self, batch):
        if isinstance(batch, dict):
            return batch.get("points"), batch.get("raw"), batch.get("seq")
        if isinstance(batch, (tuple, list)):
            if len(batch) == 3:
                return batch[0], batch[1], batch[2]
            if len(batch) == 2:
                return batch[0], batch[1], None
            if len(batch) == 1:
                return batch[0], None, None
        return batch, None, None

    def compute_losses(self, batch) -> Dict[str, Tensor]:
        points, raw, _ = self._extract_points_raw_seq(batch)
        past_points = points[:, : self.seq_in]
        future_points = points[:, self.seq_in :]
        base_outputs = self.rollout_base(past_points)
        future_geom, future_rad = self.split_state(future_points)

        losses: Dict[str, Tensor] = {}
        geom_loss = F.huber_loss(self.norm_geom(base_outputs["geom_base"]), self.norm_geom(future_geom), reduction="mean")
        losses["geom_loss"] = geom_loss

        if self.geometry_mode in {"transport", "transport_field_lite", "direct_multihorizon"}:
            past_geom_last, _ = self.split_state(past_points[:, -1])
            geom_prev = torch.cat([past_geom_last[:, None], future_geom[:, :-1]], dim=1)
            geom_step_target = future_geom - geom_prev
            geom_step_loss = F.huber_loss(
                self.norm_geom_step(base_outputs["geom_steps"]),
                self.norm_geom_step(geom_step_target),
                reduction="mean",
            )
            losses["geom_step_loss"] = geom_step_loss
        else:
            losses["geom_step_loss"] = torch.zeros_like(geom_loss)

        smooth_loss = torch.tensor(0.0, device=points.device, dtype=points.dtype)
        if self.smooth_loss_weight > 0 and base_outputs["geom_steps"].shape[1] > 1:
            smooth_loss = (base_outputs["geom_steps"][:, 1:] - base_outputs["geom_steps"][:, :-1]).abs().mean()
        losses["smooth_loss"] = smooth_loss

        field_smooth_loss = torch.tensor(0.0, device=points.device, dtype=points.dtype)
        residual_reg_loss = torch.tensor(0.0, device=points.device, dtype=points.dtype)
        field_xyz_loss = torch.tensor(0.0, device=points.device, dtype=points.dtype)
        if self.geometry_mode == "transport_field_lite":
            if base_outputs.get("field_coeffs") is not None and base_outputs["field_coeffs"].shape[1] > 1:
                field_smooth_loss = (base_outputs["field_coeffs"][:, 1:] - base_outputs["field_coeffs"][:, :-1]).abs().mean()
            if base_outputs.get("geom_residual_xyz") is not None:
                residual_reg_loss = base_outputs["geom_residual_xyz"].abs().mean()
            if base_outputs.get("field_delta_xyz") is not None:
                field_xyz_target = geom_step_target[..., :3]
                field_xyz_loss = F.huber_loss(
                    self._norm_xyz_step(base_outputs["field_delta_xyz"]),
                    self._norm_xyz_step(field_xyz_target),
                    reduction="mean",
                )
        losses["field_smooth_loss"] = field_smooth_loss
        losses["residual_reg_loss"] = residual_reg_loss
        losses["field_xyz_loss"] = field_xyz_loss

        need_render_supervision = raw is not None and (self.render_loss_weight > 0 or self.proj_loss_weight > 0)
        need_det_state = need_render_supervision or (raw is not None and (not self.training) and self.val_render_metrics)

        if self.radiometry_mode == "direct":
            rad_loss = self.weighted_huber(
                self.norm_rad(base_outputs["rad_base"]),
                self.norm_rad(future_rad),
                intensity_abs=future_rad[..., 0],
            )
            losses["rad_loss"] = rad_loss
            losses["cfm_loss"] = torch.zeros_like(rad_loss)
            det_state = base_outputs["state_base"]
        elif self.radiometry_mode == "direct_cfm":
            rad_loss = self.weighted_huber(
                self.norm_rad(base_outputs["rad_base"]),
                self.norm_rad(future_rad),
                intensity_abs=future_rad[..., 0],
            )
            cfm_outputs = self.compute_cfm_training(base_outputs, future_points, return_cond=need_det_state)
            losses["rad_loss"] = rad_loss
            losses["cfm_loss"] = cfm_outputs["cfm_loss"]
            det_state = base_outputs["state_base"]
            if need_det_state:
                det_solver_steps = self.cfm_solver_steps
                if self.training and self.train_det_solver_steps > 0:
                    det_solver_steps = self.train_det_solver_steps
                det_samples = self.integrate_flow(
                    cfm_outputs["flow_cond"],
                    num_samples=1,
                    track_grad=need_render_supervision and self.training,
                    solver_steps=det_solver_steps,
                )
                _, det_state_samples = self.decode_flow_samples(base_outputs, det_samples)
                det_state = det_state_samples[:, 0]
        else:
            cfm_outputs = self.compute_cfm_training(base_outputs, future_points, return_cond=need_det_state)
            losses["rad_loss"] = torch.tensor(0.0, device=points.device, dtype=points.dtype)
            losses["cfm_loss"] = cfm_outputs["cfm_loss"]
            det_state = base_outputs["state_base"]
            if need_det_state:
                det_solver_steps = self.cfm_solver_steps
                if self.training and self.train_det_solver_steps > 0:
                    det_solver_steps = self.train_det_solver_steps
                det_samples = self.integrate_flow(
                    cfm_outputs["flow_cond"],
                    num_samples=1,
                    track_grad=need_render_supervision and self.training,
                    solver_steps=det_solver_steps,
                )
                _, det_state_samples = self.decode_flow_samples(base_outputs, det_samples)
                det_state = det_state_samples[:, 0]

        losses["render_loss"] = torch.tensor(0.0, device=points.device, dtype=points.dtype)
        losses["proj_loss"] = torch.tensor(0.0, device=points.device, dtype=points.dtype)
        if need_render_supervision:
            raw_future = raw[:, self.seq_in :]
            rendered = self.render_tensor(det_state, view_depths=self.train_render_view_depths)
            gt_subset = raw_future[:, :, :, self.train_render_view_depths]
            pred_zh = rendered[:, :, 0] * self.value_scale
            gt_zh = gt_subset[:, :, 0] * self.value_scale
            if self.render_loss_weight > 0:
                losses["render_loss"] = self.weighted_huber(pred_zh, gt_zh, intensity_abs=gt_zh)
            if self.proj_loss_weight > 0:
                pred_proj = pred_zh.max(dim=2).values
                gt_proj = gt_zh.max(dim=2).values
                losses["proj_loss"] = self.weighted_huber(pred_proj, gt_proj, intensity_abs=gt_proj)

        total = (
            self.geometry_loss_weight * losses["geom_loss"]
            + 0.5 * self.geometry_loss_weight * losses["geom_step_loss"]
            + self.radiometry_loss_weight * losses["rad_loss"]
            + self.cfm_loss_weight * losses["cfm_loss"]
            + self.render_loss_weight * losses["render_loss"]
            + self.proj_loss_weight * losses["proj_loss"]
            + self.smooth_loss_weight * losses["smooth_loss"]
            + self.transport_field_smooth_weight * losses["field_smooth_loss"]
            + self.transport_residual_reg_weight * losses["residual_reg_loss"]
            + self.transport_field_xyz_loss_weight * losses["field_xyz_loss"]
        )
        losses["loss"] = total
        losses["state_det"] = det_state
        return losses

    def training_step(self, batch, batch_idx: int) -> Tensor:
        losses = self.compute_losses(batch)
        log_dict = {
            "train_loss": losses["loss"],
            "train_geom": losses["geom_loss"],
            "train_geom_step": losses["geom_step_loss"],
            "train_rad": losses["rad_loss"],
            "train_cfm": losses["cfm_loss"],
            "train_render": losses["render_loss"],
            "train_proj": losses["proj_loss"],
            "train_field_smooth": losses["field_smooth_loss"],
            "train_res_reg": losses["residual_reg_loss"],
            "train_field_xyz": losses["field_xyz_loss"],
            "lr": self.trainer.lr_scheduler_configs[0].scheduler.get_last_lr()[0],
        }
        self.log_dict(log_dict, on_step=True, sync_dist=True, logger=True, prog_bar=True)
        return losses["loss"]

    def on_validation_epoch_start(self, *args, **kwargs):
        self.image_save_path = Path(self.trainer.default_root_dir if self.trainer.fast_dev_run else self.trainer.logger.log_dir) / "images"
        self.image_save_path.mkdir(parents=True, exist_ok=True)

    def validation_step(self, batch, batch_idx: int):
        points, raw, _ = self._extract_points_raw_seq(batch)
        losses = self.compute_losses(batch)
        self.log("val_loss", losses["loss"], sync_dist=True, prog_bar=True)
        self.log("val_geom", losses["geom_loss"], sync_dist=True)
        self.log("val_cfm", losses["cfm_loss"], sync_dist=True)
        self.log("val_field_smooth", losses["field_smooth_loss"], sync_dist=True)
        self.log("val_res_reg", losses["residual_reg_loss"], sync_dist=True)
        self.log("val_field_xyz", losses["field_xyz_loss"], sync_dist=True)

        if raw is not None and self.val_render_metrics and batch_idx < self.max_render_batches_for_val:
            raw_future = raw[:, self.seq_in :]
            rendered = self.render_tensor(losses["state_det"], view_depths=self.train_render_view_depths)
            pred_proj = rendered[:, :, 0].max(dim=2).values * self.value_scale
            gt_proj = raw_future[:, :, 0, self.train_render_view_depths].max(dim=2).values * self.value_scale
            csi30 = pooled_csi(pred_proj, gt_proj, threshold=30.0, pool=4)
            csi40 = pooled_csi(pred_proj, gt_proj, threshold=40.0, pool=16)
            self.log("val_csi30_4x4_proj", csi30, sync_dist=True, prog_bar=True)
            self.log("val_csi40_16x16_proj", csi40, sync_dist=True)
        return losses["loss"]


    # ------------------------------------------------------------------
    # Rendering and evaluation
    # ------------------------------------------------------------------
    def render_frame(
        self,
        points: Tensor,
        view_depths: Optional[Sequence[int]] = None,
        output_device=None,
    ) -> Tensor:
        if view_depths is None:
            view_depths = self.view_depths
        output_device = points.device if output_device is None else torch.device(output_device)
        requires_grad = bool(torch.is_grad_enabled())

        means3D = points[:, :3]
        intensity = points[:, 3:9]
        means2D = torch.zeros_like(
            means3D,
            dtype=points.dtype,
            device=points.device,
            requires_grad=requires_grad,
        )
        scales = F.softplus(points[:, 9:12])
        rotations = F.normalize(points[:, 12:16], dim=-1)
        cov3D_precomp = None

        rendered_views = []
        for view_depth in view_depths:
            raster_settings = GaussianRasterizationSettings(
                image_height=int(self.image_height),
                image_width=int(self.image_width),
                image_channel=intensity.shape[-1],
                scale_modifier=1.0,
                viewmatrix=torch.tensor(
                    [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                    device=means3D.device,
                    dtype=means3D.dtype,
                ),
                viewdepth=int(view_depth),
                prefiltered=False,
                debug=False,
            )
            rasterizer = GaussianRasterizer(raster_settings=raster_settings)
            rendered_radar, _ = rasterizer(
                means3D=means3D,
                means2D=means2D,
                intensity=intensity,
                scales=scales,
                rotations=rotations,
                cov3D_precomp=cov3D_precomp,
            )
            if rendered_radar.device != output_device:
                rendered_radar = rendered_radar.to(output_device)
            rendered_views.append(rendered_radar)
            del rasterizer, raster_settings
        return torch.stack(rendered_views, dim=1)

    def render_tensor(
        self,
        seq_points: Tensor,
        view_depths: Optional[Sequence[int]] = None,
        output_device=None,
    ) -> Tensor:
        if view_depths is None:
            view_depths = self.view_depths
        output_device = seq_points.device if output_device is None else torch.device(output_device)
        bsz, seq_len, _, _ = seq_points.shape
        rendered_seqs = []
        for b in range(bsz):
            batch_frames = []
            for seq_idx in range(seq_len):
                frame = self.render_frame(seq_points[b, seq_idx], view_depths=view_depths, output_device=output_device)
                batch_frames.append(frame)
            rendered_seqs.append(torch.stack(batch_frames, dim=0))
        return torch.stack(rendered_seqs, dim=0)

    def _apply_summary_blend(self, summary: Tensor, anchor: Optional[Tensor]) -> Tensor:
        if anchor is None:
            return summary
        alpha = float(self.summary_blend_alpha)
        if alpha >= 0.999:
            return summary
        return anchor + alpha * (summary - anchor)

    def _summarize_rendered_frames(self, frame_samples: List[Tensor], anchor_frame: Optional[Tensor] = None) -> Tensor:
        if len(frame_samples) == 1:
            summary = frame_samples[0]
            return self._apply_summary_blend(summary, anchor_frame)
        if self.summary_method == "mean":
            summary = frame_samples[0]
            for tensor in frame_samples[1:]:
                summary = summary + tensor
            summary = summary / float(len(frame_samples))
            return self._apply_summary_blend(summary, anchor_frame)
        stacked = torch.stack(frame_samples, dim=1)  # (B, S, C, D, H, W)
        if self.summary_method == "median":
            summary = stacked.median(dim=1).values
        elif self.summary_method == "quantile":
            summary = torch.quantile(stacked, q=float(self.summary_quantile), dim=1)
        else:
            summary = stacked.mean(dim=1)
        del stacked
        return self._apply_summary_blend(summary, anchor_frame)

    @torch.no_grad()
    def _render_and_summarize_test_samples(self, state_samples: Tensor, state_base: Optional[Tensor] = None) -> Tensor:
        num_samples = int(state_samples.shape[1])
        seq_len = int(state_samples.shape[2])
        output_device = state_samples.device
        summary_frames = []
        for seq_idx in range(seq_len):
            frame_samples = []
            for sample_idx in range(num_samples):
                frame = self.render_tensor(
                    state_samples[:, sample_idx, seq_idx : seq_idx + 1],
                    output_device=output_device,
                )[:, 0]
                frame_samples.append(frame)

            anchor_frame = None
            if self.summary_anchor == "det":
                anchor_frame = frame_samples[0]
            elif self.summary_anchor == "base" and state_base is not None:
                anchor_frame = self.render_tensor(
                    state_base[:, seq_idx : seq_idx + 1],
                    output_device=output_device,
                )[:, 0]

            summary_frame = self._summarize_rendered_frames(frame_samples, anchor_frame=anchor_frame)
            summary_frames.append(summary_frame)
            del frame_samples, summary_frame, anchor_frame
            if torch.cuda.is_available() and state_samples.is_cuda:
                torch.cuda.empty_cache()
        return torch.stack(summary_frames, dim=1)

    def on_test_start(self) -> None:
        self.evaluator = Evaluator(seq_len=self.seq_out, value_scale=self.value_scale)
        self.image_save_path = Path(self.trainer.default_root_dir if self.trainer.fast_dev_run else self.trainer.logger.log_dir) / "images"
        self.image_save_path.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        points, raw_data, seq = self._extract_points_raw_seq(batch)
        past_points = points[:, : self.seq_in]
        outputs = self(past_points, num_samples=self.eval_num_samples)
        state_samples = outputs["state_samples"]
        state_base = outputs.get("state_base")
        del past_points, points
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        render_imgs = self._render_and_summarize_test_samples(state_samples, state_base=state_base)
        del state_samples, state_base, outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        torch.clamp_(render_imgs[:, :, :2], 0, 1)
        torch.clamp_(render_imgs[:, :, 2:], -1, 1)
        gt = raw_data[:, self.seq_in :]
        self.evaluator(render_imgs, gt)
        del render_imgs, gt, raw_data
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_test_end(self) -> None:
        metrics = self.evaluator.get_metrics()
        score_path = Path(self.trainer.default_root_dir if self.trainer.fast_dev_run else self.trainer.logger.log_dir) / "score.json"
        with open(score_path, "w") as f:
            json.dump(metrics, f, indent=4)


    def configure_optimizers(self) -> dict:
        optimizer = AdamW(self.parameters(), lr=self.lr)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=100,
            num_training_steps=self.trainer.estimated_stepping_batches,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
