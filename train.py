import os
import torch
from argparse import ArgumentParser, Namespace

from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from configs.MambaGRU import PredMambaConfig
from datasets.stcgs_dataset import GaussiansDataset
from models.georad3d import GeoRad3D
from models.variants import PUBLIC_VARIANTS, canonical_variant


def parse_view_depths(text: str):
    if not text:
        return [2, 4, 8]
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_loader_flag(policy: str, *, load_raw: bool, default_when_raw: bool, default_when_no_raw: bool) -> bool:
    if policy == "on":
        return True
    if policy == "off":
        return False
    return default_when_raw if load_raw else default_when_no_raw


def build_loader(dataset, *, batch_size: int, num_workers: int, shuffle: bool, load_raw: bool, pin_memory_policy: str, persistent_workers_policy: str, prefetch_factor: int):
    pin_memory = resolve_loader_flag(
        pin_memory_policy,
        load_raw=load_raw,
        default_when_raw=False,
        default_when_no_raw=True,
    )
    persistent_workers = False
    if num_workers > 0:
        persistent_workers = resolve_loader_flag(
            persistent_workers_policy,
            load_raw=load_raw,
            default_when_raw=False,
            default_when_no_raw=True,
        )
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    if num_workers > 0 and prefetch_factor > 0:
        if load_raw:
            kwargs["prefetch_factor"] = 1
        else:
            kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)



def build_model(args: Namespace, config: PredMambaConfig):
    model_variant = canonical_variant(args.model_variant)
    value_scale = args.value_scale
    if value_scale is None:
        value_scale = 70.0
    common_kwargs = dict(
        seq_in=config.seq_in,
        seq_out=config.seq_out,
        image_size=(config.image_height, config.image_width),
        view_depth=config.view_depth,
        point_dim=config.point_dim,
        d_model=args.d_model,
        n_layer=args.n_layer,
        d_intermediate=config.d_intermediate,
        ssm_cfg=config.ssm_cfg,
        attn_layer_idx=config.attn_layer_idx,
        attn_cfg=config.attn_cfg,
        rms_norm=config.rms_norm,
        residual_in_fp32=config.residual_in_fp32,
        fused_add_norm=config.fused_add_norm,
        initializer_cfg={"initializer_range": 0.1},
        lr=args.lr,
        value_scale=float(value_scale),
    )
    return GeoRad3D(
        **common_kwargs,
        model_variant=model_variant,
        cfm_sigma=args.cfm_sigma,
        cfm_solver_steps=args.cfm_solver_steps,
        geometry_loss_weight=args.geometry_loss_weight,
        radiometry_loss_weight=args.radiometry_loss_weight,
        cfm_loss_weight=args.cfm_loss_weight,
        render_loss_weight=args.render_loss_weight,
        proj_loss_weight=args.proj_loss_weight,
        smooth_loss_weight=args.smooth_loss_weight,
        summary_method=args.summary_method,
        summary_quantile=args.summary_quantile,
        summary_blend_alpha=args.summary_blend_alpha,
        summary_anchor=args.summary_anchor,
        eval_num_samples=args.eval_num_samples,
        train_render_view_depths=parse_view_depths(args.train_render_view_depths),
        val_render_metrics=args.val_render_metrics,
        intensity_weight_alpha=args.intensity_weight_alpha,
        intensity_weight_beta=args.intensity_weight_beta,
        intensity_weight_clamp=args.intensity_weight_clamp,
        max_render_batches_for_val=args.max_render_batches_for_val,
        flow_token_chunk_size=args.flow_token_chunk_size,
        train_det_solver_steps=args.train_det_solver_steps,
        transport_basis_dim=args.transport_basis_dim,
        transport_basis_type=args.transport_basis_type,
        transport_residual_weight=args.transport_residual_weight,
        transport_field_smooth_weight=args.transport_field_smooth_weight,
        transport_residual_reg_weight=args.transport_residual_reg_weight,
        transport_field_xyz_loss_weight=args.transport_field_xyz_loss_weight,
        transport_center_mode=args.transport_center_mode,
        direct_geom_hidden_dim=args.direct_geom_hidden_dim,
    )



def maybe_load_init_ckpt(model, init_ckpt: str):
    if not init_ckpt:
        return
    ckpt_path = os.path.expanduser(init_ckpt)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"init_ckpt not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[INIT_CKPT] Loaded from {ckpt_path}")
    if missing:
        print(f"[INIT_CKPT] Missing keys ({len(missing)}): {missing[:20]}")
    if unexpected:
        print(f"[INIT_CKPT] Unexpected keys ({len(unexpected)}): {unexpected[:20]}")



def main(args: Namespace, config: PredMambaConfig):
    model = build_model(args, config)
    maybe_load_init_ckpt(model, args.init_ckpt)

    need_raw = args.enable_render_supervision or args.val_render_metrics
    train_dataset = GaussiansDataset(
        args.dataset_dir,
        args.json_path,
        mode="train",
        seq_len=config.seq_len,
        hdf_path=args.hdf_path if need_raw else "",
    )
    val_dataset = GaussiansDataset(
        args.dataset_dir,
        args.json_path,
        mode="val",
        seq_len=config.seq_len,
        hdf_path=args.hdf_path if need_raw else "",
    )

    train_data = build_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        load_raw=need_raw,
        pin_memory_policy=args.loader_pin_memory,
        persistent_workers_policy=args.loader_persistent_workers,
        prefetch_factor=args.loader_prefetch_factor,
    )
    val_data = build_loader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        load_raw=need_raw,
        pin_memory_policy=args.loader_pin_memory,
        persistent_workers_policy=args.loader_persistent_workers,
        prefetch_factor=args.loader_prefetch_factor,
    )

    model.set_norm_denorm(train_dataset)

    monitor = args.monitor_metric
    mode = args.monitor_mode or ("max" if "csi" in monitor else "min")
    callbacks = [
        ModelCheckpoint(
            monitor=monitor,
            mode=mode,
            dirpath=os.path.join(args.save_dir, "checkpoints"),
            save_top_k=1,
            save_last=True,
            filename="model-{epoch:02d}",
        )
    ]
    logger = TensorBoardLogger(args.save_dir, name="lightning_logs")
    trainer = Trainer(
        default_root_dir=args.save_dir,
        devices=args.devices,
        precision=args.precision,
        max_epochs=args.max_epochs,
        log_every_n_steps=args.log_every_n_steps,
        gradient_clip_val=0.1,
        gradient_clip_algorithm="norm",
        callbacks=callbacks,
        logger=logger,
        fast_dev_run=args.fast_dev_run,
    )

    trainer.fit(model, train_data, val_data)


if __name__ == "__main__":
    seed_everything(0)

    parser = ArgumentParser()
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--fast_dev_run", type=int, default=0, help="Run this many batches for an interactive smoke test; 0 runs normal training.")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--precision", type=str, default="16-mixed")
    parser.add_argument("--log_every_n_steps", type=int, default=10)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layer", type=int, default=32)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--hdf_path", type=str, default="")
    parser.add_argument("--save_dir", type=str, default="outputs")

    parser.add_argument("--model_variant", type=canonical_variant, default="georad3d", choices=PUBLIC_VARIANTS)
    parser.add_argument(
        "--value_scale",
        type=float,
        default=None,
        help="Radar-value scale used by evaluation/render losses. Defaults to 70.",
    )
    parser.add_argument("--monitor_metric", type=str, default="val_loss")
    parser.add_argument("--monitor_mode", type=str, default="")

    parser.add_argument("--cfm_sigma", type=float, default=0.15)
    parser.add_argument("--cfm_solver_steps", type=int, default=8)
    parser.add_argument("--eval_num_samples", type=int, default=6)
    parser.add_argument("--summary_method", type=str, default="quantile", choices=["mean", "median", "quantile"])
    parser.add_argument("--summary_quantile", type=float, default=0.8)
    parser.add_argument("--summary_blend_alpha", type=float, default=0.65)
    parser.add_argument("--summary_anchor", type=str, default="base", choices=["det", "base"])

    parser.add_argument("--geometry_loss_weight", type=float, default=1.0)
    parser.add_argument("--radiometry_loss_weight", type=float, default=1.0)
    parser.add_argument("--cfm_loss_weight", type=float, default=0.75)
    parser.add_argument("--render_loss_weight", type=float, default=0.0)
    parser.add_argument("--proj_loss_weight", type=float, default=0.0)
    parser.add_argument("--smooth_loss_weight", type=float, default=0.05)

    parser.add_argument("--intensity_weight_alpha", type=float, default=2.0)
    parser.add_argument("--intensity_weight_beta", type=float, default=1.5)
    parser.add_argument("--intensity_weight_clamp", type=float, default=6.0)

    parser.add_argument("--train_render_view_depths", type=str, default="2,4,8")
    parser.add_argument("--enable_render_supervision", action="store_true")
    parser.add_argument("--val_render_metrics", action="store_true")
    parser.add_argument("--max_render_batches_for_val", type=int, default=1)
    parser.add_argument("--flow_token_chunk_size", type=int, default=16384)
    parser.add_argument("--train_det_solver_steps", type=int, default=0)
    parser.add_argument("--transport_basis_dim", type=int, default=4)
    parser.add_argument("--transport_basis_type", type=str, default="poly3", choices=["poly3", "hat4"])
    parser.add_argument("--transport_residual_weight", type=float, default=0.15)
    parser.add_argument("--transport_field_smooth_weight", type=float, default=0.02)
    parser.add_argument("--transport_residual_reg_weight", type=float, default=0.01)
    parser.add_argument("--transport_field_xyz_loss_weight", type=float, default=0.0)
    parser.add_argument("--transport_center_mode", type=str, default="mean", choices=["mean"])
    parser.add_argument("--direct_geom_hidden_dim", type=int, default=200)
    parser.add_argument("--init_ckpt", type=str, default="")
    parser.add_argument("--loader_pin_memory", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--loader_persistent_workers", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--loader_prefetch_factor", type=int, default=2)

    args = parser.parse_args()
    main(args, PredMambaConfig())
