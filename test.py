from argparse import ArgumentParser, Namespace

import torch

from lightning import Trainer, seed_everything
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from configs.MambaGRU import PredMambaConfig
from datasets.stcgs_dataset import GaussiansDataset
from models.variants import PUBLIC_VARIANTS, canonical_variant
from train import build_model


def apply_checkpoint_architecture_metadata(args: Namespace) -> None:
    """Resolve architecture-critical test arguments from checkpoint metadata.

    Test-time controls such as solver steps and render summaries may be
    overridden deliberately.  Architecture fields may not: silently loading a
    Hat4 checkpoint under the legacy polynomial basis would preserve tensor
    shapes while changing the learned function.
    """
    if not args.ckpt_path:
        raise ValueError("--ckpt_path is required")
    checkpoint = torch.load(args.ckpt_path, map_location="cpu")
    hparams = checkpoint.get("hyper_parameters", {})
    if not isinstance(hparams, dict):
        hparams = {}

    legacy_defaults = {
        "transport_basis_type": "poly3",
        "transport_basis_dim": 4,
        "direct_geom_hidden_dim": 200,
    }
    for field, legacy_default in legacy_defaults.items():
        checkpoint_value = hparams.get(field, legacy_default)
        cli_value = getattr(args, field)
        if cli_value is not None and cli_value != checkpoint_value:
            raise ValueError(
                f"Architecture mismatch for {field}: checkpoint={checkpoint_value!r}, "
                f"CLI={cli_value!r}. Architecture fields cannot be overridden at test time."
            )
        setattr(args, field, checkpoint_value)

    args.model_variant = canonical_variant(args.model_variant)
    checkpoint_variant = hparams.get("model_variant")
    if checkpoint_variant is not None and canonical_variant(str(checkpoint_variant)) != args.model_variant:
        raise ValueError(
            f"model_variant mismatch: checkpoint={checkpoint_variant!r}, CLI={args.model_variant!r}"
        )


def resolve_loader_flag(policy: str, *, load_raw: bool, default_when_raw: bool, default_when_no_raw: bool) -> bool:
    if policy == "on":
        return True
    if policy == "off":
        return False
    return default_when_raw if load_raw else default_when_no_raw


def build_test_loader(dataset, *, batch_size: int, num_workers: int, load_raw: bool, pin_memory_policy: str, persistent_workers_policy: str, prefetch_factor: int):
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
        shuffle=False,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    if num_workers > 0 and prefetch_factor > 0:
        kwargs["prefetch_factor"] = 1 if load_raw else prefetch_factor
    return DataLoader(**kwargs)


def main(args: Namespace, config: PredMambaConfig):
    apply_checkpoint_architecture_metadata(args)
    model = build_model(args, config)
    test_dataset = GaussiansDataset(
        args.dataset_dir,
        args.json_path,
        hdf_path=args.hdf_path,
        mode="test",
        seq_len=config.seq_len,
    )
    test_data = build_test_loader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        load_raw=bool(args.hdf_path),
        pin_memory_policy=args.loader_pin_memory,
        persistent_workers_policy=args.loader_persistent_workers,
        prefetch_factor=args.loader_prefetch_factor,
    )

    model.set_norm_denorm(test_dataset)

    logger = TensorBoardLogger(args.save_dir, name="lightning_logs")
    trainer = Trainer(
        default_root_dir=args.save_dir,
        devices=args.devices,
        precision=args.precision,
        max_epochs=args.max_epochs,
        log_every_n_steps=args.log_every_n_steps,
        gradient_clip_val=0.1,
        gradient_clip_algorithm="norm",
        logger=logger,
        fast_dev_run=args.fast_dev_run,
    )

    trainer.test(model, test_data, ckpt_path=args.ckpt_path)


if __name__ == "__main__":
    seed_everything(0)

    parser = ArgumentParser()
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--fast_dev_run", type=int, default=0, help="Run this many test batches for an interactive smoke test; 0 runs the full test split.")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--precision", type=str, default="32")
    parser.add_argument("--log_every_n_steps", type=int, default=10)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layer", type=int, default=32)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--hdf_path", type=str, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="outputs")

    parser.add_argument("--model_variant", type=canonical_variant, default="georad3d", choices=PUBLIC_VARIANTS)
    parser.add_argument(
        "--value_scale",
        type=float,
        default=None,
        help="Radar-value scale used by evaluation. Defaults to 70.",
    )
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
    parser.add_argument("--transport_basis_dim", type=int, default=None)
    parser.add_argument("--transport_basis_type", type=str, default=None, choices=["poly3", "hat4"])
    parser.add_argument("--transport_residual_weight", type=float, default=0.15)
    parser.add_argument("--transport_field_smooth_weight", type=float, default=0.02)
    parser.add_argument("--transport_residual_reg_weight", type=float, default=0.01)
    parser.add_argument("--transport_field_xyz_loss_weight", type=float, default=0.0)
    parser.add_argument("--transport_center_mode", type=str, default="mean", choices=["mean"])
    parser.add_argument("--direct_geom_hidden_dim", type=int, default=None)
    parser.add_argument("--monitor_metric", type=str, default="val_loss")
    parser.add_argument("--monitor_mode", type=str, default="")
    parser.add_argument("--loader_pin_memory", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--loader_persistent_workers", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--loader_prefetch_factor", type=int, default=2)

    args = parser.parse_args()
    main(args, PredMambaConfig())
