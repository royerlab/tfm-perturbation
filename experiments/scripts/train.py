"""Main training/evaluation script for ops_multi_modal benchmark."""

import logging
import os
from pathlib import Path

import hydra
import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def _upload_resolved_hydra_config_to_wandb(
    wandb_logger: object | None, cfg: DictConfig, output_dir: Path
) -> None:
    """Upload full resolved Hydra config early for troubleshooting."""
    if wandb_logger is None:
        return
    try:
        experiment = getattr(wandb_logger, "experiment", None)
        if experiment is None:
            return
        resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
        if isinstance(resolved_cfg, dict) and hasattr(experiment, "config"):
            experiment.config.update(
                {"hydra_config": resolved_cfg},
                allow_val_change=True,
            )

        resolved_yaml = OmegaConf.to_yaml(cfg, resolve=True)
        config_dump_path = output_dir / "wandb_hydra_config_resolved.yaml"
        config_dump_path.write_text(resolved_yaml, encoding="utf-8")
        if hasattr(experiment, "save"):
            experiment.save(str(config_dump_path))
        if hasattr(experiment, "summary"):
            experiment.summary["hydra_config_path"] = str(config_dump_path)
    except (AttributeError, OSError, TypeError, ValueError, RuntimeError) as exc:
        log.warning("Failed to upload resolved Hydra config to WandB: %s", exc)


def _derive_wandb_run_name(cfg: DictConfig) -> str:
    model_target = str(cfg.model.get("_target_", "model"))
    model_name = model_target.split(".")[-1].replace("Model", "").lower() or "model"
    dataset_name = str(cfg.data.get("dataset", "dataset"))
    split_id = str(cfg.data.get("split_id", "na"))
    return f"{model_name}_{dataset_name}_fold{split_id}"


def _resolve_run_name(cfg: DictConfig) -> str:
    logger_cfg = cfg.get("logger")
    if logger_cfg:
        configured_name = logger_cfg.get("name")
        if configured_name not in {None, "", "gpalla"}:
            return str(configured_name)
    return _derive_wandb_run_name(cfg)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training script.

    Modes
    -----
    - train_and_eval: Train model and save checkpoint
    - eval_only: Validate checkpoint settings (no external evaluation)

    Parameters
    ----------
    cfg : DictConfig
        Hydra configuration.
    """
    log.info("=" * 80)
    log.info("OPS Multi-Modal Benchmark")
    log.info("=" * 80)
    log.info(f"\nConfiguration:\n{OmegaConf.to_yaml(cfg)}")

    # Set global seed for reproducibility
    pl.seed_everything(cfg.seed, workers=True)
    log.info(f"Set random seed: {cfg.seed}")

    # Setup output directories under a run-scoped path in checkpoints.
    # Example: <data.output_dir>/checkpoints/presage_cellxstate_fold0/
    run_name = _resolve_run_name(cfg)
    output_root_dir = Path(cfg.data.output_dir)
    output_root_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_root_dir / "checkpoints" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"\nBase output directory: {output_root_dir}")
    log.info(f"Run output directory: {output_dir}")

    wandb_logger = None
    if cfg.get("logger"):
        if cfg.logger.get("enabled", False):
            logger_cfg_dict = OmegaConf.to_container(cfg.logger, resolve=True)
            if not isinstance(logger_cfg_dict, dict):
                raise TypeError("logger config must resolve to a mapping.")
            base_url = logger_cfg_dict.pop("base_url", None)
            if isinstance(base_url, str) and base_url:
                os.environ["WANDB_BASE_URL"] = base_url
            logger_name = logger_cfg_dict.get("name")
            if logger_name in {None, "", "gpalla"}:
                logger_cfg_dict["name"] = run_name
            logger_cfg_dict.pop("enabled", None)
            logger_cfg = OmegaConf.create(logger_cfg_dict)
            wandb_logger = instantiate(logger_cfg)
            if callable(wandb_logger):
                wandb_logger = wandb_logger()
    _upload_resolved_hydra_config_to_wandb(
        wandb_logger=wandb_logger,
        cfg=cfg,
        output_dir=output_dir,
    )

    # Instantiate model (models handle their own data loading)
    log.info("\n" + "=" * 80)
    log.info("Instantiating model...")
    log.info("=" * 80)
    model = instantiate(cfg.model)

    log.info(f"Model: {model.__class__.__name__}")
    log.info(f"Model modality: {model.get_modality()}")
    log.info(f"Model parameters: {model.num_parameters():,}")

    # Execute based on mode
    results = {}

    perturbation_key = cfg.data.get(
        "perturbation_key", cfg.data.get("target_key", "Perturbation")
    )
    context_key = cfg.data.get("context_key", None)

    if cfg.mode == "train_and_eval":
        # Training phase
        log.info("\n" + "=" * 80)
        log.info("Starting training...")
        log.info("=" * 80)

        log.info(f"Max epochs: {cfg.model.max_epochs}")

        datamodule = None
        datamodule_cfg = cfg.get("datamodule")
        if datamodule_cfg and datamodule_cfg.get("_target_"):
            log.info("Instantiating datamodule from Hydra config...")
            datamodule = instantiate(datamodule_cfg)
            perturbation_key = getattr(datamodule, "perturbation_col", perturbation_key)
            log.info(f"Datamodule: {datamodule.__class__.__name__}")

        train_success = False
        try:
            if datamodule is not None:
                train_results = model.fit(
                    output_dir=output_dir,
                    datamodule=datamodule,
                    max_epochs=cfg.model.max_epochs,
                    accelerator=cfg.model.accelerator,
                    devices=cfg.model.devices,
                    logger=wandb_logger,
                    seed=cfg.get("seed", 42),
                    save_representations=False,
                )
            else:
                train_results = model.fit(
                    data_path=cfg.data.get("data_path"),
                    output_dir=output_dir,
                    perturbation_key=perturbation_key,
                    context_key=context_key,
                    train_ratio=cfg.data.get("train_ratio", 0.8),
                    val_ratio=cfg.data.get("val_ratio", 0.1),
                    test_ratio=cfg.data.get("test_ratio", 0.1),
                    n_cells=cfg.data.get("n_cells"),
                    counts_layer=cfg.data.get("counts_layer", "raw_counts"),
                    max_epochs=cfg.model.max_epochs,
                    accelerator=cfg.model.accelerator,
                    devices=cfg.model.devices,
                    logger=wandb_logger,
                    seed=cfg.get("seed", 42),
                    save_representations=False,
                )
            results["training"] = train_results
            train_success = True
        finally:
            # PRESAGE uses a custom training loop (no Lightning Trainer finalize hook).
            # Finalize explicitly so WANDB reliably uploads and marks run complete.
            if wandb_logger is not None and hasattr(wandb_logger, "finalize"):
                finalize_status = "success" if train_success else "failed"
                wandb_logger.finalize(finalize_status)

        # Save final checkpoint
        if model.__class__.__name__ == "SCLDMModel":
            checkpoint_name = "scldm_fm.ckpt"
        else:
            model_name = model.__class__.__name__.lower().replace("model", "")
            checkpoint_name = f"{model_name}_model.ckpt"
        model.save_checkpoint(checkpoint_dir / checkpoint_name)
        log.info(f"\nSaved final checkpoint to: {checkpoint_dir / checkpoint_name}")

        presage_val_metrics = results.get("training", {}).get("presage_val_metrics")
        presage_test_metrics = results.get("training", {}).get("presage_test_metrics")
        if isinstance(presage_val_metrics, dict):
            results["validation"] = presage_val_metrics
            log.info("PRESAGE validation metrics: %s", presage_val_metrics)
        if isinstance(presage_test_metrics, dict):
            results["test"] = presage_test_metrics
            log.info("PRESAGE test metrics: %s", presage_test_metrics)

    elif cfg.mode == "eval_only":
        log.info("\n" + "=" * 80)
        log.info("Running in eval_only mode")
        log.info("=" * 80)
        checkpoint_path_raw = cfg.get("checkpoint_path")
        if checkpoint_path_raw:
            checkpoint_path = Path(str(checkpoint_path_raw))
            if checkpoint_path.exists():
                log.warning(
                    "Checkpoint loading is not implemented in this workflow yet; "
                    "provided checkpoint will be ignored: %s",
                    checkpoint_path,
                )
            else:
                log.warning(
                    "checkpoint_path was provided but not found (%s). "
                    "Continuing because eval_only does not run checkpoint loading yet.",
                    checkpoint_path,
                )
        else:
            log.info(
                "No checkpoint_path provided. "
                "eval_only will perform configuration checks only."
            )

    log.info("\n" + "=" * 80)
    log.info("Benchmark complete!")
    log.info("=" * 80)

if __name__ == "__main__":
    main()
