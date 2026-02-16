"""Main training/evaluation script for ops_multi_modal benchmark."""

import logging
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
import hydra
import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training/evaluation script.

    Modes
    -----
    - train_and_eval: Train model, extract representations, evaluate
    - eval_only: Load checkpoint, extract representations, evaluate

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

    # Setup output directories
    # Use data config's output_dir (user-managed) instead of Hydra's runtime dir
    output_dir = Path(cfg.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    representation_dir = output_dir / "representations"
    representation_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"\nOutput directory: {output_dir}")

    # Instantiate model (models handle their own data loading)
    log.info("\n" + "=" * 80)
    log.info("Instantiating model...")
    log.info("=" * 80)

    model = instantiate(cfg.model)
    wandb_logger = None
    if cfg.get("logger"):
        if cfg.logger.get("enabled", False):
            logger_cfg_dict = OmegaConf.to_container(cfg.logger, resolve=True)
            if not isinstance(logger_cfg_dict, dict):
                raise TypeError("logger config must resolve to a mapping.")
            logger_cfg_dict.pop("enabled", None)
            logger_cfg = OmegaConf.create(logger_cfg_dict)
            wandb_logger = instantiate(logger_cfg)
            if callable(wandb_logger):
                wandb_logger = wandb_logger()

    log.info(f"Model: {model.__class__.__name__}")
    log.info(f"Model modality: {model.get_modality()}")
    log.info(f"Model parameters: {model.num_parameters():,}")

    # Execute based on mode
    results = {}

    perturbation_key = cfg.data.get(
        "perturbation_key", cfg.data.get("target_key", "Perturbation")
    )
    context_key = cfg.data.get("context_key", None)
    eval_type = cfg.evaluation.get("type", "classifier")
    eval_enabled = cfg.evaluation.get("enabled", False)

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

        if datamodule is not None:
            train_results = model.fit(
                output_dir=output_dir,
                datamodule=datamodule,
                max_epochs=cfg.model.max_epochs,
                accelerator=cfg.model.accelerator,
                devices=cfg.model.devices,
                logger=wandb_logger,
                seed=cfg.get("seed", 42),
                save_representations=eval_type == "classifier" and eval_enabled,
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
                save_representations=eval_type == "classifier" and eval_enabled,
            )
        results["training"] = train_results

        # Save final checkpoint
        if model.__class__.__name__ == "SCLDMModel":
            checkpoint_name = "scldm_fm.ckpt"
        else:
            model_name = model.__class__.__name__.lower().replace("model", "")
            checkpoint_name = f"{model_name}_model.ckpt"
        model.save_checkpoint(checkpoint_dir / checkpoint_name)
        log.info(f"\nSaved final checkpoint to: {checkpoint_dir / checkpoint_name}")

    elif cfg.mode == "eval_only":
        # Load checkpoint
        checkpoint_path = Path(cfg.checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        log.info("\n" + "=" * 80)
        log.info(f"Loading checkpoint from: {checkpoint_path}")
        log.info("=" * 80)

        # TODO: Load model state from checkpoint
        # This depends on the trainer implementation
        log.warning("Checkpoint loading not yet implemented in skeleton.")

    # Load representations (saved by trainer for scVI)
    if cfg.mode in ["train_and_eval", "eval_only"] and eval_type == "classifier" and eval_enabled:
        log.info("\n" + "=" * 80)
        log.info("Loading representations...")
        log.info("=" * 80)

        repr_path = representation_dir / "latent_representations.h5ad"
        adata_repr = ad.read_h5ad(repr_path)
        log.info(f"Loaded representations from: {repr_path}")
        log.info(f"  Shape: {adata_repr.shape}")

        representations = {}
        for split in ["train", "val", "test"]:
            mask = adata_repr.obs["split"] == split
            representations[split] = {
                "embeddings": adata_repr[mask].X,
                "labels": adata_repr[mask].obs[perturbation_key].values,
            }
            log.info(
                f"  {split}: {representations[split]['embeddings'].shape}, "
                f"labels: {len(representations[split]['labels'])}"
            )

    # Conditional generative evaluation (no outputs besides checkpoints)
    if cfg.mode == "train_and_eval" and eval_type == "perturbation_prediction":
        log.info("\n" + "=" * 80)
        log.info("Running conditional generative evaluation...")
        log.info("=" * 80)
        holdout_metrics = results.get("training", {}).get("holdout_metrics", {})
        holdout_labels = results.get("training", {}).get("holdout_labels", [])
        if holdout_metrics:
            log.info(f"Holdout metrics: {holdout_metrics}")
        if holdout_labels:
            n_samples = cfg.model.get("n_samples_per_class", 10)
            samples = model.sample_conditions(holdout_labels, n_samples_per_class=n_samples)
            log.info(
                f"Generated samples for {len(holdout_labels)} holdout classes "
                f"({n_samples} per class): {samples.shape}"
            )

    # Generation evaluation (test-set drugs)
    if cfg.mode == "train_and_eval" and eval_type == "generation":
        log.info("\n" + "=" * 80)
        log.info("Running generation evaluation...")
        log.info("=" * 80)
        if not eval_enabled:
            log.info("Generation evaluation disabled via config.")
        elif not hasattr(model, "generate_test"):
            log.warning("Model does not support generation evaluation.")
        else:
            generation_dir = output_dir / "generation"
            generation_dir.mkdir(parents=True, exist_ok=True)
            n_samples = cfg.evaluation.get("n_samples_per_class", 10)
            timesteps = cfg.evaluation.get("timesteps", 50)
            guidance_weight = cfg.evaluation.get("guidance_weight", None)
            generated = model.generate_test(
                data_path=cfg.data.data_path,
                output_dir=output_dir,
                perturbation_key=perturbation_key,
                context_key=context_key,
                train_ratio=cfg.data.get("train_ratio", 0.8),
                val_ratio=cfg.data.get("val_ratio", 0.1),
                test_ratio=cfg.data.get("test_ratio", 0.1),
                n_cells=cfg.data.get("n_cells"),
                counts_layer=cfg.data.get("counts_layer", "raw_counts"),
                seed=cfg.get("seed", 42),
                n_samples_per_class=n_samples,
                timesteps=timesteps,
                guidance_weight=guidance_weight,
            )
            gen_path = generation_dir / "generated_test.h5ad"
            generated.write_h5ad(gen_path)
            log.info(f"Saved generated samples to: {gen_path}")

    # Evaluation phase
    if cfg.mode in ["train_and_eval", "eval_only"] and eval_type == "classifier":
        log.info("\n" + "=" * 80)
        log.info("Starting evaluation...")
        log.info("=" * 80)
        if not eval_enabled:
            log.info("Evaluation disabled via config.")
        else:
            evaluator = instantiate(cfg.evaluation)

            log.info(f"Evaluator: {evaluator.__class__.__name__}")
            log.info(f"Task type: {evaluator.task_type}")

            # Evaluate on validation set
            log.info("\nEvaluating on validation set...")
            val_results = evaluator.evaluate_all(
                train_representations=representations["train"]["embeddings"],
                train_labels=representations["train"]["labels"],
                test_representations=representations["val"]["embeddings"],
                test_labels=representations["val"]["labels"],
            )
            log.info(f"Validation results: {val_results}")
            results["validation"] = val_results

            # Evaluate on test set
            log.info("\nEvaluating on test set...")
            test_results = evaluator.evaluate_all(
                train_representations=representations["train"]["embeddings"],
                train_labels=representations["train"]["labels"],
                test_representations=representations["test"]["embeddings"],
                test_labels=representations["test"]["labels"],
            )
            log.info(f"Test results: {test_results}")
            results["test"] = test_results

            # Cross-validation (optional)
            if cfg.evaluation.get("run_cv", False):
                log.info("\nRunning cross-validation...")
                cv_results = {}

                # Run CV for logistic regression
                if evaluator.lr_model is not None:
                    log.info("  Logistic Regression CV...")
                    lr_cv = evaluator.cross_validate(
                        representations=representations["train"]["embeddings"],
                        labels=representations["train"]["labels"],
                        method="logistic_regression",
                    )
                    cv_results.update(lr_cv)

                # Run CV for k-NN
                if evaluator.knn_model is not None:
                    log.info("  k-NN CV...")
                    knn_cv = evaluator.cross_validate(
                        representations=representations["train"]["embeddings"],
                        labels=representations["train"]["labels"],
                        method="knn",
                    )
                    cv_results.update(knn_cv)

                log.info(f"CV results: {cv_results}")
                results["cross_validation"] = cv_results

    log.info("\n" + "=" * 80)
    log.info("Benchmark complete!")
    log.info("=" * 80)

    return results


if __name__ == "__main__":
    main()
