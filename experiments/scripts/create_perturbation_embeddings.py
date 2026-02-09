"""Create ESM2 perturbation embeddings for SCLDM class conditioning."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
from omegaconf import OmegaConf
import torch

from ops_multi_modal.preprocessing.gene_emb import (
    get_perturbation_esm_embeddings,
    prepare_scldm_class_embedding_payload,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create ESM2 perturbation embeddings for SCLDM conditioning."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "experiments/configs/data/transcriptomics/cellxstate.yaml"
        ),
        help="Path to a data config with data_path and perturbation_key.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/perturbation_embeddings"
        ),
        help="Directory to write perturbation embedding payload.",
    )
    parser.add_argument(
        "--species",
        type=str,
        default="homo_sapiens",
        help="Ensembl species name for symbol lookup (e.g., homo_sapiens).",
    )
    parser.add_argument(
        "--perturbation-key",
        type=str,
        default=None,
        help="Override perturbation_key from config.",
    )
    parser.add_argument(
        "--exclude-label",
        type=str,
        default="Nontargeting",
        help="Label to exclude from embeddings (set empty to disable).",
    )
    parser.add_argument(
        "--null-value",
        type=str,
        default=None,
        help="Label value to treat as null.",
    )
    parser.add_argument(
        "--esm-model-name",
        type=str,
        default="esm2_t36_3B_UR50D",
        help="HuggingFace ESM2 model name.",
    )
    parser.add_argument("--toks-per-batch", type=int, default=4096)
    parser.add_argument("--trunc-len", type=int, default=1022)
    parser.add_argument(
        "--no-truncation",
        action="store_true",
        help="Disable sequence truncation.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory for HuggingFace model weights.",
    )
    parser.add_argument(
        "--missing-embedding",
        type=float,
        default=0.0,
        help="Fill value for missing embeddings.",
    )
    parser.add_argument(
        "--no-cfg-row",
        action="store_true",
        help="Do not append CFG null embedding row.",
    )
    parser.add_argument(
        "--cfg-row-value",
        type=float,
        default=0.0,
        help="Value used for CFG row (if included).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="ESM2",
        help="Filename prefix for output payload.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.info(
        "CUDA available: %s (device_count=%s).",
        torch.cuda.is_available(),
        torch.cuda.device_count(),
    )
    if torch.cuda.is_available():
        logging.info("CUDA device: %s", torch.cuda.get_device_name(0))
    cfg = OmegaConf.load(args.config)
    data_path = cfg.get("data_path")
    perturbation_key = args.perturbation_key or cfg.get("perturbation_key")
    if not data_path:
        raise ValueError(f"Missing data_path in config: {args.config}")
    if not perturbation_key:
        raise ValueError(f"Missing perturbation_key in config: {args.config}")

    logging.info("Loading AnnData from %s", data_path)
    adata = ad.read_h5ad(data_path)
    if perturbation_key not in adata.obs:
        raise KeyError(
            f"Perturbation key '{perturbation_key}' not found in adata.obs"
        )
    if not adata.obs[perturbation_key].dtype.name.startswith("category"):
        adata.obs[perturbation_key] = adata.obs[perturbation_key].astype("category")
    labels = [str(label) for label in adata.obs[perturbation_key].cat.categories]
    if args.exclude_label:
        labels = [label for label in labels if label != args.exclude_label]
        logging.info("Excluded label: %s", args.exclude_label)
    logging.info(
        "Found %s unique perturbation labels for key '%s'.",
        len(labels),
        perturbation_key,
    )

    logging.info("Computing ESM2 embeddings (species=%s).", args.species)
    label_embeddings, metadata, label_to_ensembl = get_perturbation_esm_embeddings(
        labels=labels,
        species=args.species,
        null_value=args.null_value,
        esm_model_name=args.esm_model_name,
        toks_per_batch=args.toks_per_batch,
        trunc_len=args.trunc_len,
        truncation=not args.no_truncation,
        use_cuda=not args.cpu,
        cache_dir=args.cache_dir,
    )

    include_cfg_row = not args.no_cfg_row
    payload, n_embed = prepare_scldm_class_embedding_payload(
        labels=labels,
        label_embeddings=label_embeddings,
        perturbation_key=perturbation_key,
        missing_embedding=args.missing_embedding,
        include_cfg_row=include_cfg_row,
        cfg_row_value=args.cfg_row_value,
        metadata=metadata,
        label_to_ensembl=label_to_ensembl,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.output_prefix}_{n_embed}.pt"
    logging.info("Saving payload to %s", output_path)
    torch.save(payload, output_path)
    logging.info("Saved perturbation embeddings.")


if __name__ == "__main__":
    main()
