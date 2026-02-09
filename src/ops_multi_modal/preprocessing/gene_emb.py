"""ESM-based gene embedding utilities."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

try:
    import requests  # type: ignore[import-untyped]
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, EsmModel
except ImportError as exc:  # pragma: no cover - exercised in environments without deps
    requests = None
    torch = None
    DataLoader = None
    AutoTokenizer = None
    EsmModel = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

logger = logging.getLogger(__name__)

__all__ = [
    "fetch_ensembl_gene_id_from_symbol",
    "get_esm_embedding_from_var_names",
    "get_perturbation_esm_embeddings",
    "get_scldm_gene_embedding",
    "prepare_scldm_class_embedding_payload",
]


def _ensure_dependencies() -> None:
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "To use ESM gene embeddings, install the extra dependencies. "
            "For example: `pip install transformers torch requests`."
        ) from _IMPORT_ERROR


def fetch_canonical_transcript_info(ensembl_gene_id: str) -> dict[str, str] | None:
    _ensure_dependencies()
    server = "https://rest.ensembl.org"
    ext = f"/lookup/id/{ensembl_gene_id}?expand=1"
    headers = {"Content-Type": "application/json"}

    response = requests.get(server + ext, headers=headers, timeout=30)
    if not response.ok:
        response.raise_for_status()

    gene_data = response.json()
    transcripts = gene_data.get("Transcript", [])

    canonical_transcript_info = None
    for transcript in transcripts:
        if transcript.get("is_canonical"):
            canonical_transcript_info = {
                "transcript_id": transcript["id"],
                "display_name": transcript.get("display_name", "Unknown Protein"),
                "biotype": transcript.get("biotype", "Unknown Biotype"),
            }
            break

    return canonical_transcript_info


def fetch_protein_sequence(ensembl_transcript_id: str | None) -> str:
    _ensure_dependencies()
    if ensembl_transcript_id is None:
        return ""
    server = "https://rest.ensembl.org"
    ext = f"/sequence/id/{ensembl_transcript_id}?type=protein"
    headers = {"Content-Type": "application/json"}

    response = requests.get(server + ext, headers=headers, timeout=30)
    if not response.ok:
        response.raise_for_status()

    protein_data = response.json()
    return protein_data.get("seq", "")


def fetch_ensembl_gene_id_from_symbol(
    symbol: str,
    species: str = "homo_sapiens",
    timeout: tuple[float, float] = (5.0, 30.0),
    max_retries: int = 3,
) -> str | None:
    """Resolve a gene symbol to an Ensembl gene ID for a species."""
    _ensure_dependencies()
    symbol = symbol.strip()
    if not symbol:
        return None
    server = "https://rest.ensembl.org"
    ext = f"/xrefs/symbol/{species}/{symbol}"
    headers = {"Content-Type": "application/json"}
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(server + ext, headers=headers, timeout=timeout)
            if not response.ok:
                response.raise_for_status()
            payload = response.json()
            break
        except requests.exceptions.RequestException as exc:
            last_error = exc
            logger.warning(
                "Ensembl lookup failed for %s (attempt %s/%s): %s",
                symbol,
                attempt,
                max_retries,
                exc,
            )
            if attempt == max_retries:
                return None
    else:
        if last_error is not None:
            logger.warning("Ensembl lookup failed for %s: %s", symbol, last_error)
        return None
    if not isinstance(payload, list):
        return None
    for entry in payload:
        if entry.get("type") == "gene" and isinstance(entry.get("id"), str):
            return entry["id"]
    for entry in payload:
        if isinstance(entry.get("id"), str):
            return entry["id"]
    return None


def fetch_ensembl_gene_ids_from_symbols(
    symbols: list[str],
    species: str = "homo_sapiens",
    timeout: tuple[float, float] = (5.0, 30.0),
    max_retries: int = 3,
) -> dict[str, str | None]:
    """Resolve multiple gene symbols to Ensembl gene IDs via batch REST call."""
    _ensure_dependencies()
    if not symbols:
        return {}
    server = "https://rest.ensembl.org"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    payload = {"symbols": symbols}
    endpoint = f"/lookup/symbol/{species}"
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                server + endpoint, headers=headers, json=payload, timeout=timeout
            )
            if not response.ok:
                response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Unexpected Ensembl response for batch lookup.")
            result: dict[str, str | None] = {
                symbol: (entry.get("id") if entry else None)
                for symbol, entry in data.items()
            }
            for symbol in symbols:
                result.setdefault(symbol, None)
            return result
        except requests.exceptions.RequestException as exc:
            last_error = exc
            logger.warning(
                "Batch Ensembl lookup failed (attempt %s/%s): %s",
                attempt,
                max_retries,
                exc,
            )
            if attempt == max_retries:
                break
    if last_error is not None:
        logger.warning("Batch Ensembl lookup failed: %s", last_error)
    return dict.fromkeys(symbols, None)


@dataclass
class GeneInfo:
    gene_id: str

    def __post_init__(self) -> None:
        self._is_protein_coding: bool = False
        self.transcript_id: str | None = None
        self.display_name: str | None = None
        self.canonical_transcript_info = fetch_canonical_transcript_info(self.gene_id)
        if self.canonical_transcript_info:
            self.transcript_id = self.canonical_transcript_info["transcript_id"]
            self.display_name = self.canonical_transcript_info["display_name"]
            self._is_protein_coding = (
                self.canonical_transcript_info["biotype"] == "protein_coding"
            )

    @property
    def is_protein_coding(self) -> bool:
        return self._is_protein_coding

    @cached_property
    def protein_sequence(self) -> str | None:
        if self.is_protein_coding:
            return fetch_protein_sequence(self.transcript_id)
        return None

    @property
    def seq_len(self) -> int | None:
        if self.protein_sequence:
            return len(self.protein_sequence)
        return None


def prot_sequence_from_ensembl(ensembl_gene_id: list[str]) -> pd.DataFrame:
    _ensure_dependencies()
    results: dict[str, str | None] = {}
    columns = [
        "gene_id",
        "transcript_id",
        "display_name",
        "is_protein_coding",
        "seq_len",
        "protein_sequence",
    ]
    df = pd.DataFrame(columns=columns)
    for gene_id in ensembl_gene_id:
        gene_info = GeneInfo(gene_id)
        results[gene_id] = gene_info.protein_sequence
        data = [
            [
                gene_id,
                gene_info.transcript_id,
                gene_info.display_name,
                gene_info.is_protein_coding,
                gene_info.seq_len,
                gene_info.protein_sequence,
            ]
        ]
        df_iter = pd.DataFrame(data, columns=columns)
        df = pd.concat([df, df_iter], ignore_index=True)

    missing_ids = [gene_id for gene_id, seq in results.items() if seq in (None, "")]
    if missing_ids:
        logger.info("Missing sequence for ids: %s", sorted(set(missing_ids)))
    return df


class BatchedDataset:
    """Modified batched dataset from fair-esm."""

    def __init__(self, sequence_labels: Iterable[str], sequence_strs: Iterable[str]):
        self.sequence_labels = list(sequence_labels)
        self.sequence_strs = list(sequence_strs)

    def __len__(self) -> int:
        return len(self.sequence_labels)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.sequence_labels[idx], self.sequence_strs[idx]

    def get_batch_indices(
        self, toks_per_batch: int, extra_toks_per_seq: int = 0
    ) -> list[list[int]]:
        sizes = [(len(s), i) for i, s in enumerate(self.sequence_strs)]
        sizes.sort()
        batches: list[list[int]] = []
        buf: list[int] = []
        max_len = 0

        def _flush_current_buf() -> None:
            nonlocal max_len, buf
            if len(buf) == 0:
                return
            batches.append(buf)
            buf = []
            max_len = 0

        for sz, i in sizes:
            sz += extra_toks_per_seq
            if max(sz, max_len) * (len(buf) + 1) > toks_per_batch:
                _flush_current_buf()
            max_len = max(max_len, sz)
            buf.append(i)

        _flush_current_buf()
        return batches


def create_dataloader(
    prot_names: list[str],
    sequences: list[str],
    toks_per_batch: int,
    collate_fn: Callable[..., Any],
) -> DataLoader:
    _ensure_dependencies()
    dataset = BatchedDataset(prot_names, sequences)
    batches = dataset.get_batch_indices(toks_per_batch, extra_toks_per_seq=1)
    data_loader = DataLoader(
        dataset,
        collate_fn=collate_fn,
        batch_sampler=batches,
    )
    return data_loader


def _get_esm_collate_fn(
    tokenizer: Callable[..., Any],
    max_length: int | None,
    truncation: bool,
    return_tensors: str,
) -> Callable[[list[tuple[str, str]]], tuple[dict[str, Any], dict[str, Any]]]:
    def collate_fn(batch: list[tuple[str, str]]):
        gene_id, seq = zip(*batch, strict=False)
        metadata = {"gene_id": gene_id, "protein_sequence": seq}
        token = tokenizer(
            seq,
            padding=True,
            max_length=max_length,
            truncation=truncation,
            return_tensors=return_tensors,
        )
        return metadata, token

    return collate_fn


def get_model_and_tokenizer(
    model_name: str,
    use_cuda: bool,
    cache_dir: None | str,
) -> tuple[EsmModel, AutoTokenizer]:
    _ensure_dependencies()
    model_path = os.path.join("facebook", model_name)
    model = EsmModel.from_pretrained(
        model_path, cache_dir=cache_dir, add_pooling_layer=False
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir)
    if use_cuda:
        model = model.cuda()
    logger.info(
        "Loaded ESM model %s on device %s (cuda_available=%s).",
        model_name,
        next(model.parameters()).device,
        torch.cuda.is_available(),
    )
    model.requires_grad_(False)
    return model, tokenizer


def protein_features_from_genes(
    genes: list[str],
    esm_model_name: str = "esm2_t36_3B_UR50D",
    toks_per_batch: int = 4096,
    trunc_len: int | None = 1022,
    truncation: bool = True,
    use_cuda: bool = True,
    cache_dir: None | str = None,
) -> tuple[dict[str, torch.Tensor], pd.DataFrame]:
    """Compute gene embeddings using ESM2."""
    _ensure_dependencies()
    if os.getenv("HF_HOME") is None and cache_dir is None:
        logger.warning(
            "HF_HOME environment variable is not set and `cache_dir` is None. "
            "Cache will be stored in the current directory."
        )
    metadata = prot_sequence_from_ensembl(genes)
    to_emb = metadata[metadata.protein_sequence.notnull()]
    use_cuda = use_cuda and torch.cuda.is_available()
    esm, tokenizer = get_model_and_tokenizer(esm_model_name, use_cuda, cache_dir)
    data_loader = create_dataloader(
        prot_names=to_emb["gene_id"].to_list(),
        sequences=to_emb["protein_sequence"].to_list(),
        toks_per_batch=toks_per_batch,
        collate_fn=_get_esm_collate_fn(
            tokenizer,
            max_length=trunc_len,
            truncation=truncation,
            return_tensors="pt",
        ),
    )
    total_batches = len(data_loader)
    logger.info("Embedding %s proteins across %s batches.", len(to_emb), total_batches)
    results: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for batch_idx, (batch_metadata, batch) in enumerate(data_loader, start=1):
            if use_cuda:
                batch = {k: v.cuda() for k, v in batch.items()}
            batch_results = esm(**batch).last_hidden_state
            for i, name in enumerate(batch_metadata["gene_id"]):
                if trunc_len is None:
                    effective_trunc_len = len(batch_metadata["protein_sequence"][i])
                else:
                    effective_trunc_len = min(
                        trunc_len, len(batch_metadata["protein_sequence"][i])
                    )
                emb = batch_results[i, 1 : effective_trunc_len + 1].mean(0).clone()
                results[name] = emb
            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total_batches:
                logger.info("Finished batch %s/%s.", batch_idx, total_batches)
    return results, metadata


def _normalize_gene_id(value: Any, null_value: str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    value_str = str(value).strip()
    if not value_str or value_str == "nan":
        return None
    if null_value is not None and value_str == null_value:
        return None
    return value_str


def _normalize_label(value: Any, null_value: str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    value_str = str(value).strip()
    if not value_str or value_str == "nan":
        return None
    if null_value is not None and value_str == null_value:
        return None
    return value_str


def _resolve_symbols_to_ensembl(
    labels: list[str],
    species: str,
    null_value: str | None,
) -> dict[str, str | None]:
    mapping: dict[str, str | None] = {}
    total = len(labels)
    batch_size = 100
    normalized_labels: list[str | None] = [
        _normalize_label(label, null_value) for label in labels
    ]
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_labels = normalized_labels[start:end]
        batch_symbols = [label for label in batch_labels if label]
        batch_result = fetch_ensembl_gene_ids_from_symbols(
            batch_symbols, species=species
        )
        for idx, original in enumerate(labels[start:end]):
            normalized = batch_labels[idx]
            if normalized is None:
                mapping[original] = None
            else:
                mapping[original] = batch_result.get(normalized)
        logger.info(
            "Resolved %s/%s labels to Ensembl IDs (batch %s-%s).",
            end,
            total,
            start + 1,
            end,
        )
    return mapping


def _build_embedding_matrix(
    embeddings: dict[str, torch.Tensor],
    ensembl_ids: list[str | None],
    fill_value: float,
) -> np.ndarray:
    if not embeddings:
        raise ValueError("No embeddings were computed; check gene IDs and sequences.")
    first_emb = next(iter(embeddings.values()))
    n_embed = int(first_emb.shape[-1])
    matrix = np.full((len(ensembl_ids), n_embed), fill_value, dtype=np.float32)
    for idx, ensembl_id in enumerate(ensembl_ids):
        if ensembl_id is None:
            continue
        emb = embeddings.get(ensembl_id)
        if emb is None:
            continue
        matrix[idx] = emb.detach().cpu().numpy().astype(np.float32)
    return matrix


def get_esm_embedding_from_var_names(
    adata: ad.AnnData,
    gene_emb_key: str = "gene_embedding",
    ensembl_key: str = "ensembl_id",
    null_value: str | None = None,
    copy: bool = False,
    esm_model_name: str = "esm2_t36_3B_UR50D",
    toks_per_batch: int = 4096,
    trunc_len: int | None = 1022,
    truncation: bool = True,
    use_cuda: bool = True,
    cache_dir: str | None = None,
    missing_embedding: float | None = 0.0,
) -> ad.AnnData | None:
    r"""Create gene embeddings from `adata.var_names` using ESM2.

    Embeddings are stored in `adata.varm[gene_emb_key]` aligned to `adata.var_names`.
    Protein sequence metadata is stored in `adata.uns[gene_emb_key + \"_metadata\"]`.
    """
    _ensure_dependencies()
    if copy:
        adata = adata.copy()

    if ensembl_key not in adata.var:
        raise ValueError(
            f"`adata.var` must contain '{ensembl_key}' for Ensembl mapping."
        )

    ensembl_ids = [
        _normalize_gene_id(value, null_value)
        for value in adata.var[ensembl_key].tolist()
    ]
    unique_ids = list(dict.fromkeys([gid for gid in ensembl_ids if gid is not None]))
    results, metadata = protein_features_from_genes(
        genes=unique_ids,
        esm_model_name=esm_model_name,
        toks_per_batch=toks_per_batch,
        trunc_len=trunc_len,
        truncation=truncation,
        use_cuda=use_cuda,
        cache_dir=cache_dir,
    )

    fill_value = np.nan if missing_embedding is None else float(missing_embedding)
    adata.varm[gene_emb_key] = _build_embedding_matrix(
        results, ensembl_ids, fill_value=fill_value
    )

    metadata_indexed = metadata.set_index("gene_id", drop=False)
    transcript_ids = []
    display_names = []
    is_protein_coding = []
    seq_len = []
    missing_mask = []
    for ensembl_id in ensembl_ids:
        if ensembl_id is None or ensembl_id not in metadata_indexed.index:
            transcript_ids.append(None)
            display_names.append(None)
            is_protein_coding.append(False)
            seq_len.append(None)
            missing_mask.append(True)
            continue
        row = metadata_indexed.loc[ensembl_id]
        transcript_ids.append(row["transcript_id"])
        display_names.append(row["display_name"])
        is_protein_coding.append(bool(row["is_protein_coding"]))
        seq_len.append(row["seq_len"])
        missing_mask.append(row["protein_sequence"] in (None, ""))

    adata.var[f"{gene_emb_key}_transcript_id"] = transcript_ids
    adata.var[f"{gene_emb_key}_display_name"] = display_names
    adata.var[f"{gene_emb_key}_is_protein_coding"] = is_protein_coding
    adata.var[f"{gene_emb_key}_seq_len"] = seq_len
    adata.var[f"{gene_emb_key}_missing"] = missing_mask
    adata.uns[f"{gene_emb_key}_metadata"] = metadata

    if copy:
        return adata
    return None


def get_perturbation_esm_embeddings(
    labels: list[str],
    species: str,
    null_value: str | None = None,
    esm_model_name: str = "esm2_t36_3B_UR50D",
    toks_per_batch: int = 4096,
    trunc_len: int | None = 1022,
    truncation: bool = True,
    use_cuda: bool = True,
    cache_dir: str | None = None,
) -> tuple[dict[str, torch.Tensor | None], pd.DataFrame, dict[str, str | None]]:
    """Compute ESM2 embeddings for perturbation labels interpreted as gene symbols."""
    _ensure_dependencies()
    label_to_ensembl = _resolve_symbols_to_ensembl(
        labels=labels, species=species, null_value=null_value
    )
    unique_ensembl = sorted(
        {gene_id for gene_id in label_to_ensembl.values() if gene_id}
    )
    missing_count = sum(1 for gene_id in label_to_ensembl.values() if not gene_id)
    logger.info(
        "Resolved %s labels to %s unique Ensembl IDs (%s missing).",
        len(labels),
        len(unique_ensembl),
        missing_count,
    )
    results, metadata = protein_features_from_genes(
        genes=unique_ensembl,
        esm_model_name=esm_model_name,
        toks_per_batch=toks_per_batch,
        trunc_len=trunc_len,
        truncation=truncation,
        use_cuda=use_cuda,
        cache_dir=cache_dir,
    )
    metadata_indexed = metadata.set_index("gene_id", drop=False)
    rows = []
    label_embeddings: dict[str, torch.Tensor | None] = {}
    for label in labels:
        ensembl_id = label_to_ensembl.get(label)
        embedding = results.get(ensembl_id) if ensembl_id else None
        label_embeddings[label] = embedding
        if ensembl_id and ensembl_id in metadata_indexed.index:
            row = metadata_indexed.loc[ensembl_id]
            rows.append(
                {
                    "label": label,
                    "gene_id": ensembl_id,
                    "transcript_id": row["transcript_id"],
                    "display_name": row["display_name"],
                    "is_protein_coding": bool(row["is_protein_coding"]),
                    "seq_len": row["seq_len"],
                    "protein_sequence": row["protein_sequence"],
                }
            )
        else:
            rows.append(
                {
                    "label": label,
                    "gene_id": ensembl_id,
                    "transcript_id": None,
                    "display_name": None,
                    "is_protein_coding": False,
                    "seq_len": None,
                    "protein_sequence": None,
                }
            )
    return label_embeddings, pd.DataFrame(rows), label_to_ensembl


def prepare_scldm_class_embedding_payload(
    labels: list[str],
    label_embeddings: dict[str, torch.Tensor | None],
    perturbation_key: str,
    missing_embedding: float = 0.0,
    include_cfg_row: bool = True,
    cfg_row_value: float = 0.0,
    metadata: pd.DataFrame | None = None,
    label_to_ensembl: dict[str, str | None] | None = None,
) -> tuple[dict[str, Any], int]:
    """Create payload compatible with SCLDM pretrained class embedding loader."""
    _ensure_dependencies()
    first_emb = next(
        (emb for emb in label_embeddings.values() if emb is not None),
        None,
    )
    if first_emb is None:
        raise ValueError("No valid embeddings were computed for perturbation labels.")
    n_embed = int(first_emb.shape[-1])
    n_rows = len(labels) + (1 if include_cfg_row else 0)
    weight = torch.full(
        (n_rows, n_embed),
        float(missing_embedding),
        dtype=first_emb.dtype,
    )
    for idx, label in enumerate(labels):
        emb = label_embeddings.get(label)
        if emb is not None:
            weight[idx] = emb
    if include_cfg_row:
        weight[-1] = float(cfg_row_value)
    payload: dict[str, Any] = {
        "labels": {perturbation_key: [str(label) for label in labels]},
        "state_dict": {f"class_embeddings.{perturbation_key}.weight": weight},
    }
    if metadata is not None:
        payload["metadata"] = metadata
    if label_to_ensembl is not None:
        payload["label_to_ensembl"] = label_to_ensembl
    return payload, n_embed


def get_scldm_gene_embedding(
    adata: ad.AnnData,
    gene_emb_key: str = "gene_embedding",
    mask_token_value: float = 0.0,
) -> np.ndarray:
    """Return SCLDM-compatible embedding matrix with mask row prepended."""
    if gene_emb_key not in adata.varm:
        raise KeyError(f"`adata.varm['{gene_emb_key}']` was not found.")
    embeddings = np.asarray(adata.varm[gene_emb_key])
    if embeddings.ndim != 2:
        raise ValueError("Gene embeddings must be a 2D array.")
    mask_row = np.full(
        (1, embeddings.shape[1]), mask_token_value, dtype=embeddings.dtype
    )
    return np.vstack([mask_row, embeddings])
