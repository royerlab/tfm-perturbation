"""Fetch gene-by-score tables from the EBI Perturbation Catalogue API.

Produces:
- CRISPR: wide gene-by-score table (genes x datasets)
- MAVE: long-form variant-level table
- Perturb-seq: long-form DE table (perturbed_gene -> affected_gene)
- Metadata sidecar: full dataset metadata for all modalities

All tables include ``dataset_id`` for joining to the metadata sidecar.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://perturbation-catalogue-be-328296435987.europe-west2.run.app"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


class PerturbationCatalogueClient:
    """Thin client for the EBI Perturbation Catalogue REST API.

    Parameters
    ----------
    base_url
        API root URL.
    max_retries
        Number of retries per request on failure.
    request_delay
        Seconds to sleep between successive requests.
    timeout
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str = BASE_URL,
        max_retries: int = 3,
        request_delay: float = 0.2,
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url
        self.session = requests.Session()
        self.max_retries = max_retries
        self.request_delay = request_delay
        self.timeout = timeout

    def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET with retries and exponential backoff."""
        url = f"{self.base_url}{endpoint}"
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()
                time.sleep(self.request_delay)
                return resp.json()  # type: ignore[no-any-return]
            except (requests.RequestException, ValueError) as exc:
                wait = 2 ** (attempt + 1)
                logger.warning(
                    "Attempt %d/%d failed for %s: %s. Retrying in %ds",
                    attempt + 1,
                    self.max_retries,
                    endpoint,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise RuntimeError(
            f"Failed after {self.max_retries} retries: {endpoint} params={params}"
        )

    def get_total_datasets(self, modality: str, cell_line: str | None) -> int:
        """Return total dataset count for *modality* (optionally filtered)."""
        params: dict[str, Any] = {
            "dataset_limit": 1,
            "rows_per_dataset_limit": 0,
        }
        if cell_line:
            params["dataset_cell_lines"] = cell_line
        data = self._get(f"/v1/{modality}/search", params)
        return int(data["total_datasets_count"])

    def fetch_dataset(
        self,
        modality: str,
        dataset_offset: int,
        cell_line: str | None = None,
        rows_limit: int = 20000,
    ) -> dict[str, Any] | None:
        """Fetch a single dataset at *dataset_offset* with up to *rows_limit* rows."""
        params: dict[str, Any] = {
            "dataset_limit": 1,
            "dataset_offset": dataset_offset,
            "rows_per_dataset_limit": rows_limit,
        }
        if cell_line:
            params["dataset_cell_lines"] = cell_line
        data = self._get(f"/v1/{modality}/search", params)
        datasets = data.get("datasets", [])
        return datasets[0] if datasets else None


# ---------------------------------------------------------------------------
# Record extraction helpers
# ---------------------------------------------------------------------------


def _extract_crispr_records(
    ds: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract gene-level records from a CRISPR screen dataset."""
    meta = ds["dataset"]
    dataset_id = meta["dataset_id"]
    cell_lines = ", ".join(meta.get("dataset_cell_lines") or [])
    score_interp = meta.get("dataset_score_interpretation", "")

    records: list[dict[str, Any]] = []
    score_name = ""
    for row in ds.get("results", []):
        score_name = row["effect"]["score_name"]
        records.append(
            {
                "gene_symbol": row["perturbation"]["gene_name"],
                "dataset_id": dataset_id,
                "cell_line": cell_lines,
                "score_name": score_name,
                "score_value": row["effect"]["score_value"],
                "significant": row["effect"].get("significant"),
                "significance_criteria": row["effect"].get(
                    "significance_criteria"
                ),
            }
        )

    # Build dataset-level metadata row
    ds_meta = _flatten_dataset_metadata(meta, score_name, score_interp)
    return records, ds_meta


def _extract_mave_records(
    ds: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract variant-level records from a MAVE dataset."""
    meta = ds["dataset"]
    dataset_id = meta["dataset_id"]
    cell_lines = ", ".join(meta.get("dataset_cell_lines") or [])
    score_interp = meta.get("dataset_score_interpretation", "")

    records: list[dict[str, Any]] = []
    score_name = ""
    for row in ds.get("results", []):
        score_name = row["effect"]["score_name"]
        records.append(
            {
                "gene_symbol": row["perturbation"]["gene_name"],
                "variant_name": row["perturbation"].get("name", ""),
                "position": row["perturbation"].get("position"),
                "aa_wt": row["perturbation"].get("aa_wt", ""),
                "aa_change": row["perturbation"].get("aa_change", ""),
                "dataset_id": dataset_id,
                "cell_line": cell_lines,
                "score_name": score_name,
                "score_value": row["effect"]["score_value"],
                "significant": row["effect"].get("significant"),
                "significance_criteria": row["effect"].get(
                    "significance_criteria"
                ),
            }
        )

    ds_meta = _flatten_dataset_metadata(meta, score_name, score_interp)
    return records, ds_meta


def _extract_perturb_seq_records(
    ds: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract DE-pair records from a perturb-seq dataset."""
    meta = ds["dataset"]
    dataset_id = meta["dataset_id"]
    cell_lines = ", ".join(meta.get("dataset_cell_lines") or [])
    score_interp = meta.get("dataset_score_interpretation", "")

    records: list[dict[str, Any]] = []
    score_name = ""
    for row in ds.get("results", []):
        effect = row["effect"]
        score_name = effect.get("score_name", "")
        records.append(
            {
                "perturbed_gene": row["perturbation"]["gene_name"],
                "effect_gene": effect.get("gene_name", ""),
                "log2fc": effect.get("log2fc"),
                "padj": effect.get("padj"),
                "score_name": score_name,
                "score_value": effect.get("score_value"),
                "cell_type": effect.get("cell_type", ""),
                "direction": effect.get("direction", ""),
                "dataset_id": dataset_id,
                "cell_line": cell_lines,
            }
        )

    ds_meta = _flatten_dataset_metadata(meta, score_name, score_interp)
    return records, ds_meta


def _flatten_dataset_metadata(
    meta: dict[str, Any],
    score_name: str,
    score_interpretation: str,
) -> dict[str, Any]:
    """Flatten all dataset metadata fields into a single dict row.

    List-valued fields are joined with ``" | "``.
    """
    row: dict[str, Any] = {"score_name": score_name}
    if score_interpretation:
        row["score_interpretation"] = score_interpretation

    for key, val in meta.items():
        if isinstance(val, list):
            row[key] = " | ".join(str(v) for v in val) if val else ""
        else:
            row[key] = val
    return row


# ---------------------------------------------------------------------------
# Fetching orchestration
# ---------------------------------------------------------------------------

_EXTRACTORS = {
    "crispr-screen": _extract_crispr_records,
    "mave": _extract_mave_records,
    "perturb-seq": _extract_perturb_seq_records,
}


def fetch_modality(
    client: PerturbationCatalogueClient,
    modality: str,
    cell_line: str | None,
    checkpoint_dir: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch all records for *modality*, return (records_df, metadata_df).

    Parameters
    ----------
    client
        API client instance.
    modality
        One of ``crispr-screen``, ``mave``, ``perturb-seq``.
    cell_line
        Optional cell-line filter (lowercase with hyphens, e.g. ``a-549``).
    checkpoint_dir
        If set, per-dataset checkpoints are saved/loaded here.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(records, dataset_metadata)`` DataFrames.
    """
    extract_fn = _EXTRACTORS[modality]
    total = client.get_total_datasets(modality, cell_line)
    logger.info("Modality %s: %d datasets to fetch", modality, total)

    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    all_meta: list[dict[str, Any]] = []

    for offset in range(total):
        ckpt_path = (
            checkpoint_dir / f"{modality}_{offset}.json"
            if checkpoint_dir
            else None
        )

        # Resume from checkpoint if available
        if ckpt_path and ckpt_path.exists():
            with open(ckpt_path) as fh:
                ckpt = json.load(fh)
            all_records.extend(ckpt["records"])
            all_meta.append(ckpt["meta"])
            continue

        ds = client.fetch_dataset(modality, offset, cell_line)
        if ds is None:
            logger.warning("No dataset at offset %d, skipping", offset)
            continue

        records, ds_meta = extract_fn(ds)
        all_records.extend(records)
        all_meta.append(ds_meta)

        # Save checkpoint
        if ckpt_path:
            with open(ckpt_path, "w") as fh:
                json.dump({"records": records, "meta": ds_meta}, fh)

        if (offset + 1) % 50 == 0 or offset + 1 == total:
            logger.info(
                "  [%s] %d / %d datasets fetched (%d records so far)",
                modality,
                offset + 1,
                total,
                len(all_records),
            )

    records_df = pd.DataFrame(all_records)
    meta_df = pd.DataFrame(all_meta)
    return records_df, meta_df


# ---------------------------------------------------------------------------
# Pivot & Ensembl mapping
# ---------------------------------------------------------------------------


def pivot_crispr_to_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot CRISPR long-form records to a gene (rows) x dataset-score (cols) table."""
    if long_df.empty:
        return long_df

    long_df["column_key"] = long_df["dataset_id"] + ":" + long_df["score_name"]
    wide = long_df.pivot_table(
        index="gene_symbol",
        columns="column_key",
        values="score_value",
        aggfunc="first",
    )
    wide.columns.name = None
    return wide


def map_ensembl_ids(symbols: list[str]) -> dict[str, str]:
    """Map human gene symbols to Ensembl gene IDs via mygene.info REST API.

    Parameters
    ----------
    symbols
        List of HGNC gene symbols.

    Returns
    -------
    dict[str, str]
        Mapping from symbol to Ensembl gene ID (empty string if not found).
    """
    mapping: dict[str, str] = {}
    batch_size = 1000
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        try:
            resp = requests.post(
                "https://mygene.info/v3/query",
                data={
                    "q": "\n".join(batch),
                    "scopes": "symbol",
                    "fields": "ensembl.gene",
                    "species": "human",
                },
                timeout=60,
            )
            resp.raise_for_status()
            for hit in resp.json():
                query = hit.get("query", "")
                ens = hit.get("ensembl", {})
                if isinstance(ens, list):
                    ens = ens[0] if ens else {}
                mapping[query] = ens.get("gene", "") if isinstance(ens, dict) else ""
        except Exception:
            logger.warning(
                "Ensembl mapping failed for batch %d-%d, skipping",
                i,
                i + len(batch),
            )
            for sym in batch:
                mapping.setdefault(sym, "")
    return mapping


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch gene-by-score tables from the EBI Perturbation Catalogue."
    )
    parser.add_argument(
        "--modality",
        choices=["crispr-screen", "mave", "perturb-seq", "all"],
        default="crispr-screen",
        help="Data modality to fetch (default: crispr-screen).",
    )
    parser.add_argument(
        "--cell-line",
        type=str,
        default=None,
        help="Filter by cell line (lowercase with hyphens, e.g. a-549).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for the main table (.parquet or .csv).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for per-dataset checkpoints (enables resume).",
    )
    parser.add_argument(
        "--no-ensembl",
        action="store_true",
        help="Skip Ensembl ID mapping.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.2,
        help="Seconds between API requests (default: 0.2).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries per request (default: 3).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP request timeout in seconds (default: 120).",
    )
    return parser.parse_args()


def _save(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame as parquet or CSV based on file extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path)
    else:
        df.to_csv(path)
    logger.info("Saved %s (%s)", path, "x".join(str(d) for d in df.shape))


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    client = PerturbationCatalogueClient(
        max_retries=args.max_retries,
        request_delay=args.request_delay,
        timeout=args.timeout,
    )

    modalities = (
        ["crispr-screen", "mave", "perturb-seq"]
        if args.modality == "all"
        else [args.modality]
    )

    output = Path(args.output)
    stem = output.stem
    suffix = output.suffix or ".parquet"
    out_dir = output.parent

    all_meta: list[pd.DataFrame] = []

    for mod in modalities:
        logger.info("=== Fetching %s ===", mod)
        try:
            records_df, meta_df = fetch_modality(
                client, mod, args.cell_line, args.checkpoint_dir
            )
        except Exception:
            logger.exception("Failed to fetch %s, skipping", mod)
            continue
        all_meta.append(meta_df)

        if records_df.empty:
            logger.warning("No records for %s, skipping output", mod)
            continue

        if mod == "crispr-screen":
            wide = pivot_crispr_to_wide(records_df)
            if not args.no_ensembl:
                logger.info(
                    "Mapping %d gene symbols to Ensembl IDs...", len(wide)
                )
                ens_map = map_ensembl_ids(wide.index.tolist())
                wide.insert(
                    0,
                    "ensembl_id",
                    wide.index.map(lambda s: ens_map.get(s, "")),
                )
            _save(wide, output)

        elif mod == "mave":
            mave_path = out_dir / f"{stem}_mave_variants{suffix}"
            _save(records_df, mave_path)

        elif mod == "perturb-seq":
            ps_path = out_dir / f"{stem}_perturb_seq{suffix}"
            _save(records_df, ps_path)

        # Save metadata incrementally after each modality
        combined_meta = pd.concat(all_meta, ignore_index=True)
        meta_path = out_dir / f"{stem}_metadata{suffix}"
        _save(combined_meta, meta_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
