import numpy as np
import anndata as ad

from ops_multi_modal.preprocessing import get_scldm_gene_embedding


def test_get_scldm_gene_embedding_prepends_mask_row() -> None:
    adata = ad.AnnData(np.zeros((1, 3), dtype=np.float32))
    adata.varm["gene_embedding"] = np.array(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32
    )

    emb = get_scldm_gene_embedding(adata, gene_emb_key="gene_embedding", mask_token_value=0.0)

    assert emb.shape == (4, 2)
    assert np.allclose(emb[0], 0.0)
    assert np.allclose(emb[1:], adata.varm["gene_embedding"])
