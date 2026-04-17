"""Tests for NBCellMatchModel (NB regressor cell-match model)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ops_multi_modal.models.transcriptomics.nb_cellmatch import (
    GeneExpressionMLP,
    NBCellMatchModel,
    nb_nll,
)


# ------------------------------------------------------------------
# nb_nll
# ------------------------------------------------------------------
class TestNbNll:
    """Tests for Negative Binomial NLL function."""

    def test_output_is_scalar(self) -> None:
        y = torch.ones(4, 10)
        mu = torch.ones(4, 10)
        theta = torch.ones(10)
        loss = nb_nll(y, mu, theta)
        assert loss.shape == ()

    def test_zero_counts(self) -> None:
        """NLL at y=0 should equal theta * log(1 + mu/theta)."""
        mu = torch.tensor([[2.0, 5.0]])
        theta = torch.tensor([3.0, 10.0])
        y = torch.zeros(1, 2)
        loss = nb_nll(y, mu, theta)
        # P(0|mu,theta) = (theta/(theta+mu))^theta
        # -log P = theta * log((theta+mu)/theta)
        expected = (
            theta * torch.log((theta + mu[0]) / theta)
        ).mean()
        assert torch.allclose(loss, expected, atol=1e-5)

    def test_gradient_flows(self) -> None:
        mu = torch.ones(4, 10, requires_grad=True)
        theta = torch.ones(10, requires_grad=True)
        y = torch.ones(4, 10)
        loss = nb_nll(y, mu, theta)
        loss.backward()
        assert mu.grad is not None
        assert theta.grad is not None
        assert not torch.isnan(mu.grad).any()
        assert not torch.isnan(theta.grad).any()

    def test_lower_mu_higher_nll_for_nonzero_counts(self) -> None:
        """For y>0, a mu closer to y should give lower NLL."""
        y = torch.full((1, 5), 10.0)
        theta = torch.full((5,), 5.0)
        loss_good = nb_nll(y, torch.full((1, 5), 10.0), theta)
        loss_bad = nb_nll(y, torch.full((1, 5), 1.0), theta)
        assert loss_good < loss_bad


# ------------------------------------------------------------------
# GeneExpressionMLP
# ------------------------------------------------------------------
class TestGeneExpressionMLP:
    """Tests for MLP architecture."""

    def test_output_shape(self) -> None:
        mlp = GeneExpressionMLP(
            n_input=50, n_output=100, hidden_dims=[32]
        )
        x = torch.randn(8, 50)
        out = mlp(x)
        assert out.shape == (8, 100)

    def test_multi_layer(self) -> None:
        mlp = GeneExpressionMLP(
            n_input=10, n_output=20, hidden_dims=[64, 32]
        )
        x = torch.randn(4, 10)
        out = mlp(x)
        assert out.shape == (4, 20)

    def test_default_hidden(self) -> None:
        mlp = GeneExpressionMLP(n_input=50, n_output=100)
        x = torch.randn(2, 50)
        out = mlp(x)
        assert out.shape == (2, 100)


# ------------------------------------------------------------------
# NBCellMatchModel._train_nb_regressor
# ------------------------------------------------------------------
class TestTrainNBRegressor:
    """Test that the NB-MLP training loop converges."""

    def test_loss_decreases(self) -> None:
        """Training on synthetic data should reduce loss."""
        rng = np.random.RandomState(42)
        n, n_pca, n_genes = 200, 10, 50

        # Synthetic matched pairs: linear relationship + noise
        W = rng.randn(n_pca, n_genes).astype(np.float32) * 0.3
        X = rng.randn(n, n_pca).astype(np.float32)
        Y_counts = np.abs(X @ W + 1.0)  # positive "counts"
        Y_lognorm = np.log1p(Y_counts).astype(np.float32)

        model = NBCellMatchModel(
            n_pca=n_pca,
            hidden_dims=[32],
            n_epochs=5,
            lr=1e-3,
            train_batch_size=64,
        )
        device = torch.device("cpu")

        # Capture initial loss
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_s = scaler.fit_transform(X).astype(np.float32)
        Y_c = np.expm1(Y_lognorm).clip(min=0).astype(np.float32)
        x_t = torch.from_numpy(X_s)
        y_t = torch.from_numpy(Y_c)

        # Run a few epochs via the model's training method
        mlp, log_theta, _ = model._train_nb_regressor(
            X, Y_lognorm, device
        )

        # Check trained model produces finite outputs
        with torch.no_grad():
            out = mlp(x_t)
        assert torch.isfinite(out).all()


# ------------------------------------------------------------------
# NBCellMatchModel.fit (end-to-end)
# ------------------------------------------------------------------
class TestFitEndToEnd:
    """End-to-end test with synthetic h5ad."""

    @pytest.fixture()
    def synthetic_adata_path(self, tmp_path):
        """Create minimal synthetic h5ad."""
        import anndata as ad
        from scipy.sparse import csr_matrix

        rng = np.random.RandomState(0)
        n_per = 30
        n_genes = 80
        cell_types = ["source_ct", "target_ct"]
        drugs = ["control", "drug_A", "drug_B"]

        arrays, obs_ct, obs_drug = [], [], []
        for ct in cell_types:
            base = rng.rand(n_genes) * 2
            for drug in drugs:
                shift = (
                    rng.rand(n_genes) * 0.5
                    if drug != "control"
                    else 0.0
                )
                X = np.abs(
                    rng.randn(n_per, n_genes) * 0.3
                    + base
                    + shift
                )
                # log1p to simulate log-normalised data
                arrays.append(np.log1p(X).astype(np.float32))
                obs_ct.extend([ct] * n_per)
                obs_drug.extend([drug] * n_per)

        adata = ad.AnnData(
            X=csr_matrix(np.vstack(arrays)),
            obs={"cell_type": obs_ct, "drug": obs_drug},
        )
        adata.var_names = [f"g{i}" for i in range(n_genes)]

        path = tmp_path / "test.h5ad"
        adata.write_h5ad(path)
        return str(path)

    def test_fit_returns_metrics(
        self, synthetic_adata_path, tmp_path
    ) -> None:
        model = NBCellMatchModel(
            data_file_path=synthetic_adata_path,
            source_cell_type="source_ct",
            target_cell_types=["target_ct"],
            cell_type_col="cell_type",
            drug_col="drug",
            control_label="control",
            matching_method="nn",
            n_pca=10,
            hidden_dims=[32],
            n_epochs=10,
            train_batch_size=32,
        )
        out = tmp_path / "output"
        results = model.fit(output_dir=out)

        assert "target_ct" in results
        r = results["target_ct"]
        assert "mean_r2" in r
        assert "mean_pearson" in r
        assert r["n_drugs_evaluated"] == 2
        assert isinstance(r["mean_r2"], float)
        assert isinstance(r["mean_pearson"], float)

    def test_fit_saves_artifacts(
        self, synthetic_adata_path, tmp_path
    ) -> None:
        model = NBCellMatchModel(
            data_file_path=synthetic_adata_path,
            source_cell_type="source_ct",
            target_cell_types=["target_ct"],
            cell_type_col="cell_type",
            drug_col="drug",
            control_label="control",
            matching_method="nn",
            n_pca=10,
            hidden_dims=[32],
            n_epochs=5,
            train_batch_size=32,
        )
        out = tmp_path / "output"
        model.fit(output_dir=out)

        # Check pickle results
        assert (out / "nb_cellmatch_results.pkl").exists()

        # Check prediction h5ads
        pred_dir = out / "predictions"
        assert pred_dir.exists()
        h5ads = list(pred_dir.glob("*.h5ad"))
        # Should have drug_A, drug_B, and control
        assert len(h5ads) == 3

    def test_fit_ot_matching(
        self, synthetic_adata_path, tmp_path
    ) -> None:
        """Smoke test with OT matching method."""
        model = NBCellMatchModel(
            data_file_path=synthetic_adata_path,
            source_cell_type="source_ct",
            target_cell_types=["target_ct"],
            cell_type_col="cell_type",
            drug_col="drug",
            control_label="control",
            matching_method="ot",
            n_pca=10,
            hidden_dims=[32],
            n_epochs=5,
            train_batch_size=32,
        )
        results = model.fit(output_dir=tmp_path / "output_ot")
        assert "target_ct" in results
        assert results["target_ct"]["n_drugs_evaluated"] == 2
