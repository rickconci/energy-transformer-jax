"""
Tests for Tahoe DataModule and batch transform.

- Unit tests use in-memory AnnData (no disk).
- test_tahoe_100_batches_timing: real Tahoe plate 1, iterate 100 train batches and report time.
  Path: /lotterlab/datasets/VCC/tahoe100M/h5ad (same as tahoe_tutorial). Skips if missing.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scdataset")
pytest.importorskip("anndata")

import anndata as ad

from energy_transformer.torch_dataloader.tahoe_loader import (
    TahoeDataModule,
    _concentrations_from_obs,
    _parse_concentration,
    make_tahoe_batch_transform,
)


# ---------------------------------------------------------------------------
# Unit tests: concentration parsing
# ---------------------------------------------------------------------------


def test_parse_concentration_valid() -> None:
    assert _parse_concentration([("DMSO_TF", 0.0, "uM")]) == 0.0
    assert _parse_concentration([("Gemcitabine", 0.05, "uM")]) == 0.05
    assert _parse_concentration([("Drug", 1.5, "uM")]) == 1.5


def test_parse_concentration_invalid() -> None:
    assert _parse_concentration([]) == 0.0
    assert _parse_concentration(None) == 0.0
    assert _parse_concentration("not a list") == 0.0
    assert _parse_concentration([("only_one_elem",)]) == 0.0


def test_concentrations_from_obs() -> None:
    import pandas as pd

    obs = pd.DataFrame({
        "drug": ["A", "B"],
        "cell_line": ["C1", "C2"],
        "drugname_drugconc": [
            [("A", 0.1, "uM")],
            [("B", 0.2, "uM")],
        ],
    })
    out = _concentrations_from_obs(obs)
    assert out.shape == (2,)
    assert out.dtype == np.float32
    np.testing.assert_array_almost_equal(out, [0.1, 0.2])


# ---------------------------------------------------------------------------
# Unit tests: batch transform (in-memory AnnData only)
# ---------------------------------------------------------------------------


def test_make_tahoe_batch_transform_shapes() -> None:
    from sklearn.preprocessing import LabelEncoder

    n_cells, n_genes = 4, 10
    drugs = ["D1", "D2", "D1", "D2"]
    cell_lines = ["C1", "C1", "C2", "C2"]
    drug_encoder = LabelEncoder()
    cell_line_encoder = LabelEncoder()
    drug_encoder.fit(drugs)
    cell_line_encoder.fit(cell_lines)
    n_drugs = len(drug_encoder.classes_)
    n_cell_lines = len(cell_line_encoder.classes_)

    X = np.random.randn(n_cells, n_genes).astype(np.float32)
    obs_dict = {
        "drug": drugs,
        "cell_line": cell_lines,
        "drugname_drugconc": [[(d, 0.05, "uM")] for d in drugs],
    }
    batch_adata = ad.AnnData(X=X, obs=obs_dict)

    transform = make_tahoe_batch_transform(
        drug_encoder, cell_line_encoder, n_drugs, n_cell_lines, rng=np.random.default_rng(42)
    )
    out = transform(batch_adata)

    assert out["drug_onehot"].shape == (n_cells, n_drugs)
    assert out["cell_line_onehot"].shape == (n_cells, n_cell_lines)
    assert out["concentration"].shape == (n_cells,)
    assert out["random_number"].shape == (n_cells,)
    assert out["gene_expression"].shape == (n_cells, n_genes)

    assert out["drug_onehot"].dtype == np.float32
    assert out["gene_expression"].dtype == np.float32
    np.testing.assert_allclose(out["drug_onehot"].sum(axis=1), np.ones(n_cells))
    np.testing.assert_allclose(out["cell_line_onehot"].sum(axis=1), np.ones(n_cells))


# ---------------------------------------------------------------------------
# Real Tahoe data: 100-batch timing (same path as tahoe_tutorial)
# ---------------------------------------------------------------------------

TAHOE_H5AD_DIR = Path("/lotterlab/datasets/VCC/tahoe100M/h5ad")
TAHOE_PLATE1 = TAHOE_H5AD_DIR / "plate1_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab.h5ad"

NUM_BATCHES_TIMING = 100


def test_tahoe_100_batches_timing() -> None:
    """Iterate 100 train batches on real Tahoe plate 1, report time, print one example. Skip if data missing."""
    if not TAHOE_PLATE1.exists():
        pytest.skip(f"Tahoe data not found: {TAHOE_PLATE1}")

    dm = TahoeDataModule(
        data_dir=str(TAHOE_H5AD_DIR),
        train_plates=[1],
        val_plates=[1],
        test_plates=[1],
        batch_size=32,
        fetch_factor=4,
        num_workers=0,
        split_by_combination=True,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    dm.setup()

    train_dl = dm.train_dataloader()
    start = time.perf_counter()
    first_batch = next(iter(train_dl))

    # Print one entity from the minibatch (visible with pytest -s)
    idx = 0
    print("\n--- One sample from first batch (index 0) ---")
    print(f"  drug_onehot shape: {first_batch['drug_onehot'].shape} -> argmax (drug id): {first_batch['drug_onehot'][idx].argmax().item()}")
    print(f"  concentration: {first_batch['concentration'][idx].item():.4f} uM")
    print(f"  cell_line_onehot shape: {first_batch['cell_line_onehot'].shape} -> argmax (cell_line id): {first_batch['cell_line_onehot'][idx].argmax().item()}")
    print(f"  random_number: {first_batch['random_number'][idx].item():.4f}")
    ge = first_batch["gene_expression"][idx]
    print(f"  gene_expression shape: {ge.shape}, first 5 genes: {ge[:5].tolist()}")

    for i, batch in enumerate(train_dl):
        if i >= NUM_BATCHES_TIMING - 2:
            break
    elapsed = time.perf_counter() - start

    total_batches = (i + 1) + 1  # first_batch + loop
    assert total_batches == NUM_BATCHES_TIMING, f"Expected {NUM_BATCHES_TIMING} batches, got {total_batches}"

    ms_per_batch = elapsed / total_batches * 1000
    batches_per_sec = total_batches / elapsed
    print(
        f"\nTahoe train: {total_batches} batches in {elapsed:.2f}s "
        f"({ms_per_batch:.1f} ms/batch, {batches_per_sec:.1f} batches/s)\n"
    )
