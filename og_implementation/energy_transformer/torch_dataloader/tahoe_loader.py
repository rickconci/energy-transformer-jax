"""
Tahoe-100M dataloader with scDataset and Lightning DataModule.

Each batch yields dicts of NumPy arrays (JAX-compatible; use jnp.array(batch[k]) in Flax):
  - drug_onehot: (B, n_drugs), float32
  - concentration: (B,) in uM, float32
  - cell_line_onehot: (B, n_cell_lines), float32
  - random_number: (B,) in [0, 1], float32
  - gene_expression: (B, n_genes), float32 (raw counts)

No PyTorch tensors in the batch; ready for JAX/Flax training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import anndata as ad
import numpy as np
import pytorch_lightning as pl
import torch
from anndata.experimental import AnnCollection
from scipy import sparse
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader


from scdataset import BlockShuffling, Streaming, scDataset



# ---------------------------------------------------------------------------
# Concentration parsing from Tahoe obs['drugname_drugconc']
# Format: list of tuples e.g. [('DMSO_TF', 0.0, 'uM')]
# ---------------------------------------------------------------------------


def _parse_concentration(val: Any) -> float:
    """Extract concentration (uM) from drugname_drugconc cell value."""
    if isinstance(val, (list, tuple)) and len(val) > 0:
        first = val[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            try:
                return float(first[1])
            except (TypeError, ValueError):
                pass
    return 0.0


def _concentrations_from_obs(obs, key: str = "drugname_drugconc") -> np.ndarray:
    """Vector of concentrations from obs DataFrame."""
    if key not in obs.columns:
        return np.zeros(len(obs), dtype=np.float32)
    return np.array(
        [_parse_concentration(obs[key].iloc[i]) for i in range(len(obs))],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Batch transform: AnnData batch -> dict of NumPy arrays (JAX-compatible)
# ---------------------------------------------------------------------------


def make_tahoe_batch_transform(
    drug_encoder: LabelEncoder,
    cell_line_encoder: LabelEncoder,
    n_drugs: int,
    n_cell_lines: int,
    conc_key: str = "drugname_drugconc",
    rng: Optional[np.random.Generator] = None,
    hvg_indices: Optional[np.ndarray] = None,
) -> Callable[[Any], Dict[str, np.ndarray]]:
    """
    Build batch_transform for scDataset that returns one-hot encodings,
    concentration, random number, and gene expression as NumPy arrays.

    Batches are JAX-compatible: use jnp.array(batch["gene_expression"]) etc.
    in a Flax training loop.

    Parameters
    ----------
    drug_encoder : LabelEncoder
        Fitted on train drug names.
    cell_line_encoder : LabelEncoder
        Fitted on train cell line names.
    n_drugs : int
        Number of drug classes (for one-hot size).
    n_cell_lines : int
        Number of cell line classes (for one-hot size).
    conc_key : str
        Column in obs for (drug, conc, unit) tuples.
    rng : np.random.Generator, optional
        RNG for random_number; if None, uses global numpy RNG.
    hvg_indices : np.ndarray, optional
        If provided, subset gene_expression to these column indices (HVG filter).
        lib_size is always computed on the FULL expression before subsetting.

    Returns
    -------
    callable
        batch_transform(batch_adata) -> dict of np.ndarray (float32).
    """

    def batch_transform(batch: Any) -> Dict[str, np.ndarray]:
        # batch is AnnData-like: .X and .obs
        X = batch.X
        if sparse.issparse(X):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        B = X.shape[0]

        obs = batch.obs

        # Drug indices and one-hot
        drugs = np.asarray(obs["drug"].astype(str).values)
        drug_ids = drug_encoder.transform(drugs)
        drug_onehot = np.zeros((B, n_drugs), dtype=np.float32)
        drug_onehot[np.arange(B), drug_ids] = 1.0

        # Cell line indices and one-hot
        cell_lines = np.asarray(obs["cell_line"].astype(str).values)
        cell_line_ids = cell_line_encoder.transform(cell_lines)
        cell_line_onehot = np.zeros((B, n_cell_lines), dtype=np.float32)
        cell_line_onehot[np.arange(B), cell_line_ids] = 1.0

        # Concentration (uM)
        concentration = _concentrations_from_obs(obs, key=conc_key)

        # Random number per sample
        gen = rng if rng is not None else np.random.default_rng()
        random_number = gen.random(B).astype(np.float32)

        # Gene expression: subset to HVGs if applicable.
        # lib_size is computed downstream (in TahoeDataloaderAdapter) from the
        # HVG-filtered expression — this is intentional: px_scale sums to 1
        # over only the modeled genes, so lib_size should match that subset.
        gene_expr = X[:, hvg_indices] if hvg_indices is not None else X.copy()

        return {
            "drug_onehot": drug_onehot,
            "concentration": concentration,
            "cell_line_onehot": cell_line_onehot,
            "random_number": random_number,
            "gene_expression": gene_expr,
        }

    return batch_transform


# ---------------------------------------------------------------------------
# Lightning DataModule
# ---------------------------------------------------------------------------


class TahoeDataModule(pl.LightningDataModule):
    """
    Lightning DataModule for Tahoe-100M using scDataset.

    Loads h5ad files into an AnnCollection, splits train/val (by combination
    or by plate), and exposes dataloaders that yield batches with:
    drug_onehot, concentration, cell_line_onehot, random_number, gene_expression.

    Attributes set in setup() for use in the model:
      - n_drugs, n_cell_lines, n_genes
      - drug_encoder, cell_line_encoder (for inference / mapping)
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        train_plates: Optional[List[int]] = None,
        val_plates: Optional[List[int]] = None,
        test_plates: Optional[List[int]] = None,
        batch_size: int = 64,
        fetch_factor: int = 16,
        num_workers: int = 8,
        split_by_combination: bool = True,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        combo_split_val_seed: int = 43,
        obs_columns: Optional[List[str]] = None,
        drop_last_train: bool = True,
        n_top_genes: Optional[int] = 2000,
        hvg_subsample_cells: int = 50_000,
    ):
        """
        Parameters
        ----------
        data_dir : str or Path
            Directory containing plate*_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab.h5ad.
        train_plates : list of int, optional
            Plate numbers for training. If None and split_by_combination is False,
            uses plates 1--13.
        val_plates : list of int, optional
            Plate numbers for validation. If None and split_by_combination is False,
            uses plate 14.
        batch_size : int
            Batch size per step.
        fetch_factor : int
            scDataset fetch size = batch_size * fetch_factor.
        num_workers : int
            DataLoader workers.
        split_by_combination : bool
            If True, split by (drug, cell_line) combination so train/val/test
            all see the same drugs and cell lines (only combos differ).
        train_ratio : float
            Fraction of combinations for train (e.g. 0.70 for 70%).
        val_ratio : float
            Fraction for val (e.g. 0.15). Rest goes to test.
        test_ratio : float
            Fraction for test (e.g. 0.15). Should satisfy train_ratio + val_ratio + test_ratio == 1.
        seed : int
            Random seed for train/rest split and for dataloader shuffling.
        combo_split_val_seed : int
            Random seed for val/test split of the rest (notebook uses 43).
        obs_columns : list of str, optional
            obs columns to keep. If None, keeps drug, cell_line, drugname_drugconc.
        drop_last_train : bool
            Drop last incomplete training batch.
        n_top_genes : int or None
            If set, select top-N highly variable genes (seurat_v3 on raw counts).
            Reduces decoder size from ~62k to e.g. 2000. None = use all genes.
        hvg_subsample_cells : int
            Number of training cells to subsample for HVG computation.
            50k is fast and gives stable rankings.
        """
        super().__init__()
        self.data_dir = Path(data_dir)

        # Auto-discover available plates from disk if none are specified
        if train_plates is None and val_plates is None:
            import re
            available = sorted(
                int(m.group(1))
                for f in self.data_dir.glob("plate*_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab.h5ad")
                if (m := re.match(r"plate(\d+)_", f.name))
            )
            if not available:
                raise FileNotFoundError(
                    f"No plate h5ad files found in {self.data_dir}"
                )
            if split_by_combination:
                # All plates go into a single pool; train/val split by combination
                train_plates = available
                val_plates = available
            else:
                # Last plate for val, rest for train
                train_plates = available[:-1] if len(available) > 1 else available
                val_plates = [available[-1]]

        self.train_plates = train_plates if train_plates is not None else list(range(1, 14))
        self.val_plates = val_plates if val_plates is not None else [14]
        self.test_plates = test_plates if test_plates is not None else []
        self.batch_size = batch_size
        self.fetch_factor = fetch_factor
        self.num_workers = num_workers
        self.split_by_combination = split_by_combination
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.combo_split_val_seed = combo_split_val_seed
        self.obs_columns = obs_columns or ["drug", "cell_line", "drugname_drugconc"]
        self.drop_last_train = drop_last_train
        self.n_top_genes = n_top_genes
        self.hvg_subsample_cells = hvg_subsample_cells

        self._collection: Optional[AnnCollection] = None
        self._hvg_indices: Optional[np.ndarray] = None  # gene column indices after HVG selection
        self._train_idx: Optional[np.ndarray] = None
        self._val_idx: Optional[np.ndarray] = None
        self._test_idx: Optional[np.ndarray] = None
        self._drug_encoder: Optional[LabelEncoder] = None
        self._cell_line_encoder: Optional[LabelEncoder] = None
        self._n_drugs: int = 0
        self._n_cell_lines: int = 0
        self._n_genes: int = 0
        self._rng = np.random.default_rng(seed)

    @property
    def collection(self) -> AnnCollection:
        if self._collection is None:
            raise RuntimeError("Call setup() first")
        return self._collection

    @property
    def train_indices(self) -> np.ndarray:
        if self._train_idx is None:
            raise RuntimeError("Call setup() first")
        return self._train_idx

    @property
    def val_indices(self) -> np.ndarray:
        if self._val_idx is None:
            raise RuntimeError("Call setup() first")
        return self._val_idx

    @property
    def test_indices(self) -> np.ndarray:
        if self._test_idx is None:
            raise RuntimeError("Call setup() first")
        return self._test_idx

    @property
    def drug_encoder(self) -> LabelEncoder:
        if self._drug_encoder is None:
            raise RuntimeError("Call setup() first")
        return self._drug_encoder

    @property
    def cell_line_encoder(self) -> LabelEncoder:
        if self._cell_line_encoder is None:
            raise RuntimeError("Call setup() first")
        return self._cell_line_encoder

    @property
    def n_drugs(self) -> int:
        return self._n_drugs

    @property
    def n_cell_lines(self) -> int:
        return self._n_cell_lines

    @property
    def n_genes(self) -> int:
        return self._n_genes

    def prepare_data(self) -> None:
        """No download; data is assumed to exist at data_dir."""
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        # Load all plates we need (train + val + test)
        all_plates = sorted(
            set(self.train_plates) | set(self.val_plates) | set(self.test_plates or [])
        )
        adatas: List[ad.AnnData] = []
        for i in all_plates:
            path = self.data_dir / f"plate{i}_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab.h5ad"
            if not path.exists():
                path = self.data_dir / f"plate{i}_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab.h5ad"
            if not path.exists():
                raise FileNotFoundError(f"Tahoe h5ad not found: {path}")
            a = ad.read_h5ad(path, backed="r")
            # Keep only required obs columns (must include drug, cell_line, drugname_drugconc)
            cols = [c for c in self.obs_columns if c in a.obs.columns]
            a.obs = a.obs[cols]
            adatas.append(a)

        self._collection = AnnCollection(adatas)
        self._n_genes = self.collection.n_vars
        n_cells = self.collection.n_obs

        if self.split_by_combination:
            from sklearn.model_selection import train_test_split

            drug = np.asarray(self.collection.obs["drug"].astype(str).values)
            cell_line = np.asarray(self.collection.obs["cell_line"].astype(str).values)
            combos = list(zip(drug, cell_line))
            unique_combos = sorted(set(combos))
            combo_to_idx = {c: i for i, c in enumerate(unique_combos)}
            combo_ids = np.array([combo_to_idx[c] for c in combos])
            idx_combos = np.arange(len(unique_combos))

            # First split: train (70%) vs rest (30%)
            train_combos, rest = train_test_split(
                idx_combos,
                test_size=1.0 - self.train_ratio,
                random_state=self.seed,
            )
            # Second split: rest -> val (15%) and test (15%)
            val_combos, test_combos = train_test_split(
                rest,
                test_size=0.5,
                random_state=self.combo_split_val_seed,
            )
            train_combo_set = set(train_combos)
            val_combo_set = set(val_combos)
            test_combo_set = set(test_combos)
            self._train_idx = np.where(np.isin(combo_ids, list(train_combo_set)))[0]
            self._val_idx = np.where(np.isin(combo_ids, list(val_combo_set)))[0]
            self._test_idx = np.where(np.isin(combo_ids, list(test_combo_set)))[0]
        else:
            # Split by plate: assign cells by which plate they belong to
            # AnnCollection concatenates adatas in order; each adata is one plate
            plate_id_per_cell = np.concatenate([
                np.full(adatas[i].n_obs, i) for i in range(len(adatas))
            ])
            # all_plates[i] is the plate number for adatas[i]
            train_plate_indices = [i for i, p in enumerate(all_plates) if p in self.train_plates]
            val_plate_indices = [i for i, p in enumerate(all_plates) if p in self.val_plates]
            test_plate_indices = [i for i, p in enumerate(all_plates) if p in (self.test_plates or [])]
            if not test_plate_indices:
                test_plate_indices = val_plate_indices  # no separate test plates: test = val
            train_mask = np.isin(plate_id_per_cell, train_plate_indices)
            val_mask = np.isin(plate_id_per_cell, val_plate_indices)
            test_mask = np.isin(plate_id_per_cell, test_plate_indices)
            self._train_idx = np.where(train_mask)[0]
            self._val_idx = np.where(val_mask)[0]
            self._test_idx = np.where(test_mask)[0]

        # Fit encoders on full collection so val never sees unseen labels
        self._drug_encoder = LabelEncoder()
        self._cell_line_encoder = LabelEncoder()
        self._drug_encoder.fit(self.collection.obs["drug"].astype(str).values)
        self._cell_line_encoder.fit(self.collection.obs["cell_line"].astype(str).values)
        self._n_drugs = len(self._drug_encoder.classes_)
        self._n_cell_lines = len(self._cell_line_encoder.classes_)
        # --- HVG selection (before creating batch transform) ---
        # None or <= 0 means "use all genes" (e.g. --n_top_genes 0 from CLI to disable HVG)
        if self.n_top_genes is not None and self.n_top_genes > 0 and self.n_top_genes < self._n_genes:
            self._hvg_indices = self._load_or_compute_hvg_indices()
            self._n_genes = len(self._hvg_indices)
            print(f"  HVG: selected {self._n_genes} / {self.collection.n_vars} genes", flush=True)
        else:
            self._hvg_indices = None
            print(f"  HVG: disabled, using all {self._n_genes} genes", flush=True)

        self._batch_transform = make_tahoe_batch_transform(
            self._drug_encoder,
            self._cell_line_encoder,
            self._n_drugs,
            self._n_cell_lines,
            rng=self._rng,
            hvg_indices=self._hvg_indices,
        )

    def _hvg_cache_path(self) -> Path:
        """Path to cached HVG indices file (keyed by dataset and HVG params)."""
        cache_dir = self.data_dir / ".hvg_cache"
        n_vars = self.collection.n_vars
        name = (
            f"n{self.n_top_genes}_sub{self.hvg_subsample_cells}_seed{self.seed}_vars{n_vars}.npy"
        )
        return cache_dir / name

    def _load_or_compute_hvg_indices(self) -> np.ndarray:
        """Load HVG indices from disk cache or compute and save them."""
        cache_path = self._hvg_cache_path()
        if cache_path.is_file():
            hvg_idx = np.load(cache_path)
            if len(hvg_idx) == self.n_top_genes and np.all(hvg_idx < self.collection.n_vars):
                print(f"  HVG: loaded from cache ({cache_path.name})", flush=True)
                return hvg_idx
        hvg_idx = self._compute_hvg_indices()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, hvg_idx)
        print(f"  HVG: saved to cache ({cache_path})", flush=True)
        return hvg_idx

    def _compute_hvg_indices(self) -> np.ndarray:
        """Compute highly variable gene indices from a subsample of training cells.

        Uses scanpy's seurat_v3 method (designed for raw counts).
        Falls back to simple variance-based ranking if scanpy is unavailable.

        Returns
        -------
        np.ndarray
            Sorted integer array of gene column indices (length = n_top_genes).
        """
        assert self.n_top_genes is not None
        n_total = len(self.train_indices)
        n_sample = min(self.hvg_subsample_cells, n_total)
        sample_idx = self._rng.choice(self.train_indices, size=n_sample, replace=False)
        sample_idx = np.sort(sample_idx)

        print(f"  HVG: loading {n_sample} cells for variance estimation...", flush=True)
        # Materialize the subsample into memory
        adata_sub = self.collection[sample_idx].to_adata()
        if sparse.issparse(adata_sub.X):
            adata_sub.X = adata_sub.X.toarray()
        adata_sub.X = np.asarray(adata_sub.X, dtype=np.float32)

        try:
            import scanpy as sc
            # seurat_v3 works on raw counts — no log-normalization needed
            sc.pp.highly_variable_genes(
                adata_sub,
                n_top_genes=self.n_top_genes,
                flavor="seurat_v3",
            )
            hvg_mask = adata_sub.var["highly_variable"].values
            hvg_idx = np.where(hvg_mask)[0].astype(np.int64)
        except ImportError:
            print("  HVG: scanpy not found, falling back to top-k by variance", flush=True)
            variances = np.var(adata_sub.X, axis=0)
            hvg_idx = np.argsort(variances)[-self.n_top_genes:]
            hvg_idx = np.sort(hvg_idx)

        del adata_sub  # free memory
        return hvg_idx

    def _fetch_transform(self, batch: Any) -> Any:
        """Materialize AnnData slice in memory for scDataset."""
        return batch.to_adata()

    def train_dataloader(self) -> DataLoader:
        strategy = BlockShuffling(
            block_size=min(16, max(1, len(self.train_indices) // 100)),
            indices=self.train_indices,
            drop_last=self.drop_last_train,
        )
        dataset = scDataset(
            data_collection=self.collection,
            strategy=strategy,
            batch_size=self.batch_size,
            fetch_factor=self.fetch_factor,
            fetch_transform=self._fetch_transform,
            batch_transform=self._batch_transform,
            drop_last=self.drop_last_train,
            seed=self.seed,
        )
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=self.num_workers,
            pin_memory=True,
            # "fork" is required because the dataset holds h5py-backed AnnData
            # references which cannot be pickled (rules out "spawn"/"forkserver").
            # Workers only do data loading — they never touch JAX/CUDA, so the
            # fork-vs-threads concern from JAX is not an issue in practice.
            multiprocessing_context="fork" if self.num_workers > 0 else None,
        )

    def val_dataloader(self) -> DataLoader:
        strategy = Streaming(indices=self.val_indices, shuffle=False)
        dataset = scDataset(
            data_collection=self.collection,
            strategy=strategy,
            batch_size=self.batch_size,
            fetch_factor=self.fetch_factor,
            fetch_transform=self._fetch_transform,
            batch_transform=self._batch_transform,
            drop_last=False,
            seed=self.seed,
        )
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=self.num_workers,
            pin_memory=True,
            multiprocessing_context="fork" if self.num_workers > 0 else None,
        )

    def test_dataloader(self) -> DataLoader:
        strategy = Streaming(indices=self.test_indices, shuffle=False)
        dataset = scDataset(
            data_collection=self.collection,
            strategy=strategy,
            batch_size=self.batch_size,
            fetch_factor=self.fetch_factor,
            fetch_transform=self._fetch_transform,
            batch_transform=self._batch_transform,
            drop_last=False,
            seed=self.seed,
        )
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=self.num_workers,
            pin_memory=True,
            multiprocessing_context="fork" if self.num_workers > 0 else None,
        )
