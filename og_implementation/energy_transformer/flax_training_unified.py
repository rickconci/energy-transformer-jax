# # >>> FOR DEBUGGING ONLY
# import os
# os.environ["CUDA_VISIBLE_DEVICES"]="4"
# # <<< FOR DEBUGGING ONLY

import os
os.environ["XLA_FLAGS"]="--xla_gpu_force_compilation_parallelism=1"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.6"

import json
import matplotlib.pyplot as plt
from pathlib import Path
from typing import *
import jax
import flax
import flax.linen as nn
import jax.numpy as jnp
import optax
from flax.training import checkpoints
from flax.training import common_utils
from flax.training import train_state
from flax import jax_utils, traverse_util
from tqdm import tqdm
import functools as ft
from dataclasses import dataclass, field, replace
from einops import rearrange
import numpy as np
from enum import IntEnum, auto
from simple_parsing.helpers import list_field

from energy_transformer.exp_logger import ExperimentLogger
from energy_transformer.flax_tahoe_modeling import (
    TahoeForGeneExpression,
    nb_nll_loss,
)
from energy_transformer.loss import energy_score
from energy_transformer.torch_dataloader.tahoe_loader import TahoeDataModule

# ---------------------------------------------------------------------------
# Image-task imports — heavy deps (treex, torch, torchvision, fastcore).
# Loaded lazily so the gene_expression path doesn't pull them in.
# ---------------------------------------------------------------------------
_image_imports_loaded = False


def _load_image_imports():
    """Lazy-load all image-task dependencies into module globals."""
    global _image_imports_loaded
    if _image_imports_loaded:
        return
    import importlib

    _ds = importlib.import_module("energy_transformer.datasets")
    globals()["Patcher"] = _ds.Patcher
    globals()["imagenet_unnormalize_image"] = _ds.imagenet_unnormalize_image

    _fm = importlib.import_module("energy_transformer.flax_modeling")
    globals()["MaskedImageBackbone"] = _fm.MaskedImageBackbone
    globals()["MaskedImageForClassification"] = _fm.MaskedImageForClassification
    globals()["MaskedImageForReconstruction"] = _fm.MaskedImageForReconstruction
    globals()["DownstreamMaskedImage"] = _fm.DownstreamMaskedImage
    globals()["jax_resize_pos_embed"] = _fm.jax_resize_pos_embed

    _im = importlib.import_module("energy_transformer.torch_dataloader.imagenet")
    globals()["TorchDataloaderAdapater"] = _im.TorchDataloaderAdapater
    globals()["get_default_datamodule"] = _im.get_default_datamodule
    globals()["MaskTypeTorch"] = _im.MaskTypeTorch

    from flax.serialization import from_bytes as _from_bytes
    from flax.core import freeze as _freeze, unfreeze as _unfreeze
    globals()["from_bytes"] = _from_bytes
    globals()["freeze"] = _freeze
    globals()["unfreeze"] = _unfreeze

    _image_imports_loaded = True

import logging

logger_py = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Wandb helper — lazy import so wandb is only required when actually used.
# ---------------------------------------------------------------------------
_wandb = None


def _get_wandb():
    """Lazy-import wandb. Returns the module or None if not installed."""
    global _wandb
    if _wandb is None:
        try:
            import wandb
            _wandb = wandb
        except ImportError:
            _wandb = False  # mark as attempted
    return _wandb if _wandb is not False else None


def _wandb_log(payload: dict, step: int) -> None:
    """Non-blocking wandb.log on host-0 only. No-op if wandb is not active."""
    if jax.process_index() != 0:
        return
    wb = _get_wandb()
    if wb is not None and wb.run is not None:
        wb.log(payload, step=step)


def make_dummy_input(patcher):
    _load_image_imports()
    x = jnp.ones(patchified_shape(patcher))
    mask = jnp.zeros(patcher.n_patches)
    return x, mask

def load_best_pretrained_checkpoint(ckpt_path, img_shape=(3,224,224), patch_size=16, nmask=0):
    _load_image_imports()
    patcher = Patcher.from_img_shape(img_shape, patch_size)
    model = MaskedImageForReconstruction.from_backbone_args(patcher, nmask)
    dummy_img, dummy_mask = make_dummy_input(patcher)
    target = model.init(jax.random.PRNGKey(0), dummy_img, dummy_mask)

    with open(ckpt_path, "rb") as fp:
        checkpoint_contents = fp.read()
        params = from_bytes(target, checkpoint_contents)
        
    # Fix position embedding
    new_posemb = target["params"]["backbone"]["pos_embed"]
    old_posemb = params["params"]["backbone"]["pos_embed"]
    print("POS EMBED INFO", old_posemb.shape) 
    print("SHOULD BE NEW shape: ", new_posemb.shape) 
    interp_posemb = jax_resize_pos_embed(old_posemb, new_posemb)
    print("INTERPED IS ", interp_posemb.shape) 
    
    params = unfreeze(params)
    params["params"]["backbone"]["pos_embed"] = interp_posemb
    params = freeze(params)
    return model, params

def pretrained_to_cls_head(key, pretrained_model, pretrained_params, n_classes=1000, nmask=0, **kwargs):
    _load_image_imports()
    backbone = replace(pretrained_model.backbone, nmask=nmask)
    model = MaskedImageForClassification(backbone, n_classes, **kwargs)
    dummy_img, dummy_mask = make_dummy_input(model.backbone.patcher)
    new_params = model.init(key, dummy_img)
    new_params = unfreeze(new_params)
    new_params["params"]["backbone"] = pretrained_params["params"]["backbone"]
    new_params = freeze(new_params)
    return model, new_params

def cls_task_load_pretrained_checkpoint(
    key,
    ckpt_path,
    n_classes=1000,
    nmask=0,
    img_shape=(3,224,224),
    patch_size=16,
    **kwargs
):
    _load_image_imports()
    model, params = load_best_pretrained_checkpoint(ckpt_path, img_shape=img_shape, patch_size=patch_size)
    model, new_params = pretrained_to_cls_head(key, model, params, n_classes=n_classes, nmask=nmask)
    return model, new_params


class TrainTask(IntEnum):
    reconstruction: int = auto()
    classification: int = auto()
    gene_expression: int = auto()

class OptimizerType(IntEnum):
    ADAMW: int = auto()
    SGD: int = auto()

class DataLoaderType(IntEnum):
    ffcv: int = auto()
    pytorch: int = auto()

@dataclass
class TrainConfig:
    train_data_dir: Optional[str] = None # Where to find Training IN1K data (required for image tasks)
    val_data_dir: Optional[str] = None # Where to find Validation IN1K data (required for image tasks)
    batch_size: int = 768 # Batch size for network
    seed: int = 0 # Random state for initialization
    num_epochs: int = 100 # Number of epochs to run. If restoring from checkpoint, this is adjusted by checkpoint state
    optim: OptimizerType = OptimizerType.ADAMW
    lr_peak_value: float = 5e-4 # Max learning rate
    lr_end_value: float = 5e-7 # Ending learning rate
    lr_init_value: float = 5e-7 # Starting learning rate
    b1: float = 0.9 # For optimizer
    b2: float = 0.99 # For optimizer
    weight_decay: float = 0.05 # For optimizer
    n_warmup_epochs: int = 2 # Number of warmup epochs
    task: TrainTask = TrainTask.reconstruction # What the task is (currently only reconstruction is supported)
    mask_type: int = 0  # MaskTypeTorch enum value (resolved at runtime for image tasks)
    num_workers: int = 12 # Number of workers to use for dataloading
    log_every_steps: Optional[int] = 50 # When to check loss and checkpoint saving
    img_reconstructions_every: int = 800  # Reconstruct the image every N training batches
    img_shape: Tuple[int, int, int] = list_field(3, 224, 224) # Shape of the image
    patch_size: int = 16 # Size of each patch 
    force_git_unclean: bool = True # If True, the code will not issue a warning if the git repo is unclean
    devices: List[int] = list_field() # List of devices to use for training. If none, use all devices
    dl_type: DataLoaderType = DataLoaderType.pytorch # The type of dataloader to use
    n_classes: int = 1000 # Number of classes in classification task
    head_type: str = "mlp" # Type of head. Either "linear" or "mlp". Only used for classification task
    cls_from_ckpt: Optional[str] = None # if the task is "classification" and this is provided, load this checkpoint for finetuning
    no_autoresume: bool = False # If given, do NOT try to autoreload from the provided checkpoint directory
    grad_global_clip: float = 1. # Clip gradients at this value. Ignore if this value == 0
    scale_lr_by_batchsize: bool = False # Scale the peak learning rate by batchsize (batchsize/256)*peak_lr
    tokdim: int = 768 # Token dimension of the base model                                                                                                                     
    nheads: int = 12 # Number of heads in the base model
    kspace_dim:int = 64 # Size of the attention operation dimensino
    hidden_ratio:float = 4. # Size of the hidden layer in the CHN
    attn_beta_init: Optional[float]=None # Default `beta` in the attention
    use_biases_attn:bool = False # Do we use biases in the energy attention?
    use_biases_chn:bool = False # Do we use biases in the CHN operation?
    use_biases_norm:bool = True # Do we allow our layer norm to use biases?
    eps:float = 1e-05 # Floating point error
    alpha: float = 0.1 # Step size of the gradient descent
    depth: int = 12 # How deep our block is run
    
    color_jitter: float = 0.4 # Part of transform
    auto_augment: Optional[str] = None # None or 'rand' for RandAug

    smoothing: float = 0.1 # For classification, how much smoothing to apply to the labels

    # === Tahoe / gene-expression task settings ===
    tahoe_data_dir: Optional[str] = None # Directory containing Tahoe h5ad plate files
    n_genes: int = 0 # Number of genes (set automatically from data)
    n_drugs: int = 0 # Number of drugs (set automatically from data)
    n_cell_lines: int = 0 # Number of cell lines (set automatically from data)
    n_gene_modules: int = 100 # Number of learnable gene-module tokens
    n_cond_tokens: int = 32 # Condition tokens per input (cell_line, drug, dose, noise)
    n_repeats: int = 4 # Number of stochastic repeats per cell (different noise each time)
    decoder_hidden_expansion: int = 2 # Hidden-layer expansion in the NB decoder MLP
    tahoe_batch_size: int = 64 # Batch size for Tahoe data (before repeats)
    tahoe_fetch_factor: int = 128 # scDataset fetch factor
    tahoe_train_ratio: float = 0.85  # Train split ratio for combination splitting
    tahoe_val_ratio: float = 0.10    # Val split ratio (test = 1 - train - val)
    tahoe_split_by_combination: bool = True # Split by (drug, cell_line) combination
    n_top_genes: Optional[int] = 2000 # HVG filter: top-k genes (None = all genes)
    energy_loss_weight: float = 1.0 # Weight of the energy score loss (0 = disabled)
    use_pca_energy_loss: bool = False # If True, project to PCA space before energy score
    pca_dim: int = 50 # Dimensionality of PCA projection for energy score

    # === Debug / Logging ===
    debug: bool = False  # Enable verbose jax.debug.print inside jitted model forward pass
    use_wandb: bool = False  # If True, log to wandb (uses wandb_project or default project)
    wandb_project: Optional[str] = None  # wandb project name (default when use_wandb: "energy-transformer")
    wandb_entity: Optional[str] = None  # wandb entity (team or user)
    wandb_run_name: Optional[str] = None  # Custom wandb run name

    def to_dict(self) -> dict:
        """Serialize config to a JSON-friendly dict (replaces dataclass_json)."""
        from dataclasses import fields as dc_fields
        d = {}
        for f in dc_fields(self):
            v = getattr(self, f.name)
            # Convert enums / non-serialisable types to their value
            if isinstance(v, IntEnum):
                d[f.name] = int(v)
            elif isinstance(v, (list, tuple)):
                d[f.name] = list(v)
            else:
                d[f.name] = v
        return d

    def to_file(self, fname):
        with open(fname, "w") as fp:
            json.dump(self.to_dict(), fp)

    @classmethod
    def from_file(cls, fname):
        with open(fname, "r") as fp:
            return cls(**json.load(fp))
        

## Training Helpers
def patchified_shape(patcher):
    """Return the expected size output from the data generator."""
    return (patcher.n_patches, *patcher.patch_shape)


def ifnone(a, b):
    if a is None:
        return b
    return a


def cross_entropy_loss(*, logits, labels, num_classes=1000, alpha=0.1):
    labels_onehot = jax.nn.one_hot(labels, num_classes=num_classes)
    labels_smooth = optax.smooth_labels(labels_onehot, alpha)
    return optax.softmax_cross_entropy(logits=logits, labels=labels_smooth).mean()


def mse_patch_loss(preds, truth, mask):
    # preds in BNCHW
    # truth in BNCHW
    occluded_patches = (mask > 0)[:, :, None, None, None]
    yguess = preds * occluded_patches
    ytruth = truth * occluded_patches
    loss = jnp.sqrt(jnp.mean((yguess - ytruth) ** 2))
    return loss

def distribute_data(xs, n_devices=None):
    """Distribute input batch across n_devices input batch from tf Tensors to numpy arrays."""
    n_devices = ifnone(n_devices, jax.device_count())

    def _prepare(x):
        return rearrange(x, "(device batch) ... -> device batch ...", device=n_devices)

    return jax.tree.map(_prepare, xs)

def compute_metrics_classification(*, logits, labels, alpha=0.1):
    loss = cross_entropy_loss(logits=logits, labels=labels, alpha=alpha)
    accuracy = jnp.mean(jnp.argmax(logits, -1) == labels)
    metrics = {
        "loss": loss,
        "accuracy": accuracy,
    }
    metrics = jax.lax.pmean(metrics, axis_name="device")
    return metrics

def compute_metrics_reconstruction(*, preds, truth, mask):
    loss = mse_patch_loss(preds=preds, truth=truth, mask=mask)
    metrics = {
        "loss": loss,
    }
    metrics = jax.lax.pmean(metrics, axis_name="device")
    return metrics


def compute_pca_components(data: np.ndarray, n_components: int = 50) -> np.ndarray:
    """Compute PCA components from a data matrix.

    Args:
        data: Array of shape ``(N, n_genes)`` — a subsample of training data.
        n_components: Number of principal components to keep.

    Returns:
        PCA projection matrix of shape ``(n_components, n_genes)``.
        To project: ``x_pca = x @ components.T``  →  ``(*, n_components)``.
    """
    # Center the data
    mean = data.mean(axis=0)
    centered = data - mean
    # Truncated SVD (more efficient than full eigen-decomposition)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n_components)
    pca.fit(centered)
    print(f"PCA: {n_components} components explain {pca.explained_variance_ratio_.sum():.2%} variance")
    # Return components as (n_components, n_genes)
    return pca.components_.astype(np.float32)


def compute_gene_expression_loss(
    *,
    nb_mean,
    nb_dispersion,
    gene_expression,
    n_repeats: int = 1,
    energy_loss_weight: float = 0.0,
    pca_components: Optional[jnp.ndarray] = None,
    debug: bool = False,
):
    """Combined NB NLL + energy score loss.

    When ``n_repeats > 1`` and ``energy_loss_weight > 0``, the batch is
    reshaped from ``(B*n, genes)`` to ``(B, n, genes)`` and the energy score
    is computed between the ``n`` predicted distributions and the true
    observations.

    Args:
        nb_mean: Predicted NB mean ``(B*n, n_genes)``.
        nb_dispersion: Predicted NB dispersion ``(B*n, n_genes)``.
        gene_expression: True counts ``(B*n, n_genes)`` (tiled to match repeats).
        n_repeats: Number of stochastic repeats per cell.
        energy_loss_weight: Weight for the energy score term.
        pca_components: Optional ``(d_pca, n_genes)`` projection matrix.
            If provided, energy score is computed in PCA space.
        debug: If True, emit jax.debug.print diagnostics.

    Returns:
        Scalar total loss.
    """
    # Per-cell NB NLL (averaged over all B*n cells)
    nll = nb_nll_loss(gene_expression, nb_mean, nb_dispersion)

    if debug:
        jax.debug.print("[loss] nll={nll:.6f}, nb_mean_range=[{mn:.4f}, {mx:.4f}], "
                        "disp_range=[{dmn:.4f}, {dmx:.4f}], "
                        "target_range=[{tmn:.1f}, {tmx:.1f}], "
                        "nll_has_nan={nan}",
                        nll=nll, mn=jnp.min(nb_mean), mx=jnp.max(nb_mean),
                        dmn=jnp.min(nb_dispersion), dmx=jnp.max(nb_dispersion),
                        tmn=jnp.min(gene_expression), tmx=jnp.max(gene_expression),
                        nan=jnp.any(jnp.isnan(nll)))

    if energy_loss_weight == 0.0 or n_repeats <= 1:
        return nll

    # Reshape (B*n, genes) → (B, n, genes)
    total = nb_mean.shape[0]
    B = total // n_repeats
    pred_grouped = nb_mean.reshape(B, n_repeats, -1)             # (B, n, genes)
    true_grouped = gene_expression.reshape(B, n_repeats, -1)[:, 0, :]  # (B, genes)

    if pca_components is not None:
        # Project to PCA space: (B, n, genes) @ (genes, d_pca) → (B, n, d_pca)
        pred_grouped = pred_grouped @ pca_components.T
        true_grouped = true_grouped @ pca_components.T

    e_score = energy_score(pred_grouped, true_grouped)

    if debug:
        jax.debug.print("[loss] energy_score={es:.6f}, total_loss={tot:.6f}",
                        es=e_score, tot=nll + energy_loss_weight * e_score)

    return nll + energy_loss_weight * e_score


def compute_metrics_gene_expression(
    *,
    nb_mean,
    nb_dispersion,
    gene_expression,
    n_repeats: int = 1,
    energy_loss_weight: float = 0.0,
    pca_components: Optional[jnp.ndarray] = None,
):
    """Metrics for gene-expression prediction (NB NLL, energy score, MAE, Pearson, R²).

    Batch-level metrics computed inside pmap:
        - nll: Negative binomial NLL (training loss component).
        - mae: Mean absolute error across all cells and genes.
        - pearson_per_cell: Mean per-cell Pearson correlation of predicted vs
          real expression across genes.  Gives rapid signal on profile-level
          prediction quality.
        - r2_per_cell: Mean per-cell coefficient of determination (R²).
          Indicates how much gene-expression variance the model explains.
        - energy_score: (if energy_loss_weight > 0 and n_repeats > 1).
    """
    nll = nb_nll_loss(gene_expression, nb_mean, nb_dispersion)
    mae = jnp.mean(jnp.abs(nb_mean - gene_expression))

    # --- Per-cell Pearson correlation across genes ---
    pred_c = nb_mean - jnp.mean(nb_mean, axis=-1, keepdims=True)
    true_c = gene_expression - jnp.mean(gene_expression, axis=-1, keepdims=True)
    num = jnp.sum(pred_c * true_c, axis=-1)
    den = jnp.sqrt(
        jnp.sum(pred_c ** 2, axis=-1) * jnp.sum(true_c ** 2, axis=-1) + 1e-8
    )
    pearson_per_cell = jnp.mean(num / den)

    # --- Per-cell R² (coefficient of determination) ---
    ss_res = jnp.sum((nb_mean - gene_expression) ** 2, axis=-1)
    ss_tot = jnp.sum(true_c ** 2, axis=-1)  # true_c already centred
    r2_per_cell = jnp.mean(1.0 - ss_res / (ss_tot + 1e-8))

    metrics = {
        "nll": nll,
        "mae": mae,
        "pearson_per_cell": pearson_per_cell,
        "r2_per_cell": r2_per_cell,
    }

    # Energy score (if applicable)
    if energy_loss_weight > 0.0 and n_repeats > 1:
        total = nb_mean.shape[0]
        B = total // n_repeats
        pred_grouped = nb_mean.reshape(B, n_repeats, -1)
        true_grouped = gene_expression.reshape(B, n_repeats, -1)[:, 0, :]

        if pca_components is not None:
            pred_grouped = pred_grouped @ pca_components.T
            true_grouped = true_grouped @ pca_components.T

        e_score = energy_score(pred_grouped, true_grouped)
        metrics["energy_score"] = e_score
        metrics["loss"] = nll + energy_loss_weight * e_score
    else:
        metrics["loss"] = nll

    metrics = jax.lax.pmean(metrics, axis_name="device")
    return metrics

def compute_mmd_rbf(
    X: np.ndarray,
    Y: np.ndarray,
    bandwidth: Optional[float] = None,
) -> float:
    """Unbiased MMD² between two sample sets using an RBF kernel.

    Measures whether the distribution of *X* (real cells) matches *Y*
    (predicted cells) for a single perturbation.  Uses the median heuristic
    for bandwidth selection when ``bandwidth`` is ``None``.

    Complexity: O((n+m)² · d) — fast for n,m ~ 50–200 and d ~ 2000.

    Args:
        X: Real samples, shape ``(n, d)``.
        Y: Predicted samples, shape ``(m, d)``.
        bandwidth: RBF σ.  If None, σ² = median of all non-zero pairwise
            squared distances (median heuristic).

    Returns:
        Unbiased estimate of MMD² (≥ 0 for well-separated distributions).
    """
    n, m = X.shape[0], Y.shape[0]
    if n < 2 or m < 2:
        return 0.0

    # --- pairwise squared Euclidean distances (numpy-only) ---
    def _sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # ||a-b||² = ||a||² + ||b||² − 2 a·b
        A2 = np.sum(A ** 2, axis=1, keepdims=True)
        B2 = np.sum(B ** 2, axis=1, keepdims=True)
        D = A2 + B2.T - 2.0 * (A @ B.T)
        np.maximum(D, 0.0, out=D)  # numerical floor
        return D

    D_XX = _sq_dist(X, X)
    D_YY = _sq_dist(Y, Y)
    D_XY = _sq_dist(X, Y)

    # --- bandwidth (median heuristic) ---
    if bandwidth is None:
        all_sq = np.concatenate([D_XX.ravel(), D_YY.ravel(), D_XY.ravel()])
        med_sq = float(np.median(all_sq[all_sq > 1e-12]))
        bw_sq = max(med_sq, 1e-10)
    else:
        bw_sq = bandwidth ** 2

    # --- RBF kernel matrices ---
    K_XX = np.exp(-D_XX / (2.0 * bw_sq))
    K_YY = np.exp(-D_YY / (2.0 * bw_sq))
    K_XY = np.exp(-D_XY / (2.0 * bw_sq))

    # Unbiased estimator: remove self-similarity on diagonal
    np.fill_diagonal(K_XX, 0.0)
    np.fill_diagonal(K_YY, 0.0)

    mmd2 = (
        K_XX.sum() / (n * (n - 1))
        + K_YY.sum() / (m * (m - 1))
        - 2.0 * K_XY.sum() / (n * m)
    )
    return float(mmd2)


# Maximum number of raw samples stored per perturbation for distributional
# metrics (MMD).  200 cells × 2000 genes × 4 B ≈ 1.6 MB per perturbation.
_MAX_MMD_SAMPLES: int = 200


def compute_perturbation_metrics(
    pert_sum_pred: dict[tuple[int, int], np.ndarray],
    pert_sum_real: dict[tuple[int, int], np.ndarray],
    pert_count: dict[tuple[int, int], int],
    pert_dose: dict[tuple[int, int], float],
    pert_samples_pred: Optional[dict[tuple[int, int], list[np.ndarray]]] = None,
    pert_samples_real: Optional[dict[tuple[int, int], list[np.ndarray]]] = None,
) -> dict[str, float]:
    """Compute perturbation-level eval metrics from accumulated sums.

    Called once per val epoch on CPU.  Includes both mean-based metrics
    (pearson_delta, cosine_delta, mae_delta, R²) and distributional metrics
    (MMD) when raw samples are provided.

    Args:
        pert_sum_pred: Per-perturbation (drug_idx, cell_idx) cumulative sum of
            predicted nb_mean vectors, each shape ``(n_genes,)`` float64.
        pert_sum_real: Same for ground truth gene expression.
        pert_count: Number of accumulated observations per perturbation key.
        pert_dose: Representative dose for each perturbation key.
        pert_samples_pred: Optional per-perturbation lists of raw predicted
            sample arrays.  Each list element is ``(n_batch, n_genes)`` float32.
            Required for MMD computation.
        pert_samples_real: Same for ground truth.  Required for MMD.

    Returns:
        Dictionary of scalar metrics (all floats).
    """
    from scipy.stats import pearsonr as _pearsonr

    # --- compute per-perturbation means ---
    pert_mean_pred = {
        k: pert_sum_pred[k] / pert_count[k] for k in pert_sum_pred
    }
    pert_mean_real = {
        k: pert_sum_real[k] / pert_count[k] for k in pert_sum_real
    }

    # --- identify control vs treatment ---
    ctrl_keys = [k for k, d in pert_dose.items() if d < 1e-6]
    treat_keys = [k for k in pert_mean_pred if k not in ctrl_keys]

    if not ctrl_keys:
        logger_py.warning(
            "No control perturbations (dose ≈ 0) found in val set — "
            "cannot compute delta-based perturbation metrics."
        )
        return {"n_perturbations": len(pert_mean_pred), "n_control": 0}

    if not treat_keys:
        logger_py.warning("No treatment perturbations in val set.")
        return {"n_perturbations": 0, "n_control": len(ctrl_keys)}

    # Average control mean across all control cell-line combinations
    ctrl_mean_pred = np.mean(
        [pert_mean_pred[k] for k in ctrl_keys], axis=0
    )
    ctrl_mean_real = np.mean(
        [pert_mean_real[k] for k in ctrl_keys], axis=0
    )

    # Decide whether we can compute MMD
    _compute_mmd = (
        pert_samples_pred is not None
        and pert_samples_real is not None
        and len(pert_samples_pred) > 0
    )

    pearson_deltas = []
    cosine_deltas = []
    mse_deltas = []
    mae_deltas = []
    r2_exprs = []
    mmd_deltas = []

    for pk in treat_keys:
        delta_pred = pert_mean_pred[pk] - ctrl_mean_pred
        delta_real = pert_mean_real[pk] - ctrl_mean_real

        # Pearson on deltas — key perturbation-prediction quality metric
        r, _ = _pearsonr(delta_pred, delta_real)
        if not np.isnan(r):
            pearson_deltas.append(r)

        # Cosine similarity on deltas
        norm_p = np.linalg.norm(delta_pred) + 1e-8
        norm_r = np.linalg.norm(delta_real) + 1e-8
        cosine_deltas.append(float(np.dot(delta_pred, delta_real) / (norm_p * norm_r)))

        # MSE / MAE on deltas
        mse_deltas.append(float(np.mean((delta_pred - delta_real) ** 2)))
        mae_deltas.append(float(np.mean(np.abs(delta_pred - delta_real))))

        # R² on mean expression (no delta)
        ss_res = np.sum((pert_mean_pred[pk] - pert_mean_real[pk]) ** 2)
        ss_tot = np.sum(
            (pert_mean_real[pk] - pert_mean_real[pk].mean()) ** 2
        )
        r2_exprs.append(float(1.0 - ss_res / (ss_tot + 1e-8)))

        # --- MMD on deltas (distributional metric) ---
        if _compute_mmd and pk in pert_samples_pred and pk in pert_samples_real:
            pred_raw = np.concatenate(pert_samples_pred[pk], axis=0).astype(np.float64)
            real_raw = np.concatenate(pert_samples_real[pk], axis=0).astype(np.float64)
            # Subtract control means → compare perturbation *effect* distributions
            pred_delta_samples = pred_raw - ctrl_mean_pred
            real_delta_samples = real_raw - ctrl_mean_real
            if pred_delta_samples.shape[0] >= 2 and real_delta_samples.shape[0] >= 2:
                mmd_val = compute_mmd_rbf(real_delta_samples, pred_delta_samples)
                mmd_deltas.append(mmd_val)

    def _safe_mean(lst: list) -> float:
        return float(np.mean(lst)) if lst else float("nan")

    results = {
        "pearson_delta_mean": _safe_mean(pearson_deltas),
        "cosine_delta_mean": _safe_mean(cosine_deltas),
        "mse_delta_mean": _safe_mean(mse_deltas),
        "mae_delta_mean": _safe_mean(mae_deltas),
        "r2_mean_expr": _safe_mean(r2_exprs),
        "n_perturbations": len(treat_keys),
        "n_control": len(ctrl_keys),
    }

    if mmd_deltas:
        results["mmd_delta_mean"] = _safe_mean(mmd_deltas)

    return results


class FFCVDataloaderAdapter:
    def __init__(self, dl):
        self.dl = dl
        self.N = len(self.dl)

    def __len__(self):
        return self.N

    def __call__(self):
        return self.dl


class TahoeDataloaderAdapter:
    """Wrap a Tahoe DataLoader to yield tuples of numpy arrays.

    Each batch from the underlying loader is a dict with keys:
        drug_onehot, cell_line_onehot, concentration, random_number,
        gene_expression.

    This adapter converts them into a tuple:
        (drug_idx, cell_line_idx, dose, noise, gene_expression, lib_size)
    where drug_idx / cell_line_idx are int32 argmax of the one-hots, and
    lib_size is the per-cell total counts.
    """

    def __init__(self, dl_fn, n_repeats: int = 1, seed: int = 0):
        self.dl_fn = dl_fn
        self.n_repeats = n_repeats
        self._rng = np.random.default_rng(seed)
        # scDataset exposes __len__; query once and discard the instance.
        self._len = len(dl_fn())

    def __len__(self):
        return self._len

    def _to_np(self, t):
        """Convert torch.Tensor (or ndarray) to numpy array."""
        if hasattr(t, "numpy"):
            return t.numpy()  # torch.Tensor → ndarray
        return np.asarray(t)

    def __call__(self):
        for batch_dict in self.dl_fn():
            B = batch_dict["gene_expression"].shape[0]

            # Convert torch Tensors → numpy, then one-hots → int indices
            drug_idx = np.argmax(self._to_np(batch_dict["drug_onehot"]), axis=-1).astype(np.int32)
            cell_line_idx = np.argmax(self._to_np(batch_dict["cell_line_onehot"]), axis=-1).astype(np.int32)
            dose = self._to_np(batch_dict["concentration"]).astype(np.float32)
            gene_expr = self._to_np(batch_dict["gene_expression"]).astype(np.float32)
            lib_size = gene_expr.sum(axis=-1).astype(np.float32)

            if self.n_repeats > 1:
                # Tile each sample n_repeats times; generate fresh noise per repeat
                drug_idx = np.repeat(drug_idx, self.n_repeats)
                cell_line_idx = np.repeat(cell_line_idx, self.n_repeats)
                dose = np.repeat(dose, self.n_repeats)
                gene_expr = np.repeat(gene_expr, self.n_repeats, axis=0)
                lib_size = np.repeat(lib_size, self.n_repeats)
                noise = self._rng.random(B * self.n_repeats).astype(np.float32)
            else:
                noise = self._to_np(batch_dict["random_number"]).astype(np.float32)

            yield (drug_idx, cell_line_idx, dose, noise, gene_expr, lib_size)

class Trainer:
    def __init__(self, config:TrainConfig):
        self.config = config
        
        # For convenience
        self.task = self.config.task
        # PCA components for energy score (set after data is loaded)
        self._pca_components: Optional[jnp.ndarray] = None

        # Checking — effective batch must be divisible by number of devices
        if self.task == TrainTask.gene_expression:
            eff_bs = self.config.tahoe_batch_size * self.config.n_repeats
            assert (eff_bs % self.n_devices) == 0, (
                f"Effective Tahoe batch size ({eff_bs} = {self.config.tahoe_batch_size} * "
                f"{self.config.n_repeats}) must be divisible by n_devices={self.n_devices}"
            )
        else:
            assert (self.config.batch_size % self.n_devices) == 0, f"Batch size must be divisible by the number of devices {self.n_devices}"

    @property
    def pca_components(self) -> Optional[jnp.ndarray]:
        return self._pca_components

    @pca_components.setter
    def pca_components(self, value):
        self._pca_components = value


    @ft.cached_property
    def devices(self):
        if len(self.config.devices) == 0:
            # Use all devices if no devices are specified
            devices = list(range(jax.device_count()))
        else:
            devices = self.config.devices
        return devices

    @ft.cached_property
    def n_devices(self):
        return len(self.devices)

    def make_optimizer(
        self,
        steps_per_epoch: int,
    ):
        total_steps = self.config.num_epochs * steps_per_epoch
        warmup_steps = int(self.config.n_warmup_epochs * steps_per_epoch)
        # Ensure at least 1 cosine-decay step after warmup
        if warmup_steps >= total_steps:
            warmup_steps = max(0, total_steps - 1)
            _flog(f"  [warn] n_warmup_epochs >= num_epochs; clamped warmup_steps to {warmup_steps}")
        peak_value = self.config.lr_peak_value if not self.config.scale_lr_by_batchsize else self.config.lr_peak_value * (self.config.batch_size / 256)
        scheduler = optax.warmup_cosine_decay_schedule(
            init_value=self.config.lr_init_value,
            peak_value=peak_value,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=self.config.lr_end_value,
        )

        if self.config.optim == OptimizerType.ADAMW:
            optimizer = optax.adamw(scheduler, b1=self.config.b1, b2=self.config.b2, weight_decay=self.config.weight_decay)
        elif self.config.optim == OptimizerType.SGD:
            raise NotImplementedError(f"Optimizer type {self.config.optim} should be supported but is not yet.")

        if self.config.grad_global_clip != 0.:
            optimizer = optax.chain(
                optax.clip_by_global_norm(self.config.grad_global_clip),
                optimizer
            )

        return scheduler, optimizer


    def make_dataloaders(self):
        val_batch_size = self.config.batch_size

        # ---- Tahoe gene-expression task ----
        if self.config.task == TrainTask.gene_expression:
            assert self.config.tahoe_data_dir is not None, "tahoe_data_dir must be set for gene_expression task"
            dm = TahoeDataModule(
                data_dir=self.config.tahoe_data_dir,
                batch_size=self.config.tahoe_batch_size,
                fetch_factor=self.config.tahoe_fetch_factor,
                num_workers=self.config.num_workers,
                split_by_combination=self.config.tahoe_split_by_combination,
                train_ratio=self.config.tahoe_train_ratio,
                val_ratio=self.config.tahoe_val_ratio,
                seed=self.config.seed,
                n_top_genes=self.config.n_top_genes,
            )
            dm.setup()

            # Populate data-dependent config fields
            self.config.n_genes = dm.n_genes
            self.config.n_drugs = dm.n_drugs
            self.config.n_cell_lines = dm.n_cell_lines
            print(f"Tahoe data: {dm.n_genes} genes, {dm.n_drugs} drugs, {dm.n_cell_lines} cell lines")
            print(f"  train: {len(dm.train_indices)} cells, val: {len(dm.val_indices)} cells")

            train_loader = TahoeDataloaderAdapter(
                dl_fn=dm.train_dataloader,
                n_repeats=self.config.n_repeats,
                seed=self.config.seed,
            )
            val_loader = TahoeDataloaderAdapter(
                dl_fn=dm.val_dataloader,
                n_repeats=self.config.n_repeats,  # Same repeats for energy score eval
                seed=self.config.seed + 1,
            )
            self._tahoe_dm = dm  # Keep reference for metadata
            return train_loader, val_loader

        # ---- Image tasks ----
        _load_image_imports()
        if self.config.dl_type == DataLoaderType.ffcv:
            raise ValueError("We no longer support FFCV dataloading")
            train_loader = get_default_loader(
                "train", batch_size=self.config.batch_size, masktype=self.config.mask_type, num_workers=self.config.num_workers
            )
            val_loader = get_default_loader(
                "val", batch_size=val_batch_size, masktype=self.config.mask_type, num_workers=self.config.num_workers
            )
            return FFCVDataloaderAdapter(train_loader), FFCVDataloaderAdapter(val_loader)
        elif self.config.dl_type == DataLoaderType.pytorch:
            if self.config.patch_size == 8:
                assert self.config.mask_type == MaskTypeTorch.multi_scatter_patchsize8, "Ensure you are using the correct masking"
            elif self.config.patch_size == 16:
                pass
            else:
                raise ValueError("We only support patch size 16 and 8 atm")
            patcher = Patcher.from_img_shape(self.config.img_shape, self.config.patch_size)
            # Self.task == classification, use mixup args
            dm = get_default_datamodule(self.config.train_data_dir, self.config.val_data_dir, patcher=patcher, batch_size=self.config.batch_size, masktype=self.config.mask_type, num_workers=self.config.num_workers, auto_augment=self.config.auto_augment, color_jitter=self.config.color_jitter)
            dm.setup()
            train_loader = TorchDataloaderAdapater(dm.train_dataloader)
            val_loader = TorchDataloaderAdapater(dm.val_dataloader)
            return train_loader, val_loader

    def init_step(self, key, model):
        """Initialize parameters of the model."""

        @jax.jit
        def init(*args):
            return model.init(*args)

        if self.task == TrainTask.gene_expression:
            # Dummy inputs for a single sample
            dummy_cell = jnp.array(0, dtype=jnp.int32)
            dummy_drug = jnp.array(0, dtype=jnp.int32)
            dummy_dose = jnp.array(0.0, dtype=jnp.float32)
            dummy_noise = jnp.array(0.0, dtype=jnp.float32)
            dummy_lib = jnp.array(1.0, dtype=jnp.float32)
            variables = init(
                {"params": key},
                dummy_cell, dummy_drug, dummy_dose, dummy_noise, dummy_lib,
            )
        else:
            img_shape = patchified_shape(model.backbone.patcher)
            mask_shape = (model.backbone.patcher.n_patches,)
            img = jnp.ones(img_shape, model.backbone.dtype)
            mask = jnp.zeros(mask_shape, model.backbone.dtype)
            if self.task == TrainTask.classification:
                variables = init({"params": key}, img)
            elif self.task == TrainTask.reconstruction:
                variables = init({"params": key}, img, mask)
        return variables["params"]

    def eval_step(self, state, batch):
        """Evaluation forward pass.

        For gene_expression returns ``(metrics, nb_mean)`` so the caller can
        accumulate predictions for perturbation-level metrics.  For image
        tasks returns ``metrics`` only.
        """
        variables = {"params": state.params}

        if self.task == TrainTask.gene_expression:
            drug_idx, cell_line_idx, dose, noise, gene_expr, lib_size = batch
            nb_mean, nb_disp, _px_scale = state.apply_fn(
                variables, cell_line_idx, drug_idx, dose, noise, lib_size,
            )
            metrics = compute_metrics_gene_expression(
                nb_mean=nb_mean, nb_dispersion=nb_disp,
                gene_expression=gene_expr,
                n_repeats=self.config.n_repeats,
                energy_loss_weight=self.config.energy_loss_weight,
                pca_components=self._pca_components,
            )
            return metrics, nb_mean
        elif self.task == TrainTask.reconstruction:
            img, mask, label = batch
            preds = state.apply_fn(variables, img, mask)
            metrics = compute_metrics_reconstruction(preds=preds, truth=img, mask=mask)
        elif self.task == TrainTask.classification:
            img, mask, label = batch
            preds = state.apply_fn(variables, img)
            metrics = compute_metrics_classification(logits=preds, labels=label[:,0], alpha=self.config.smoothing)

        return metrics

    def train_step(self, state, batch, learning_rate_fn):
        """Perform a single training step."""
        n_repeats = self.config.n_repeats
        energy_w = self.config.energy_loss_weight
        pca_comp = self._pca_components
        _debug = self.config.debug

        if self.task == TrainTask.gene_expression:
            drug_idx, cell_line_idx, dose, noise, gene_expr, lib_size = batch

            def loss_fn(params):
                nb_mean, nb_disp, px_scale = state.apply_fn(
                    {"params": params},
                    cell_line_idx, drug_idx, dose, noise, lib_size,
                )
                loss = compute_gene_expression_loss(
                    nb_mean=nb_mean, nb_dispersion=nb_disp,
                    gene_expression=gene_expr,
                    n_repeats=n_repeats,
                    energy_loss_weight=energy_w,
                    pca_components=pca_comp,
                    debug=_debug,
                )
                if _debug:
                    jax.debug.print("[train_step] loss={l:.6f}, nb_mean_mean={m:.4f}, nb_disp_mean={d:.4f}, "
                                    "nb_mean_has_nan={nan1}, nb_disp_has_nan={nan2}",
                                    l=loss, m=jnp.mean(nb_mean), d=jnp.mean(nb_disp),
                                    nan1=jnp.any(jnp.isnan(nb_mean)),
                                    nan2=jnp.any(jnp.isnan(nb_disp)))
                return loss, (nb_mean, nb_disp)

        else:
            img, mask, label = batch

            def loss_fn(params):
                if self.task == TrainTask.classification:
                    preds = state.apply_fn({"params": params}, img)
                    loss = cross_entropy_loss(logits=preds, labels=label[:,0], alpha=self.config.smoothing)
                elif self.task == TrainTask.reconstruction:
                    preds = state.apply_fn({"params": params}, img, mask)
                    loss = mse_patch_loss(preds, img, mask)
                return loss, preds

        step = state.step
        lr = learning_rate_fn(step)

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, aux), grads = grad_fn(state.params)

        # Debug: gradient norm (inside pmap/jit)
        if _debug:
            grad_norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)))
            jax.debug.print("[train_step] grad_norm={gn:.4f}, loss={l:.6f}",
                            gn=grad_norm, l=loss)

        grads = jax.lax.pmean(grads, axis_name="device")

        if self.task == TrainTask.gene_expression:
            nb_mean, nb_disp = aux
            metrics = compute_metrics_gene_expression(
                nb_mean=nb_mean, nb_dispersion=nb_disp,
                gene_expression=gene_expr,
                n_repeats=n_repeats,
                energy_loss_weight=energy_w,
                pca_components=pca_comp,
            )
        elif self.task == TrainTask.reconstruction:
            preds = aux
            metrics = compute_metrics_reconstruction(preds=preds, truth=img, mask=mask)
        elif self.task == TrainTask.classification:
            preds = aux
            metrics = compute_metrics_classification(logits=preds, labels=label[:,0], alpha=self.config.smoothing)

        metrics["learning_rate"] = lr
        new_state = state.apply_gradients(grads=grads)
        return new_state, metrics

    def create_train_state(
        self,
        rng,
        model,
        optimizer,
    ):
        """Create initial training state."""
        params = self.init_step(rng, model)

        if self.task == TrainTask.gene_expression:
            # vmap over batch: each of the 5 inputs is batched along axis 0
            apply_fn = jax.vmap(
                model.apply,
                in_axes=(None, 0, 0, 0, 0, 0),  # params, cell, drug, dose, noise, lib
            )
        elif self.task == TrainTask.reconstruction:
            apply_fn = jax.vmap(model.apply, in_axes=(None, 0, 0))
        elif self.task == TrainTask.classification:
            apply_fn = jax.vmap(model.apply, in_axes=(None, 0))

        state = TrainState.create(apply_fn=apply_fn, params=params, tx=optimizer)
        return state

    def make_model(self, nmask: int = 0):
        """Build the model for the current task."""

        if self.config.task == TrainTask.gene_expression:
            assert self.config.n_genes > 0, "n_genes must be set (call make_dataloaders first)"
            model = TahoeForGeneExpression(
                n_cell_lines=self.config.n_cell_lines,
                n_drugs=self.config.n_drugs,
                n_genes=self.config.n_genes,
                n_gene_modules=self.config.n_gene_modules,
                n_cond_tokens=self.config.n_cond_tokens,
                tokdim=self.config.tokdim,
                nheads=self.config.nheads,
                kspace_dim=self.config.kspace_dim,
                hidden_ratio=self.config.hidden_ratio,
                attn_beta_init=self.config.attn_beta_init,
                use_biases_attn=self.config.use_biases_attn,
                use_biases_chn=self.config.use_biases_chn,
                use_biases_norm=self.config.use_biases_norm,
                eps=self.config.eps,
                alpha=self.config.alpha,
                depth=self.config.depth,
                decoder_hidden_expansion=self.config.decoder_hidden_expansion,
                debug=self.config.debug,
            )
            print(f"TahoeForGeneExpression: {self.config.n_gene_modules} gene modules, "
                  f"{self.config.n_cond_tokens} cond tokens/input, "
                  f"tokdim={self.config.tokdim}, depth={self.config.depth}")
            return model

        # Image tasks
        _load_image_imports()
        patcher = Patcher.from_img_shape(self.config.img_shape, self.config.patch_size)
        print("Patcher: ", patcher.n_patches, patcher.kh, patcher.kw)
        backbone_kwargs = dict(
            tokdim=self.config.tokdim,
            nheads=self.config.nheads,
            kspace_dim=self.config.kspace_dim,
            hidden_ratio=self.config.hidden_ratio,
            attn_beta_init=self.config.attn_beta_init,
            use_biases_attn=self.config.use_biases_attn,
            use_biases_chn=self.config.use_biases_chn,
            use_biases_norm=self.config.use_biases_norm,
            eps=self.config.eps,
            alpha=self.config.alpha,
            depth=self.config.depth
        )
        if self.config.task == TrainTask.reconstruction:
            model = MaskedImageForReconstruction.from_backbone_args(
                patcher, nmask, **backbone_kwargs
            )
        elif self.config.task == TrainTask.classification:
            model = MaskedImageForClassification.from_backbone_args(patcher, n_classes=self.config.n_classes, head_type=self.config.head_type, **backbone_kwargs)
        return model


class TrainState(train_state.TrainState):
    # task: TrainTask = TrainTask.reconstruction
    pass


def restore_checkpoint(state, workdir):
    return checkpoints.restore_checkpoint(workdir, state)


def make_local(obj):
    """For distributed pytrees, return the pytree living on the local host"""
    return jax.device_get(jax.tree.map(lambda x: x[0], obj))


def save_checkpoint(state, workdir):
    if jax.process_index() == 0:
        # get train state from the first replica
        state = make_local(state)
        step = int(state.step)
        checkpoints.save_checkpoint(workdir, state, step, keep=3)


## Metric calculations (image tasks only; torch/torchvision imported here to avoid loading them for gene_expression)
def show_predictions(patcher, imgs, nv=16, nrow=None):
    """Turn patchified predictions into image grid."""
    import torch
    from torchvision.utils import make_grid

    imgs = [
        torch.tensor(np.array(imagenet_unnormalize_image(patcher.unpatchify(x[:nv]))))
        for x in imgs  # HWC images
    ]
    if nrow is None:
        nrow = int(np.ceil(np.sqrt(len(imgs[0]))))

    plot_img = make_grid(
        rearrange(imgs, "s b h w c -> b c h (s w)"),
        nrow=nrow,
        normalize=False,
    )
    return plot_img


def img_results_for_logging(patcher, batch, yhat, nv=16, nrow=None):
    """Usage:
    model = ...
    batch = ... #(img, mask, label)
    yhat = ... # prediction from img and mask

    writer = SummaryWriter("text_exp5")
    predgrid = img_results_for_logging(model.patcher, batch, yhat)

    writer.add_image("Preds", predgrid, 0)
    """
    img, mask, label = batch
    img, mask = img[:nv], mask[:nv]
    yhat = yhat[:nv]
    pred_grid = _img_results_for_logging(patcher, img, mask, yhat, nv=nv, nrow=nrow)
    return pred_grid


def _img_results_for_logging(patcher, img, mask, yhat, nv=16, nrow=None):
    img, mask, yhat = img[:nv], mask[:nv], yhat[:nv]
    masked_img_tokens = jnp.einsum(
        "bnchw,bn->bnchw", img, mask != 1
    )  # Show input to model
    reconstructed_patches_only = jnp.einsum(
        "bnchw,bn->bnchw", yhat, mask > 0
    )  # Only show decodings
    given_patches = mask == 0
    new_info = yhat.at[given_patches].set(img[given_patches])
    pred_grid = show_predictions(
        patcher,
        [masked_img_tokens, yhat, reconstructed_patches_only, new_info, img],
        nv=nv,
        nrow=nrow,
    )
    return pred_grid

def gridify_img_results(patcher, imgs, nv=16, nrow=None):
    imgs = [x[:nv] for x in imgs]
    # masked_img_tokens = jnp.einsum(
    #     "bnchw,bn->bnchw", img, mask != 1
    # )  # Show input to model
    # reconstructed_patches_only = jnp.einsum(
    #     "bnchw,bn->bnchw", yhat, mask > 0
    # )  # Only show decodings
    # given_patches = mask == 0
    # new_info = yhat.at[given_patches].set(img[given_patches])
    pred_grid = show_predictions(
        patcher,
        imgs,
        nv=nv,
        nrow=nrow,
    )
    return pred_grid

def get_devices(idxs:List[int]):
    dev = jax.devices()
    return [dev[i] for i in idxs]

def _flog(msg: str) -> None:
    """Print with flush so progress is visible when stdout is buffered."""
    print(msg, flush=True)


def _resolve_workdir(workdir: str, config: TrainConfig) -> str:
    """Use an architecture-specific subdir for gene_expression so different configs don't share checkpoints.

    Same (tokdim, nheads, depth, n_gene_modules) → same subdir → resume works.
    Different arch → different subdir → fresh run, no shape mismatch.
    Other tasks use workdir as-is.
    """
    if config.task != TrainTask.gene_expression:
        return workdir
    suffix = (
        f"t{config.tokdim}_h{config.nheads}_d{config.depth}_g{config.n_gene_modules}"
    )
    return str(Path(workdir) / suffix)


def train_and_evaluate(workdir: str, config: TrainConfig) -> TrainState:
    """Execute model training and evaluation loop.

    Args:
        config: Hyperparameter configuration for training and evaluation.
        workdir: Base directory for logs and checkpoints. For gene_expression:
            - If tahoe_data_dir is set, workdir is resolved relative to its
              parent (e.g. .../tahoe100M/h5ad → .../tahoe100M/...) so all runs
              live under the data directory.
            - An architecture-specific subdir is appended (e.g. .../t8_h4_d4_g100).

    Returns:
        Final TrainState.
    """
    # Save under the data directory when running Tahoe gene_expression
    if config.task == TrainTask.gene_expression and config.tahoe_data_dir:
        data_root = Path(config.tahoe_data_dir).resolve().parent
        workdir_path = Path(workdir)
        if not workdir_path.is_absolute():
            workdir = str(data_root / workdir)
    workdir = _resolve_workdir(workdir, config)
    _flog("train_and_evaluate: entry (JAX device check next)...")
    _flog(f"{jax.device_count()} available devices: {jax.devices()}")
    _flog(f"Each node has {jax.local_device_count()} available devices")
    _flog(f"Training model in `{workdir}` with config: {config}")

    # --- wandb init (host-0 only, non-blocking) ---
    wb = _get_wandb()
    wandb_enabled = (config.use_wandb or config.wandb_project is not None) and jax.process_index() == 0
    if wb is not None and wandb_enabled:
        project = config.wandb_project or "energy-transformer"
        wb.init(
            project=project,
            entity=config.wandb_entity,
            name=config.wandb_run_name,
            config=config.to_dict(),
            dir=workdir,
            reinit=True,
        )
        print(f"wandb run: {wb.run.url}")
    else:
        if config.use_wandb or config.wandb_project is not None:
            print("wandb logging disabled (not host-0 or wandb not installed)")

    _flog("train_and_evaluate: creating Trainer...")
    trainer = Trainer(config)

    # --- Data ---
    _flog("train_and_evaluate: loading data (make_dataloaders)...")
    train_loader, val_loader = trainer.make_dataloaders()
    _flog("train_and_evaluate: data loaders ready.")

    steps_per_epoch = len(train_loader)
    if config.task == TrainTask.gene_expression and steps_per_epoch == 0:
        # scDataset uses IterableDataset; len() may return 0.
        # Compute from known dataset size instead.
        n_train = len(trainer._tahoe_dm.train_indices)
        steps_per_epoch = max(1, n_train // config.tahoe_batch_size)
        _flog(f"  steps_per_epoch (computed from {n_train} cells / bs {config.tahoe_batch_size}): {steps_per_epoch}")
    _flog(f"  steps_per_epoch={steps_per_epoch}, num_epochs={config.num_epochs}, "
          f"total_steps={config.num_epochs * steps_per_epoch}")
    learning_rate_fn, opt = trainer.make_optimizer(steps_per_epoch=steps_per_epoch)

    # --- Model ---
    rng = jax.random.PRNGKey(config.seed)

    if config.task == TrainTask.gene_expression:
        _flog("train_and_evaluate: creating gene-expression (Tahoe) model...")
        model = trainer.make_model()

    elif config.task == TrainTask.reconstruction:
        print("Creating reconstruction model...")
        for batch in val_loader():
            img, mask, label = batch
            break
        nmask = (mask > 0).sum(-1)[0]
        model = trainer.make_model(nmask)

    elif config.task == TrainTask.classification:
        if config.cls_from_ckpt is not None:
            from_ckpt = config.cls_from_ckpt
            print(f"Loading classification model from `{from_ckpt}`")
            model, params = cls_task_load_pretrained_checkpoint(
                rng, from_ckpt, n_classes=config.n_classes,
                img_shape=config.img_shape, patch_size=config.patch_size,
                head_type=config.head_type,
            )
            params = params["params"]
        else:
            print("Creating classification model from scratch")
            model = trainer.make_model(0)

    state = trainer.create_train_state(rng, model, opt)

    # --- Debug: param count and structure ---
    if config.debug:
        param_count = sum(p.size for p in jax.tree_util.tree_leaves(state.params))
        print(f"[DEBUG] Total trainable parameters: {param_count:,}")
        param_shapes = jax.tree.map(lambda p: p.shape, state.params)
        print(f"[DEBUG] Parameter structure:")
        for path, shape in sorted(
            traverse_util.flatten_dict(param_shapes, sep="/").items()
        ):
            print(f"  {path}: {shape}")

    # --- PCA components for energy score (if needed) ---
    if (
        config.task == TrainTask.gene_expression
        and config.use_pca_energy_loss
        and config.energy_loss_weight > 0.0
    ):
        print(f"Computing PCA ({config.pca_dim} components) from training data for energy score...")
        # Collect a subsample of gene expression from the training loader
        pca_samples = []
        n_pca_cells = 0
        max_pca_cells = 10_000  # subsample cap for efficiency
        for batch_dict in trainer._tahoe_dm.train_dataloader():
            expr = batch_dict["gene_expression"]
            if hasattr(expr, 'toarray'):
                expr = expr.toarray()
            pca_samples.append(np.asarray(expr, dtype=np.float32))
            n_pca_cells += expr.shape[0]
            if n_pca_cells >= max_pca_cells:
                break
        pca_data = np.concatenate(pca_samples, axis=0)[:max_pca_cells]
        components = compute_pca_components(pca_data, n_components=config.pca_dim)
        trainer.pca_components = jnp.array(components)
        print(f"  PCA components shape: {components.shape}")

    # Prediction helper for image tasks
    if config.task != TrainTask.gene_expression:
        @jax.jit
        def predict(params, batch):
            img, mask, label = batch
            return state.apply_fn({"params": params}, img, mask)

    # --- Logger / checkpoint ---
    logger = ExperimentLogger(workdir, keep_best=3).init(
        use_time_dir=False, force_yes=config.force_git_unclean,
    )
    logger.save_hyperparams(config.to_dict())

    if config.no_autoresume:
        print("No autoresume requested. Checking for clean logging directory")
        assert len(list(logger.checkpoint_dir.glob("*"))) == 1, (
            f"{logger.checkpoint_dir} should have no saved checkpoints."
        )
    else:
        print(f"Trying to reload state from {logger.checkpoint_dir}.")
        state = restore_checkpoint(state, logger.checkpoint_dir)

    state = jax_utils.replicate(state, get_devices(jnp.array(trainer.devices)))

    @ft.partial(jax.pmap, axis_name="device")
    def p_train_step(state, batch):
        print("JITTING train step...")
        return trainer.train_step(state, batch, learning_rate_fn=learning_rate_fn)

    @ft.partial(jax.pmap, axis_name="device")
    def p_eval_step(state, batch):
        print("JITTING eval step...")
        return trainer.eval_step(state, batch)

    # --- Training loop ---
    train_metrics = []
    try:
        print(f"Current state has step: ", state.step[0])
        state_step = int(state.step)
    except TypeError:
        state_step = int(make_local(state.step))

    start_epoch = state_step // steps_per_epoch
    print(f"Starting training at epoch {start_epoch}, going to epoch {config.num_epochs}")

    # Minimum effective batch size: after repeats, must be divisible by
    # n_devices so distribute_data works, AND each per-device slice must be
    # divisible by n_repeats for the energy-score reshape.
    _min_batch_divisor = trainer.n_devices * config.n_repeats

    # --- Initial validation (sanity check before training) ---
    _flog("Running initial validation pass (pre-training sanity check)...")
    _init_val_losses: list = []
    _init_val_metrics: dict[str, list] = {}
    for _vb_step, batch in enumerate(
        tqdm(val_loader(), desc="initial validation", unit="batch", leave=False)
    ):
        # Skip undersized tail batch (drop_last=False can yield a partial batch
        # whose size isn't divisible by n_devices * n_repeats).
        eff_bs = batch[0].shape[0] if isinstance(batch, (list, tuple)) else batch.shape[0]
        if eff_bs % _min_batch_divisor != 0:
            continue
        dev_batch = distribute_data(batch, trainer.n_devices)
        if config.task == TrainTask.gene_expression:
            _eval_m, _ = p_eval_step(state, dev_batch)
        else:
            _eval_m = p_eval_step(state, dev_batch)
        _init_val_losses.append(jnp.mean(_eval_m["loss"]))
        for k, v in _eval_m.items():
            _init_val_metrics.setdefault(k, []).append(jnp.mean(v))

    _init_vloss = float(jnp.mean(jnp.stack(_init_val_losses)))
    _init_summary = f"  Initial val loss: {_init_vloss:.4f}"
    for k in ["mae", "nll", "pearson_per_cell", "r2_per_cell", "accuracy"]:
        if k in _init_val_metrics:
            _v = float(jnp.mean(jnp.stack(_init_val_metrics[k])))
            _init_summary += f", {k}={_v:.4f}"
    _flog(_init_summary)
    _flog("Initial validation complete. Starting training...\n")

    for epoch in tqdm(range(start_epoch, config.num_epochs)):
        state_step = int(make_local(state).step)
        logger.writer.add_scalar("epoch", epoch, state_step)

        train_pbar = tqdm(
            train_loader(), desc="training", unit="batch", leave=False,
        )

        for step, batch in enumerate(train_pbar):
            state_step = int(make_local(state).step)

            # --- Debug: log raw batch stats before distribute ---
            if config.debug and step == 0:
                if config.task == TrainTask.gene_expression:
                    _d, _cl, _do, _no, _ge, _ls = batch
                    print(f"[DEBUG] Batch 0 raw shapes: drug_idx={_d.shape}, cell_line_idx={_cl.shape}, "
                          f"dose={_do.shape}, noise={_no.shape}, gene_expr={_ge.shape}, lib_size={_ls.shape}")
                    print(f"[DEBUG] Batch 0 gene_expr: min={_ge.min():.2f}, max={_ge.max():.2f}, "
                          f"mean={_ge.mean():.2f}, nonzero_frac={(_ge != 0).mean():.4f}")
                    print(f"[DEBUG] Batch 0 lib_size: min={_ls.min():.1f}, max={_ls.max():.1f}, "
                          f"mean={_ls.mean():.1f}")
                    print(f"[DEBUG] Batch 0 dose: min={_do.min():.4f}, max={_do.max():.4f}")
                    print(f"[DEBUG] Batch 0 noise: min={_no.min():.4f}, max={_no.max():.4f}")
                    print(f"[DEBUG] Batch 0 drug_idx unique: {np.unique(_d)}, "
                          f"cell_line_idx unique: {np.unique(_cl)}")

            dev_batch = distribute_data(batch, trainer.n_devices)
            state, metrics = p_train_step(state, dev_batch)

            # --- Debug: log metrics + gradient-related info for first few steps ---
            if config.debug and step < 5:
                local_metrics = {k: float(make_local(v)) for k, v in metrics.items() if k != "learning_rate"}
                lr_val = float(make_local(metrics["learning_rate"]))
                print(f"[DEBUG] Epoch {epoch} Step {step}: lr={lr_val:.2e}, metrics={local_metrics}")

            if config.log_every_steps is not None:
                train_metrics.append(metrics)
                if (step + 1) % config.log_every_steps == 0:
                    ploss = jnp.mean(jnp.stack([m["loss"] for m in train_metrics]))
                    logger.writer.add_scalar("train.loss", ploss, state_step)
                    description = f"Epoch={epoch}, Step={step}, loss={ploss}"
                    logger.writer.add_scalar(
                        "train.lr", make_local(metrics["learning_rate"]).item(), state_step,
                    )

                    if config.task == TrainTask.classification:
                        pacc = jnp.mean(jnp.stack([m["accuracy"] for m in train_metrics]))
                        description += f", acc={pacc}"
                        logger.writer.add_scalar("train.acc", pacc, state_step)

                    if config.task == TrainTask.gene_expression:
                        pmae = jnp.mean(jnp.stack([m["mae"] for m in train_metrics]))
                        pnll = jnp.mean(jnp.stack([m["nll"] for m in train_metrics]))
                        description += f", mae={pmae}, nll={pnll}"
                        logger.writer.add_scalar("train.mae", pmae, state_step)
                        logger.writer.add_scalar("train.nll", pnll, state_step)
                        if config.energy_loss_weight > 0.0 and config.n_repeats > 1:
                            pes = jnp.mean(jnp.stack([m["energy_score"] for m in train_metrics]))
                            description += f", es={pes}"
                            logger.writer.add_scalar("train.energy_score", pes, state_step)

                    train_pbar.set_description("Training: ", description)

                    # --- wandb train metrics (non-blocking) ---
                    wandb_payload = {
                        "train/loss": float(ploss),
                        "train/lr": make_local(metrics["learning_rate"]).item(),
                    }
                    if config.task == TrainTask.classification:
                        wandb_payload["train/acc"] = float(pacc)
                    if config.task == TrainTask.gene_expression:
                        wandb_payload["train/mae"] = float(pmae)
                        wandb_payload["train/nll"] = float(pnll)
                        if config.energy_loss_weight > 0.0 and config.n_repeats > 1:
                            wandb_payload["train/energy_score"] = float(pes)
                    _wandb_log(wandb_payload, step=state_step)

                    train_metrics = []

                    # Checkpoint: latest by step (for resume).
                    # gene_expression saves checkpoints per-epoch (after validation), not here.
                    if config.task == TrainTask.reconstruction:
                        logger.flax_save_checkpoint(make_local(state), state_step, -ploss)
                        train_pbar.set_description(f"SAVED checkpoint: {description}")
                    elif config.task == TrainTask.classification:
                        logger.flax_save_checkpoint(make_local(state), state_step, pacc)
                        train_pbar.set_description(f"SAVED checkpoint: {description}")
                    elif config.task == TrainTask.gene_expression:
                        train_pbar.set_description(description)

            # Image reconstruction logging (image tasks only)
            if config.task == TrainTask.reconstruction and (step + 1) % config.img_reconstructions_every == 0:
                batch0 = make_local(dev_batch)
                params0 = make_local(state.params)
                yhat = predict(params0, batch0)
                predgrid = img_results_for_logging(model.backbone.patcher, batch0, yhat)
                logger.writer.add_image("train.reconstructions", predgrid, state_step)

        # --- Validation ---
        val_losses = []
        val_accs = []
        val_maes = []
        val_energy_scores = []
        val_pearsons = []
        val_r2s = []

        # Per-perturbation running sums (memory-efficient — only stores one
        # vector per perturbation instead of all raw predictions).
        from collections import defaultdict
        _n_genes = config.n_genes
        pert_sum_pred: dict[tuple[int, int], np.ndarray] = defaultdict(
            lambda: np.zeros(_n_genes, dtype=np.float64)
        )
        pert_sum_real: dict[tuple[int, int], np.ndarray] = defaultdict(
            lambda: np.zeros(_n_genes, dtype=np.float64)
        )
        pert_count: dict[tuple[int, int], int] = defaultdict(int)
        pert_dose_map: dict[tuple[int, int], float] = {}
        # Raw samples for MMD (capped at _MAX_MMD_SAMPLES per perturbation)
        pert_samples_pred: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        pert_samples_real: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        _pert_n_stored: dict[tuple[int, int], int] = defaultdict(int)

        for test_step, batch in enumerate(
            tqdm(val_loader(), desc="validating", unit="batch", leave=False)
        ):
            # Skip undersized tail batch (same guard as initial validation)
            eff_bs = batch[0].shape[0] if isinstance(batch, (list, tuple)) else batch.shape[0]
            if eff_bs % _min_batch_divisor != 0:
                continue
            state_step = int(make_local(state).step)
            dev_batch = distribute_data(batch, trainer.n_devices)

            if config.task == TrainTask.gene_expression:
                eval_metrics, nb_mean_dev = p_eval_step(state, dev_batch)
            else:
                eval_metrics = p_eval_step(state, dev_batch)

            val_losses.append(jnp.mean(eval_metrics["loss"]))

            if config.task == TrainTask.classification:
                val_accs.append(jnp.mean(eval_metrics["accuracy"]))

            if config.task == TrainTask.gene_expression:
                val_maes.append(jnp.mean(eval_metrics["mae"]))
                val_pearsons.append(jnp.mean(eval_metrics["pearson_per_cell"]))
                val_r2s.append(jnp.mean(eval_metrics["r2_per_cell"]))
                if "energy_score" in eval_metrics:
                    val_energy_scores.append(jnp.mean(eval_metrics["energy_score"]))

                # --- Accumulate per-perturbation sums for epoch-level metrics ---
                drug_idx, cell_line_idx, dose, _noise, gene_expr, _lib = batch
                # Unshard predictions: (n_devices, B/n_dev, n_genes) → (B, n_genes)
                nb_mean_np = np.asarray(jax.device_get(nb_mean_dev)).reshape(-1, _n_genes)
                # Vectorised accumulation per unique perturbation in this batch
                batch_keys = np.stack([drug_idx, cell_line_idx], axis=-1)  # (B, 2)
                unique_keys = np.unique(batch_keys, axis=0)
                for uk in unique_keys:
                    mask = (batch_keys == uk).all(axis=-1)
                    key = (int(uk[0]), int(uk[1]))
                    pred_slice = nb_mean_np[mask]
                    real_slice = gene_expr[mask]
                    pert_sum_pred[key] += pred_slice.astype(np.float64).sum(axis=0)
                    pert_sum_real[key] += real_slice.astype(np.float64).sum(axis=0)
                    pert_count[key] += int(mask.sum())
                    if key not in pert_dose_map:
                        pert_dose_map[key] = float(dose[mask][0])
                    # Store raw samples for MMD (capped)
                    n_stored = _pert_n_stored[key]
                    if n_stored < _MAX_MMD_SAMPLES:
                        n_take = min(pred_slice.shape[0], _MAX_MMD_SAMPLES - n_stored)
                        pert_samples_pred[key].append(pred_slice[:n_take].copy())
                        pert_samples_real[key].append(real_slice[:n_take].copy())
                        _pert_n_stored[key] += n_take

            if config.task == TrainTask.reconstruction and test_step == 0:
                batch0 = make_local(dev_batch)
                param0 = make_local(state.params)
                yhat = predict(param0, batch0)
                predgrid = img_results_for_logging(model.backbone.patcher, batch0, yhat)
                logger.writer.add_image("val.reconstructions", predgrid, state_step)

        vloss = jnp.mean(jnp.stack(val_losses))
        logger.writer.add_scalar("val.loss", vloss, state_step)

        # Best + latest checkpoint (gene_expression saves per-epoch, not per-log-step)
        if config.task == TrainTask.gene_expression:
            logger.save_best_checkpoint(make_local(state), float(-vloss))
            logger.save_latest_checkpoint(make_local(state), state_step)
            _flog(f"  Saved checkpoints (best + latest) at epoch {epoch}, step {state_step}")

        # wandb val payload
        val_wandb = {"val/loss": float(vloss), "epoch": epoch}

        if config.task == TrainTask.classification:
            vacc = jnp.mean(jnp.stack(val_accs))
            logger.writer.add_scalar("val.acc", vacc, state_step)
            val_wandb["val/acc"] = float(vacc)

        if config.task == TrainTask.gene_expression:
            vmae = jnp.mean(jnp.stack(val_maes))
            vpearson = jnp.mean(jnp.stack(val_pearsons))
            vr2 = jnp.mean(jnp.stack(val_r2s))
            logger.writer.add_scalar("val.mae", vmae, state_step)
            logger.writer.add_scalar("val.pearson_per_cell", vpearson, state_step)
            logger.writer.add_scalar("val.r2_per_cell", vr2, state_step)
            val_wandb["val/mae"] = float(vmae)
            val_wandb["val/pearson_per_cell"] = float(vpearson)
            val_wandb["val/r2_per_cell"] = float(vr2)
            desc = (
                f"  Epoch {epoch}: val_loss={vloss:.4f}, val_mae={vmae:.4f}, "
                f"val_pearson={vpearson:.4f}, val_r2={vr2:.4f}"
            )
            if val_energy_scores:
                ves = jnp.mean(jnp.stack(val_energy_scores))
                logger.writer.add_scalar("val.energy_score", ves, state_step)
                val_wandb["val/energy_score"] = float(ves)
                desc += f", val_es={ves:.4f}"

            # --- Perturbation-level metrics (fast, computed on CPU) ---
            pert_metrics = compute_perturbation_metrics(
                pert_sum_pred=dict(pert_sum_pred),
                pert_sum_real=dict(pert_sum_real),
                pert_count=dict(pert_count),
                pert_dose=pert_dose_map,
                pert_samples_pred=dict(pert_samples_pred),
                pert_samples_real=dict(pert_samples_real),
            )
            for mk, mv in pert_metrics.items():
                if isinstance(mv, float) and not np.isnan(mv):
                    logger.writer.add_scalar(f"val.{mk}", mv, state_step)
                    val_wandb[f"val/{mk}"] = mv
            desc += (
                f"\n    [pert-level] pearson_delta={pert_metrics.get('pearson_delta_mean', float('nan')):.4f}, "
                f"cosine_delta={pert_metrics.get('cosine_delta_mean', float('nan')):.4f}, "
                f"mae_delta={pert_metrics.get('mae_delta_mean', float('nan')):.4f}, "
                f"r2_expr={pert_metrics.get('r2_mean_expr', float('nan')):.4f}, "
                f"mmd_delta={pert_metrics.get('mmd_delta_mean', float('nan')):.4f} "
                f"(n_pert={pert_metrics.get('n_perturbations', 0)}, "
                f"n_ctrl={pert_metrics.get('n_control', 0)})"
            )
            # Free raw sample buffers
            del pert_samples_pred, pert_samples_real, _pert_n_stored
            print(desc)

        _wandb_log(val_wandb, step=state_step)

    # --- wandb finish ---
    wb = _get_wandb()
    if wb is not None and wb.run is not None and jax.process_index() == 0:
        wb.finish()

    return state
