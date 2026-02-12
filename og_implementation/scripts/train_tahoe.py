#!/usr/bin/env python3
"""Launch Tahoe gene-expression training with the Energy Transformer.

Paths (e.g. data dir) can be set in a .env file so you don't need to pass them
on the command line. Copy .env.example to .env and set TAHOE_DATA_DIR.

Usage (with .env containing TAHOE_DATA_DIR):
    python scripts/train_tahoe.py llogs/tahoe/debug --debug True

Usage (override .env via CLI):
    python scripts/train_tahoe.py llogs/tahoe/run1 --tahoe_data_dir /path/to/h5ad

All TrainConfig fields are exposed as CLI flags via simple_parsing.
Run ``python scripts/train_tahoe.py --help`` for the full list.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure og_implementation is on the path so "energy_transformer" resolves
_script_dir = Path(__file__).resolve().parent
_og_impl = _script_dir.parent  # og_implementation/
if str(_og_impl) not in sys.path:
    sys.path.insert(0, str(_og_impl))

from dotenv import load_dotenv
load_dotenv()

# Flush stdout so progress is visible when run via uv run / no TTY
def _log(msg: str) -> None:
    print(msg, flush=True)

_log("train_tahoe: script started, parsing args...")

from simple_parsing import ArgumentParser
from energy_transformer.flax_training_unified import (
    TrainConfig,
    TrainTask,
    train_and_evaluate,
)


def main() -> None:
    parser = ArgumentParser(description="Train Energy Transformer on Tahoe scRNA-seq data")
    parser.add_argument(
        "workdir",
        type=str,
        help="Directory for checkpoints, tensorboard logs, and wandb artifacts",
    )
    parser.add_arguments(TrainConfig, dest="config")
    args = parser.parse_args()
    _log("train_tahoe: args parsed.")

    config: TrainConfig = args.config

    # Force gene_expression task
    config.task = TrainTask.gene_expression

    # Resolve data dir from .env if not provided on CLI
    if not config.tahoe_data_dir:
        config.tahoe_data_dir = os.environ.get("TAHOE_DATA_DIR")
    if not config.tahoe_data_dir:
        _log("ERROR: Set TAHOE_DATA_DIR in .env or pass --tahoe_data_dir.")
        sys.exit(1)

    if not os.path.isdir(config.tahoe_data_dir):
        _log(f"ERROR: tahoe_data_dir does not exist: {config.tahoe_data_dir}")
        sys.exit(1)

    # Print summary
    _log("=" * 72)
    _log("Tahoe Gene-Expression Training")
    _log("=" * 72)
    _log(f"  workdir:          {args.workdir}")
    _log(f"  data_dir:         {config.tahoe_data_dir}")  # from .env or --tahoe_data_dir
    _log(f"  tokdim:           {config.tokdim}")
    _log(f"  nheads:           {config.nheads}")
    _log(f"  depth:            {config.depth}")
    _log(f"  n_gene_modules:   {config.n_gene_modules}")
    _log(f"  n_cond_tokens:    {config.n_cond_tokens}")
    _log(f"  n_repeats:        {config.n_repeats}")
    _log(f"  n_top_genes:      {config.n_top_genes or 'all'}")
    _log(f"  tahoe_batch_size: {config.tahoe_batch_size}")
    _log(f"  energy_loss_wt:   {config.energy_loss_weight}")
    _log(f"  pca_energy_loss:  {config.use_pca_energy_loss} (dim={config.pca_dim})")
    _log(f"  debug:            {config.debug}")
    _wandb_status = (config.wandb_project or "energy-transformer") if (config.use_wandb or config.wandb_project) else "disabled"
    _log(f"  wandb:            {_wandb_status}")
    _log(f"  num_epochs:       {config.num_epochs}")
    _log(f"  lr_peak:          {config.lr_peak_value}")
    _log("=" * 72)
    _log("train_tahoe: calling train_and_evaluate()...")

    train_and_evaluate(args.workdir, config)


if __name__ == "__main__":
    main()
