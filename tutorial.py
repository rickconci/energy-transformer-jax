#%%
"""
A minimal working example of Energy Transformer written in JAX and Equinox
"""
import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt

from architecture import (
    ETConfig,
    EnergyLayerNorm,
    EnergyTransformer,
)

# ---------------------------------------------------------------------------
# Logger and output dir
# ---------------------------------------------------------------------------
LOG = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> None:
    """Configure logging to console and optionally to a file."""
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,
    )


if __name__ == "__main__":
    """Only run the following code in interactive mode (VSCode) or as a script."""
    #%%
    setup_logging(log_file=OUTPUT_DIR / "tutorial.log")
    # Suppress JAX backend discovery messages (e.g. TPU when unavailable)
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.WARNING)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    config = ETConfig()
    n_tokens = 11
    nsteps = 150
    alpha = 0.1  # Stepsize

    LOG.info(
        "Config: D=%d, n_tokens=%d, nsteps=%d, alpha=%.3f",
        config.D,
        n_tokens,
        nsteps,
        alpha,
    )

    rng = jr.PRNGKey(0)
    et = EnergyTransformer(rng, config)
    lnorm = EnergyLayerNorm(config.D, use_bias=False)

    def energy(x):
        E1 = lnorm.energy(x)
        g = lnorm.g(x)
        E2 = et.energy(g)
        return E1 + E2

    key, rng = jr.split(rng)
    x = jr.normal(key, (n_tokens, config.D))
    energies: list[float] = []
    xmins: list[float] = []
    xmaxes: list[float] = []
    gdiffs: list[float] = []

    get_energy = jax.jit(jax.value_and_grad(energy))
    gprev = None

    for i in range(nsteps):
        g = lnorm(x)
        if gprev is not None:
            gdiff = float(jnp.max(jnp.abs(g - gprev)))
            gdiffs.append(gdiff)
        gprev = g
        E, dEdg = get_energy(g)
        x = x - alpha * dEdg
        xmaxes.append(float(jnp.max(x)))
        xmins.append(float(jnp.min(x)))
        energies.append(float(E))

    E_initial, E_final = energies[0], energies[-1]
    LOG.info("Energy: initial=%.4f, final=%.4f (Δ=%.4f)", E_initial, E_final, E_final - E_initial)

    # --- Plot 1: Energy over time ---
    fig1, ax1 = plt.subplots()
    ax1.plot(energies)
    ax1.set_xlabel("Time (number of iterations)")
    ax1.set_ylabel("Energy")
    ax1.set_title("ET's energy is a fixed point attractor")
    fig1.tight_layout()
    path_energy = PLOTS_DIR / "energy_fixed_point.png"
    fig1.savefig(path_energy, dpi=150)
    plt.close(fig1)
    LOG.info("Saved plot: %s", path_energy)

    # --- Plot 2: Δg, Xmax, Xmin ---
    fig2, axs = plt.subplots(3, 1)
    axs[0].plot(gdiffs)
    axs[0].set_title(r"$\Delta$ g")
    axs[1].plot(xmaxes)
    axs[1].set_title("Xmax")
    axs[2].plot(xmins)
    axs[2].set_title("Xmin")
    fig2.tight_layout()
    path_dynamics = PLOTS_DIR / "dynamics_delta_g_xmax_xmin.png"
    fig2.savefig(path_dynamics, dpi=150)
    plt.close(fig2)
    LOG.info("Saved plot: %s", path_dynamics)

    # Optional: show in interactive environments (e.g. VSCode)
    # plt.show()