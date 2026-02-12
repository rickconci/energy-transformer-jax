"""Tahoe Energy Transformer: conditional generative model for gene expression.

Architecture
------------
1. **Condition Embedding**: cell_line, drug (categorical via nn.Embed) and
   dose, noise (continuous via Dense) each produce ``n_cond_tokens`` vectors
   of dimension ``tokdim``.  Concatenated: ``(4 * n_cond_tokens, tokdim)``.
2. **Cross-Attention**: 100 learnable *gene-module* tokens attend to the
   condition tokens, producing ``(n_gene_modules, tokdim)``.
3. **Energy Transformer**: the gene-module tokens undergo ``depth`` steps of
   Hopfield energy-gradient descent (reusing ``HopfieldTransformer``).
4. **NB Decoder**: each set of gene-module tokens is flattened and projected
   to Negative-Binomial parameters ``(n_genes, 2)`` — scale-logits and
   log-dispersion — yielding ``nb_mean`` and ``nb_dispersion`` per cell.

The forward pass is repeated ``n_repeats`` times per cell (different noise
each time), giving ``(B, n_repeats, n_genes)`` NB parameters.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn
from einops import rearrange

from energy_transformer.flax_core import (
    EnergyLayerNorm,
    HopfieldTransformer,
)


# ---------------------------------------------------------------------------
# Negative-Binomial helpers (JAX)
# ---------------------------------------------------------------------------


def nb_log_prob(
    x: jnp.ndarray,
    mu: jnp.ndarray,
    theta: jnp.ndarray,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """Log-probability of Negative Binomial(mu, theta).

    Parameterisation follows scvi-tools: ``mu`` is the mean, ``theta`` is the
    *inverse dispersion* (higher theta → lower variance).

    Args:
        x: Observed counts.  Shape ``(..., n_genes)``.
        mu: Predicted mean.  Shape ``(..., n_genes)``.
        theta: Inverse dispersion.  Shape ``(..., n_genes)``.
        eps: Small constant for numerical stability.

    Returns:
        Log-probability, same shape as inputs.
    """
    log_theta_mu = jnp.log(theta + mu + eps)
    return (
        jax.lax.lgamma(x + theta)
        - jax.lax.lgamma(theta)
        - jax.lax.lgamma(x + 1.0)
        + theta * (jnp.log(theta + eps) - log_theta_mu)
        + x * (jnp.log(mu + eps) - log_theta_mu)
    )


def nb_nll_loss(
    x: jnp.ndarray,
    mu: jnp.ndarray,
    theta: jnp.ndarray,
) -> jnp.ndarray:
    """Mean Negative Binomial negative-log-likelihood.

    Args:
        x: Observed counts ``(n_genes,)`` or ``(B, n_genes)``.
        mu: Predicted mean, same shape.
        theta: Inverse dispersion, same shape.

    Returns:
        Scalar loss.
    """
    return -nb_log_prob(x, mu, theta).mean()


# ---------------------------------------------------------------------------
# Condition Embedding
# ---------------------------------------------------------------------------


class ConditionEmbedding(nn.Module):
    """Embed the four experimental conditions into token sequences.

    Categorical inputs (cell_line, drug) use ``nn.Embed``; continuous inputs
    (dose, noise) use a learned ``Dense`` projection.  Each input produces
    ``n_cond_tokens`` vectors of dimension ``tokdim``.

    Attributes:
        n_cell_lines: Number of distinct cell lines.
        n_drugs: Number of distinct drugs.
        tokdim: Token dimension.
        n_cond_tokens: Tokens produced per condition (default 32).
        param_dtype: Parameter dtype.
    """

    n_cell_lines: int
    n_drugs: int
    tokdim: int = 768
    n_cond_tokens: int = 32
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(
        self,
        cell_line_idx: jnp.ndarray,  # () int32
        drug_idx: jnp.ndarray,       # () int32
        dose: jnp.ndarray,           # () float32
        noise: jnp.ndarray,          # () float32
    ) -> jnp.ndarray:
        """Produce condition token sequence.

        Args:
            cell_line_idx: Integer cell-line index (scalar).
            drug_idx: Integer drug index (scalar).
            dose: Concentration scalar.
            noise: Random number scalar.

        Returns:
            Condition tokens of shape ``(4 * n_cond_tokens, tokdim)``.
        """
        flat_dim = self.n_cond_tokens * self.tokdim

        # Categorical embeddings
        cell_tok = nn.Embed(
            num_embeddings=self.n_cell_lines,
            features=flat_dim,
            dtype=self.param_dtype,
            name="cell_line_embed",
        )(cell_line_idx)  # (flat_dim,)
        cell_tok = rearrange(cell_tok, "(n d) -> n d", n=self.n_cond_tokens)

        drug_tok = nn.Embed(
            num_embeddings=self.n_drugs,
            features=flat_dim,
            dtype=self.param_dtype,
            name="drug_embed",
        )(drug_idx)  # (flat_dim,)
        drug_tok = rearrange(drug_tok, "(n d) -> n d", n=self.n_cond_tokens)

        # Continuous projections  (scalar → flat_dim → reshape)
        dose_in = jnp.atleast_1d(dose)  # (1,)
        dose_tok = nn.Dense(
            flat_dim, param_dtype=self.param_dtype, name="dose_proj",
        )(dose_in)  # (flat_dim,)
        dose_tok = rearrange(dose_tok, "(n d) -> n d", n=self.n_cond_tokens)

        noise_in = jnp.atleast_1d(noise)  # (1,)
        noise_tok = nn.Dense(
            flat_dim, param_dtype=self.param_dtype, name="noise_proj",
        )(noise_in)  # (flat_dim,)
        noise_tok = rearrange(noise_tok, "(n d) -> n d", n=self.n_cond_tokens)

        # Concatenate: (4 * n_cond_tokens, tokdim)
        return jnp.concatenate([cell_tok, drug_tok, dose_tok, noise_tok], axis=0)


# ---------------------------------------------------------------------------
# Cross-Attention
# ---------------------------------------------------------------------------


class CrossAttention(nn.Module):
    """Standard multi-head cross-attention.

    Queries attend to key-value pairs from a separate sequence.

    Attributes:
        tokdim: Token dimension.
        nheads: Number of attention heads.
        param_dtype: Parameter dtype.
    """

    tokdim: int = 768
    nheads: int = 12
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(
        self,
        queries: jnp.ndarray,      # (N_q, tokdim)
        keys_values: jnp.ndarray,   # (N_kv, tokdim)
    ) -> jnp.ndarray:
        """Run cross-attention.

        Args:
            queries: Query token sequence ``(N_q, tokdim)``.
            keys_values: Key/value token sequence ``(N_kv, tokdim)``.

        Returns:
            Updated query tokens ``(N_q, tokdim)``.
        """
        head_dim = self.tokdim // self.nheads

        # Linear projections
        Q = nn.Dense(self.tokdim, param_dtype=self.param_dtype, name="Wq")(queries)
        K = nn.Dense(self.tokdim, param_dtype=self.param_dtype, name="Wk")(keys_values)
        V = nn.Dense(self.tokdim, param_dtype=self.param_dtype, name="Wv")(keys_values)

        # Reshape to multi-head: (nheads, seq, head_dim)
        Q = rearrange(Q, "n (h d) -> h n d", h=self.nheads)
        K = rearrange(K, "n (h d) -> h n d", h=self.nheads)
        V = rearrange(V, "n (h d) -> h n d", h=self.nheads)

        # Scaled dot-product attention
        scale = head_dim ** -0.5
        attn_logits = jnp.einsum("hqd,hkd->hqk", Q, K) * scale
        attn_weights = jax.nn.softmax(attn_logits, axis=-1)

        # Weighted sum of values
        out = jnp.einsum("hqk,hkd->hqd", attn_weights, V)
        out = rearrange(out, "h n d -> n (h d)")

        # Output projection
        out = nn.Dense(self.tokdim, param_dtype=self.param_dtype, name="Wo")(out)
        return out


# ---------------------------------------------------------------------------
# Tahoe Backbone
# ---------------------------------------------------------------------------


class TahoeBackbone(nn.Module):
    """Condition → cross-attn → Energy Transformer backbone.

    The backbone:
      1. Embeds the four conditions into 4 * ``n_cond_tokens`` tokens.
      2. Lets 100 learnable *gene-module* tokens cross-attend to conditions.
      3. Adds positional embeddings.
      4. Iterates ``depth`` steps of energy-gradient descent
         (``HopfieldTransformer``).

    Attributes:
        n_cell_lines: Number of cell lines (for embedding table).
        n_drugs: Number of drugs (for embedding table).
        n_gene_modules: Number of learnable gene-module tokens (default 100).
        n_cond_tokens: Condition tokens per input (default 32).
        tokdim: Token dimension.
        nheads: Number of attention heads.
        kspace_dim: Key-space dimension in the Hopfield block.
        hidden_ratio: CHN hidden-layer expansion ratio.
        attn_beta_init: Optional initial beta for energy attention.
        use_biases_attn: Biases in energy attention projections.
        use_biases_chn: Biases in the CHN energy term.
        use_biases_norm: Biases in EnergyLayerNorm.
        eps: LayerNorm epsilon.
        alpha: Step size of energy gradient descent.
        depth: Number of energy iterations.
        debug: If True, emit jax.debug.print statements.
        param_dtype: Parameter dtype.
    """

    n_cell_lines: int
    n_drugs: int
    n_gene_modules: int = 100
    n_cond_tokens: int = 32
    tokdim: int = 768
    nheads: int = 12
    kspace_dim: int = 64
    hidden_ratio: float = 4.0
    attn_beta_init: Optional[float] = None
    use_biases_attn: bool = False
    use_biases_chn: bool = False
    use_biases_norm: bool = True
    eps: float = 1e-05
    alpha: float = 0.1
    depth: int = 12
    debug: bool = False
    param_dtype: Any = jnp.float32

    def setup(self) -> None:
        self.cond_embed = ConditionEmbedding(
            n_cell_lines=self.n_cell_lines,
            n_drugs=self.n_drugs,
            tokdim=self.tokdim,
            n_cond_tokens=self.n_cond_tokens,
            param_dtype=self.param_dtype,
        )

        self.cross_attn = CrossAttention(
            tokdim=self.tokdim,
            nheads=self.nheads,
            param_dtype=self.param_dtype,
        )

        # Learnable gene-module tokens (shared across the batch)
        self.gene_modules = self.param(
            "gene_modules",
            nn.initializers.normal(0.02),
            (self.n_gene_modules, self.tokdim),
            self.param_dtype,
        )

        # Positional embeddings for gene-module tokens (post cross-attention)
        self.pos_embed = self.param(
            "pos_embed",
            nn.initializers.normal(0.002),
            (self.n_gene_modules, self.tokdim),
            self.param_dtype,
        )

        # Energy Transformer block (reused from flax_core)
        self.block = HopfieldTransformer(
            tokdim=self.tokdim,
            nheads=self.nheads,
            kspace_dim=self.kspace_dim,
            hidden_ratio=self.hidden_ratio,
            attn_beta_init=self.attn_beta_init,
            use_biases_attn=self.use_biases_attn,
            use_biases_chn=self.use_biases_chn,
            param_dtype=self.param_dtype,
        )

        self.norm = EnergyLayerNorm(
            self.tokdim,
            param_dtype=self.param_dtype,
            use_bias=self.use_biases_norm,
            eps=self.eps,
        )

    def __call__(
        self,
        cell_line_idx: jnp.ndarray,  # () int32
        drug_idx: jnp.ndarray,       # () int32
        dose: jnp.ndarray,           # () float32
        noise: jnp.ndarray,          # () float32
    ) -> jnp.ndarray:
        """Forward pass for a single sample.

        Args:
            cell_line_idx: Integer cell-line index (scalar).
            drug_idx: Integer drug index (scalar).
            dose: Concentration in uM (scalar).
            noise: Random number in [0, 1] (scalar).

        Returns:
            Gene-module tokens ``(n_gene_modules, tokdim)`` after energy
            iterations.
        """
        if self.debug:
            jax.debug.print("[Backbone] inputs: cell={c}, drug={d}, dose={do:.4f}, noise={n:.4f}",
                            c=cell_line_idx, d=drug_idx, do=dose, n=noise)

        # 1. Embed conditions → (4 * n_cond_tokens, tokdim)
        cond_tokens = self.cond_embed(cell_line_idx, drug_idx, dose, noise)

        if self.debug:
            jax.debug.print("[Backbone] cond_tokens shape={s}, mean={m:.6f}, std={sd:.6f}, min={mn:.6f}, max={mx:.6f}",
                            s=cond_tokens.shape, m=jnp.mean(cond_tokens),
                            sd=jnp.std(cond_tokens), mn=jnp.min(cond_tokens), mx=jnp.max(cond_tokens))

        # 2. Cross-attention: gene modules attend to conditions
        #    Q = gene_modules (n_gene_modules, tokdim)
        #    K, V = cond_tokens (4 * n_cond_tokens, tokdim)
        x = self.cross_attn(self.gene_modules, cond_tokens)

        if self.debug:
            jax.debug.print("[Backbone] post cross-attn shape={s}, mean={m:.6f}, std={sd:.6f}, has_nan={nan}",
                            s=x.shape, m=jnp.mean(x), sd=jnp.std(x),
                            nan=jnp.any(jnp.isnan(x)))

        # 3. Add positional embeddings
        x = x + self.pos_embed

        # 4. Energy Transformer iterations
        for i in range(self.depth):
            g = self.norm(x)
            _e, update = self.block.energy_and_grad(g)
            x = x - self.alpha * update

            if self.debug:
                jax.debug.print("[Backbone] iter {i}/{d}: energy={e:.4f}, |update|={u:.6f}, x_mean={m:.6f}, x_std={sd:.6f}, has_nan={nan}",
                                i=i, d=self.depth, e=_e, u=jnp.linalg.norm(update),
                                m=jnp.mean(x), sd=jnp.std(x), nan=jnp.any(jnp.isnan(x)))

        return x  # (n_gene_modules, tokdim)


# ---------------------------------------------------------------------------
# NB Decoder
# ---------------------------------------------------------------------------


class NBDecoder(nn.Module):
    """Decode gene-module tokens into Negative-Binomial parameters.

    Flattens ``(n_gene_modules, tokdim)`` → MLP → ``(n_genes, 2)`` where
    channel 0 gives ``px_scale_logits`` and channel 1 gives raw dispersion
    (passed through softplus externally).

    Attributes:
        n_genes: Number of output genes.
        n_gene_modules: Number of gene-module tokens.
        tokdim: Token dimension.
        hidden_expansion: Hidden layer size = n_gene_modules * tokdim * factor.
        param_dtype: Parameter dtype.
    """

    n_genes: int
    n_gene_modules: int = 100
    tokdim: int = 768
    hidden_expansion: int = 2
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(
        self,
        gene_programs: jnp.ndarray,  # (n_gene_modules, tokdim)
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Decode gene-module tokens to NB parameters.

        Args:
            gene_programs: Gene-module token output ``(n_gene_modules, tokdim)``.

        Returns:
            Tuple of:
                - ``px_scale``: gene proportions ``(n_genes,)`` (sums to 1).
                - ``nb_dispersion``: inverse dispersion ``(n_genes,)`` (positive).
        """
        flat_dim = self.n_gene_modules * self.tokdim
        hidden_dim = flat_dim * self.hidden_expansion

        x = gene_programs.reshape(-1)  # (flat_dim,)
        x = nn.Dense(hidden_dim, param_dtype=self.param_dtype, name="fc1")(x)
        x = nn.gelu(x)
        x = nn.Dense(self.n_genes * 2, param_dtype=self.param_dtype, name="fc2")(x)
        x = x.reshape(self.n_genes, 2)

        px_scale_logits = x[:, 0]
        px_scale = jax.nn.softmax(px_scale_logits)          # (n_genes,) sums to 1
        nb_dispersion = jax.nn.softplus(x[:, 1])            # (n_genes,) positive

        return px_scale, nb_dispersion


# ---------------------------------------------------------------------------
# Full Model: TahoeForGeneExpression
# ---------------------------------------------------------------------------


class TahoeForGeneExpression(nn.Module):
    """Energy Transformer conditioned on (drug, cell_line, dose, noise)
    that predicts gene expression via a Negative-Binomial likelihood.

    For a single sample the backbone produces ``(n_gene_modules, tokdim)``
    gene-program tokens.  These are decoded into NB parameters per gene.
    The forward pass is vmapped over the batch externally.

    Attributes:
        n_cell_lines: Number of cell lines.
        n_drugs: Number of drugs.
        n_genes: Number of genes.
        n_gene_modules: Gene-module tokens (default 100).
        n_cond_tokens: Condition tokens per input (default 32).
        tokdim: Token dimension.
        nheads: Attention heads.
        kspace_dim: Key-space dim for Hopfield block.
        hidden_ratio: CHN expansion.
        attn_beta_init: Energy attention beta.
        use_biases_attn: Biases in energy attention.
        use_biases_chn: Biases in CHN.
        use_biases_norm: Biases in LayerNorm.
        eps: LayerNorm epsilon.
        alpha: Energy gradient step size.
        depth: Energy iteration depth.
        decoder_hidden_expansion: MLP expansion in decoder.
        param_dtype: Parameter dtype.
    """

    n_cell_lines: int
    n_drugs: int
    n_genes: int
    n_gene_modules: int = 100
    n_cond_tokens: int = 32
    tokdim: int = 768
    nheads: int = 12
    kspace_dim: int = 64
    hidden_ratio: float = 4.0
    attn_beta_init: Optional[float] = None
    use_biases_attn: bool = False
    use_biases_chn: bool = False
    use_biases_norm: bool = True
    eps: float = 1e-05
    alpha: float = 0.1
    depth: int = 12
    decoder_hidden_expansion: int = 2
    debug: bool = False
    param_dtype: Any = jnp.float32

    def setup(self) -> None:
        self.backbone = TahoeBackbone(
            n_cell_lines=self.n_cell_lines,
            n_drugs=self.n_drugs,
            n_gene_modules=self.n_gene_modules,
            n_cond_tokens=self.n_cond_tokens,
            tokdim=self.tokdim,
            nheads=self.nheads,
            kspace_dim=self.kspace_dim,
            hidden_ratio=self.hidden_ratio,
            attn_beta_init=self.attn_beta_init,
            use_biases_attn=self.use_biases_attn,
            use_biases_chn=self.use_biases_chn,
            use_biases_norm=self.use_biases_norm,
            eps=self.eps,
            alpha=self.alpha,
            depth=self.depth,
            debug=self.debug,
            param_dtype=self.param_dtype,
        )

        self.decoder = NBDecoder(
            n_genes=self.n_genes,
            n_gene_modules=self.n_gene_modules,
            tokdim=self.tokdim,
            hidden_expansion=self.decoder_hidden_expansion,
            param_dtype=self.param_dtype,
        )

    def __call__(
        self,
        cell_line_idx: jnp.ndarray,  # () int32
        drug_idx: jnp.ndarray,       # () int32
        dose: jnp.ndarray,           # () float32
        noise: jnp.ndarray,          # () float32
        observed_lib_size: jnp.ndarray,  # () float32
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Forward pass for a single sample.

        Args:
            cell_line_idx: Integer cell-line index (scalar).
            drug_idx: Integer drug index (scalar).
            dose: Concentration in uM (scalar).
            noise: Random number in [0, 1] (scalar).
            observed_lib_size: Library size (total counts) of the cell (scalar).

        Returns:
            Tuple of:
                - ``nb_mean``: predicted mean ``(n_genes,)``.
                - ``nb_dispersion``: inverse dispersion ``(n_genes,)``.
                - ``px_scale``: gene proportions ``(n_genes,)``.
        """
        # Backbone: conditions → gene-module tokens
        gene_programs = self.backbone(
            cell_line_idx, drug_idx, dose, noise,
        )  # (n_gene_modules, tokdim)

        if self.debug:
            jax.debug.print("[Model] backbone output: mean={m:.6f}, std={sd:.6f}, has_nan={nan}",
                            m=jnp.mean(gene_programs), sd=jnp.std(gene_programs),
                            nan=jnp.any(jnp.isnan(gene_programs)))

        # Decode into NB parameters
        px_scale, nb_dispersion = self.decoder(gene_programs)

        if self.debug:
            jax.debug.print("[Decoder] px_scale: min={mn:.8f}, max={mx:.8f}, sum={s:.4f}, has_nan={nan}",
                            mn=jnp.min(px_scale), mx=jnp.max(px_scale),
                            s=jnp.sum(px_scale), nan=jnp.any(jnp.isnan(px_scale)))
            jax.debug.print("[Decoder] nb_dispersion: min={mn:.4f}, max={mx:.4f}, mean={m:.4f}, has_nan={nan}",
                            mn=jnp.min(nb_dispersion), mx=jnp.max(nb_dispersion),
                            m=jnp.mean(nb_dispersion), nan=jnp.any(jnp.isnan(nb_dispersion)))
            jax.debug.print("[Decoder] observed_lib_size={lib:.1f}",
                            lib=observed_lib_size)

        # Scale proportions by library size to get predicted counts
        nb_mean = px_scale * observed_lib_size

        if self.debug:
            jax.debug.print("[Model] nb_mean: min={mn:.4f}, max={mx:.4f}, sum={s:.1f}, has_nan={nan}",
                            mn=jnp.min(nb_mean), mx=jnp.max(nb_mean),
                            s=jnp.sum(nb_mean), nan=jnp.any(jnp.isnan(nb_mean)))

        return nb_mean, nb_dispersion, px_scale
