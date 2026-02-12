import jax
import jax.numpy as jnp

def energy_score(X, y, eps=1e-8):
    """
    X: (B, n, d)
    y: (B, d)
    Returns: scalar energy score averaged over batch
    """

    B, n, d = X.shape

    # ----- First term: E ||X - y|| -----

    # squared norms of X: (B, n)
    x_sq = jnp.sum(X * X, axis=-1)

    # squared norms of y: (B, 1)
    y_sq = jnp.sum(y * y, axis=-1, keepdims=True)

    # dot products X · y: (B, n)
    xy = jnp.einsum("bnd,bd->bn", X, y)

    # squared distances: (B, n)
    dist_xy_sq = x_sq + y_sq - 2.0 * xy
    dist_xy_sq = jnp.maximum(dist_xy_sq, 0.0)

    # Euclidean distances
    dist_xy = jnp.sqrt(dist_xy_sq + eps)

    term1 = jnp.mean(dist_xy, axis=1)  # (B,)

    # ----- Second term: E ||X - X'|| -----

    # Gram matrix: (B, n, n)
    G = jnp.einsum("bnd,bmd->bnm", X, X)

    # reshape squared norms for broadcasting
    s_i = x_sq[:, :, None]   # (B, n, 1)
    s_j = x_sq[:, None, :]   # (B, 1, n)

    dist_xx_sq = s_i + s_j - 2.0 * G
    dist_xx_sq = jnp.maximum(dist_xx_sq, 0.0)

    dist_xx = jnp.sqrt(dist_xx_sq + eps)

    term2 = jnp.mean(dist_xx, axis=(1, 2))  # (B,)

    # Energy score per batch
    es = term1 - 0.5 * term2

    return jnp.mean(es)