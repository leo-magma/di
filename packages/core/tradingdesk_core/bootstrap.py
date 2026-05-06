from __future__ import annotations

import numpy as np
import pandas as pd


def block_bootstrap_paths(
    returns: pd.DataFrame,
    horizon_days: int,
    n_sims: int,
    block_size: int = 5,
    seed: int | None = None,
) -> np.ndarray:
    """
    Block bootstrap on multivariate returns.

    Returns array of shape (n_sims, horizon_days, n_assets) in the same column order as `returns`.
    """
    if returns is None or returns.empty:
        raise ValueError("returns is empty")
    if horizon_days <= 0 or n_sims <= 0:
        raise ValueError("horizon_days and n_sims must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    r = returns.dropna(how="any").to_numpy(dtype=float)
    n_obs, n_assets = r.shape
    if n_obs < block_size:
        raise ValueError("Not enough observations for the requested block_size")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(horizon_days / block_size))

    paths = np.empty((n_sims, horizon_days, n_assets), dtype=float)
    for s in range(n_sims):
        idx = rng.integers(0, n_obs - block_size + 1, size=n_blocks)
        blocks = np.vstack([r[i : i + block_size] for i in idx])
        paths[s] = blocks[:horizon_days]
    return paths

