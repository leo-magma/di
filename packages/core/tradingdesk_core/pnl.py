from __future__ import annotations

import numpy as np


def simulate_portfolio_pnl(
    paths_log_returns: np.ndarray,
    weights: np.ndarray,
    initial_value: float = 1_000_000.0,
) -> dict[str, np.ndarray]:
    """
    paths_log_returns: (n_sims, horizon, n_assets)
    weights: (n_assets,) sum does not have to be 1 (treated as exposures)
    """
    if initial_value <= 0:
        raise ValueError("initial_value must be positive")
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1:
        raise ValueError("weights must be 1D")
    if paths_log_returns.shape[2] != w.shape[0]:
        raise ValueError("weights length must match assets")

    # Convert log returns to simple returns
    simple = np.expm1(paths_log_returns)
    port_simple = (simple * w.reshape(1, 1, -1)).sum(axis=2)

    # Cumulative portfolio value path
    values = np.empty((port_simple.shape[0], port_simple.shape[1] + 1), dtype=float)
    values[:, 0] = initial_value
    for t in range(port_simple.shape[1]):
        values[:, t + 1] = values[:, t] * (1.0 + port_simple[:, t])

    pnl = values[:, -1] - initial_value
    return {"values": values, "pnl": pnl, "port_simple_returns": port_simple}

