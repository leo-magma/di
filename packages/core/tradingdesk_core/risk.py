from __future__ import annotations

import numpy as np


def var_es_from_pnl(pnl: np.ndarray, alpha: float = 0.01) -> dict[str, float]:
    """
    pnl: array of terminal PnL (positive=profit, negative=loss).
    Returns VaR/ES as positive loss numbers.
    """
    x = np.asarray(pnl, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("pnl is empty")
    if not (0 < alpha < 0.5):
        raise ValueError("alpha must be in (0, 0.5)")

    q = np.quantile(x, alpha)
    var_loss = max(0.0, -float(q))
    tail = x[x <= q]
    es_loss = max(0.0, -float(tail.mean())) if tail.size else var_loss
    return {"var": var_loss, "es": es_loss, "alpha": float(alpha)}


def max_drawdown(values: np.ndarray) -> float:
    """
    values: 1D array of portfolio values over time.
    Returns max drawdown as positive fraction (e.g. 0.2 for -20%).
    """
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or v.size < 2:
        raise ValueError("values must be 1D with at least 2 points")
    peak = np.maximum.accumulate(v)
    dd = 1.0 - (v / peak)
    return float(np.nanmax(dd))


def max_drawdown_sims(values_paths: np.ndarray) -> np.ndarray:
    """
    values_paths: (n_sims, horizon+1)
    Returns array (n_sims,) of max drawdown fractions.
    """
    vp = np.asarray(values_paths, dtype=float)
    if vp.ndim != 2:
        raise ValueError("values_paths must be 2D")
    out = np.empty(vp.shape[0], dtype=float)
    for i in range(vp.shape[0]):
        out[i] = max_drawdown(vp[i])
    return out

