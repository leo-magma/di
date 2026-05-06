from __future__ import annotations

import numpy as np


def apply_vol_up(paths: np.ndarray, vol_mult: float = 1.5) -> np.ndarray:
    if vol_mult <= 0:
        raise ValueError("vol_mult must be positive")
    return paths * vol_mult


def apply_correlation_break(paths: np.ndarray, corr_mult: float = 1.25) -> np.ndarray:
    """
    Simple stress: increase cross-asset correlation by blending each asset with the cross-sectional mean.
    corr_mult>1 pushes assets to move together.
    """
    if corr_mult < 1.0:
        raise ValueError("corr_mult must be >= 1")
    mean = paths.mean(axis=2, keepdims=True)
    alpha = min(0.95, 1.0 - 1.0 / corr_mult)
    return (1 - alpha) * paths + alpha * mean


def apply_user_defined_market_shock(paths: np.ndarray, market_col: int, shock_return: float) -> np.ndarray:
    """
    Apply one-day shock to a chosen column (e.g., market index proxy).
    shock_return is simple return, e.g. -0.05 for -5%.
    """
    out = paths.copy()
    out[:, 0, market_col] = np.log(1.0 + shock_return)
    return out


def apply_historical_shock(paths: np.ndarray, shock_log_return: float) -> np.ndarray:
    """Apply one-day shock to all assets on day 1."""
    out = paths.copy()
    out[:, 0, :] = shock_log_return
    return out

