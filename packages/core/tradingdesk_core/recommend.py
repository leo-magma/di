from __future__ import annotations

import numpy as np

from tradingdesk_core.risk import var_es_from_pnl


def scale_to_target_var(
    weights: np.ndarray,
    pnl: np.ndarray,
    target_var: float,
    alpha: float = 0.01,
) -> dict[str, object]:
    """
    Recommend a scalar multiplier on exposures so that VaR roughly matches target_var.
    Assumes linear scaling of PnL with exposures.
    """
    if target_var <= 0:
        raise ValueError("target_var must be positive")
    w = np.asarray(weights, dtype=float)
    stats = var_es_from_pnl(pnl=pnl, alpha=alpha)
    current_var = float(stats["var"])
    if current_var <= 0:
        scale = 1.0
    else:
        scale = float(target_var / current_var)
    rec_w = w * scale
    return {
        "scale": scale,
        "current_var": current_var,
        "target_var": float(target_var),
        "alpha": float(alpha),
        "recommended_weights": rec_w,
    }

