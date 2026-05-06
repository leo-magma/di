from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tradingdesk_core.factor_model import fit_single_factor


@dataclass(frozen=True)
class BacktestRow:
    date: pd.Timestamp
    realized_port_ret: float
    predicted_sigma: float
    predicted_var_loss: float
    breach: bool


@dataclass(frozen=True)
class BacktestSummary:
    n: int
    breach_rate: float
    avg_pred_sigma: float
    avg_realized_abs: float


def rolling_factor_var_backtest(
    asset_returns: pd.DataFrame,
    factor_returns: pd.Series,
    weights: np.ndarray,
    window: int = 252,
    alpha: float = 0.01,
) -> tuple[pd.DataFrame, BacktestSummary]:
    """
    Rolling backtest of 1-step ahead Normal-VaR using a single-factor model.

    At each time t, fit model on [t-window, t-1], forecast sigma for portfolio return at t,
    compare realized return at t to predicted VaR.
    """
    if asset_returns is None or asset_returns.empty:
        raise ValueError("asset_returns is empty")
    if factor_returns is None or factor_returns.empty:
        raise ValueError("factor_returns is empty")
    if window < 60:
        raise ValueError("window must be >= 60")

    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.shape[0] != asset_returns.shape[1]:
        raise ValueError("weights must be 1D and match assets columns")

    df = asset_returns.join(factor_returns.rename("factor"), how="inner").dropna(how="any")
    if len(df) <= window:
        raise ValueError("Not enough history for rolling backtest")

    from scipy.stats import norm

    z = float(norm.ppf(alpha))  # negative
    rows: list[BacktestRow] = []

    dates = df.index
    for i in range(window, len(df)):
        train = df.iloc[i - window : i]
        test = df.iloc[i]

        res = fit_single_factor(train[asset_returns.columns], train["factor"])

        # portfolio variance decomposition under factor model
        b = res.beta.to_numpy(dtype=float)
        resid = res.resid_var.to_numpy(dtype=float)
        fvar = float(res.factor_var)

        port_var = (w @ (np.outer(b, b) * fvar) @ w) + (w @ (np.diag(resid) @ w))
        sigma = float(np.sqrt(max(port_var, 0.0)))
        var_loss = max(0.0, -z * sigma)

        realized = float(np.dot(w, test[asset_returns.columns].to_numpy(dtype=float)))
        breach = realized < -var_loss
        rows.append(
            BacktestRow(
                date=pd.Timestamp(dates[i]),
                realized_port_ret=realized,
                predicted_sigma=sigma,
                predicted_var_loss=var_loss,
                breach=bool(breach),
            )
        )

    out = pd.DataFrame([r.__dict__ for r in rows]).set_index("date")
    n = int(len(out))
    breach_rate = float(out["breach"].mean()) if n else float("nan")
    summary = BacktestSummary(
        n=n,
        breach_rate=breach_rate,
        avg_pred_sigma=float(out["predicted_sigma"].mean()) if n else float("nan"),
        avg_realized_abs=float(np.mean(np.abs(out["realized_port_ret"].to_numpy()))) if n else float("nan"),
    )
    return out, summary

