from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorModelResult:
    """
    r_asset(t) = alpha + beta * r_factor(t) + eps
    Returns are log-returns.
    """

    alpha: pd.Series  # asset -> alpha
    beta: pd.Series  # asset -> beta (single factor)
    resid_var: pd.Series  # asset -> var(eps)
    factor_var: float  # var(factor)
    aligned_n: int


def fit_single_factor(
    asset_returns: pd.DataFrame,
    factor_returns: pd.Series,
) -> FactorModelResult:
    """
    asset_returns: DataFrame indexed by date, columns=assets, values=log returns.
    factor_returns: Series indexed by date, values=log returns.
    """
    if asset_returns is None or asset_returns.empty:
        raise ValueError("asset_returns is empty")
    if factor_returns is None or factor_returns.empty:
        raise ValueError("factor_returns is empty")

    df = asset_returns.copy()
    f = factor_returns.rename("factor").to_frame()
    merged = df.join(f, how="inner").dropna(how="any")
    if merged.empty or len(merged) < 60:
        raise ValueError("Not enough overlapping history for factor fit (need ~60+ days).")

    y = merged[df.columns].to_numpy(dtype=float)  # (n, m)
    x = merged["factor"].to_numpy(dtype=float).reshape(-1, 1)  # (n, 1)

    # OLS with intercept: y = a + b*x + e
    X = np.concatenate([np.ones((x.shape[0], 1)), x], axis=1)  # (n, 2)
    XtX_inv = np.linalg.inv(X.T @ X)
    coef = XtX_inv @ (X.T @ y)  # (2, m)
    a = coef[0, :]
    b = coef[1, :]

    y_hat = X @ coef  # (n, m)
    resid = y - y_hat
    resid_var = resid.var(axis=0, ddof=2)
    factor_var = float(x.var(ddof=1))

    alpha = pd.Series(a, index=df.columns, name="alpha")
    beta = pd.Series(b, index=df.columns, name="beta")
    resid_var_s = pd.Series(resid_var, index=df.columns, name="resid_var")
    return FactorModelResult(
        alpha=alpha,
        beta=beta,
        resid_var=resid_var_s,
        factor_var=factor_var,
        aligned_n=int(len(merged)),
    )


def factor_covariance(res: FactorModelResult) -> pd.DataFrame:
    """
    Cov = beta beta' * Var(factor) + diag(resid_var)
    """
    assets = res.beta.index
    b = res.beta.to_numpy(dtype=float).reshape(-1, 1)
    cov_f = (b @ b.T) * res.factor_var
    cov = cov_f + np.diag(res.resid_var.to_numpy(dtype=float))
    return pd.DataFrame(cov, index=assets, columns=assets)


def factor_contribution_to_var(
    res: FactorModelResult, weights: np.ndarray, alpha: float = 0.01
) -> dict[str, float]:
    """
    Quick decomposition of portfolio variance into factor vs idiosyncratic.
    (VaR is approximated by Normal scaling: z_alpha * sigma)
    """
    from scipy.stats import norm

    w = np.asarray(weights, dtype=float).reshape(-1, 1)
    b = res.beta.to_numpy(dtype=float).reshape(-1, 1)
    var_factor = float((w.T @ (b @ b.T) @ w) * res.factor_var)
    var_idio = float((w.T @ np.diag(res.resid_var.to_numpy(dtype=float)) @ w))
    var_total = var_factor + var_idio
    z = float(norm.ppf(alpha))
    # loss VaR (positive)
    var_loss = max(0.0, -z * float(np.sqrt(max(var_total, 0.0))))
    return {
        "var_total": var_total,
        "var_factor": var_factor,
        "var_idio": var_idio,
        "var_loss_normal": var_loss,
    }

