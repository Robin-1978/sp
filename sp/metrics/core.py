from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import RISK_FREE_ANNUAL, TRADING_DAYS_PER_YEAR


def annualized_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    risk_free_annual: float = RISK_FREE_ANNUAL,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    r = pd.Series(returns).dropna().astype(float)
    if r.empty:
        return float("nan")
    rf_daily = (1 + risk_free_annual) ** (1 / trading_days_per_year) - 1
    excess = r - rf_daily
    mean = excess.mean()
    std = excess.std(ddof=0)
    if std == 0:
        return 0.0
    sharpe = (mean / std) * np.sqrt(trading_days_per_year)
    return float(sharpe)


def max_drawdown(equity_curve: pd.Series | np.ndarray) -> float:
    eq = pd.Series(equity_curve).dropna().astype(float)
    if eq.empty:
        return float("nan")
    running_max = eq.cummax()
    drawdown = eq / running_max - 1.0
    return float(drawdown.min())


def equity_curve_from_returns(returns: pd.Series | np.ndarray, init_capital: float = 1.0) -> pd.Series:
    r = pd.Series(returns).fillna(0.0).astype(float)
    eq = (1.0 + r).cumprod() * float(init_capital)
    return eq


