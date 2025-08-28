import numpy as np

from sp.metrics.core import annualized_sharpe_ratio, equity_curve_from_returns, max_drawdown


def test_sharpe_and_drawdown_basic():
    r = np.array([0.001] * 252)
    sharpe = annualized_sharpe_ratio(r)
    eq = equity_curve_from_returns(r)
    mdd = max_drawdown(eq)

    assert np.isfinite(sharpe)
    assert mdd <= 0.0
