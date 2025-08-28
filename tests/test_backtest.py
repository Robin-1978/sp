import numpy as np
import pandas as pd

from sp.backtest.engine import simulate_t1_long_only


def test_t1_engine_runs():
    n = 50
    df = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "open": np.linspace(10, 11, n),
        "close": np.linspace(10, 11, n) + np.sin(np.linspace(0, 6.28, n)),
    })
    signals = pd.Series([0] * 10 + [1] * (n - 10))
    res = simulate_t1_long_only(df, signals)
    assert len(res) == n - 1
    assert {"date", "ret", "equity"}.issubset(res.columns)
