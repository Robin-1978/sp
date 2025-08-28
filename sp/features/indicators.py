from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def _safe_pct_change(series: pd.Series, periods: int = 1) -> pd.Series:
    return series.pct_change(periods=periods).replace([np.inf, -np.inf], np.nan)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(window=period, min_periods=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period, min_periods=period).mean()
    rs = gain / (loss + 1e-12)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0)
    return (series - mean) / (std + 1e-12)


def _build_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret_1"] = _safe_pct_change(out["close"], 1)
    out["ret_5"] = _safe_pct_change(out["close"], 5)
    out["vol_z20"] = _rolling_zscore(out["volume"].astype(float), 20)
    out["rsi14"] = _rsi(out["close"], 14)
    out["ma5"] = out["close"].rolling(5, min_periods=5).mean()
    out["ma20"] = out["close"].rolling(20, min_periods=20).mean()
    out["ma_cross"] = (out["ma5"] / (out["ma20"] + 1e-12)) - 1.0
    out["volatility20"] = out["ret_1"].rolling(20, min_periods=20).std(ddof=0)
    return out


def _make_supervised_sequences(
    df: pd.DataFrame, feature_cols: List[str], horizons: Iterable[int], lookback: int
) -> Tuple[np.ndarray, np.ndarray]:
    close = df["close"].astype(float).values
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    arr = df[feature_cols].values.astype(float)

    max_h = max(horizons)
    for t in range(lookback, len(df) - max_h):
        x = arr[t - lookback : t]
        # 目标为从 t 到 t+h 的累计收益率
        future = close[t + np.array(list(horizons))]
        base = close[t - 1]
        y = (future / base) - 1.0
        X_list.append(x)
        y_list.append(y)

    if not X_list:
        return np.empty((0, lookback, len(feature_cols))), np.empty((0, len(list(horizons))))

    return np.stack(X_list, axis=0), np.stack(y_list, axis=0)


def build_feature_dataset(
    df: pd.DataFrame,
    horizons: Iterable[int] = (3, 5),
    lookback: int = 60,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """从日线数据构造监督学习样本。

    返回 (X, y, meta)
    - X: [num_samples, lookback, num_features]
    - y: [num_samples, num_horizons] 预测未来累计收益率
    - meta: {"feature_cols": [...], "horizons": [...]}  
    """
    assert {"date", "close"}.issubset(df.columns), "df需包含date与close列"
    work = _build_indicators(df)
    feature_cols = [
        "ret_1",
        "ret_5",
        "vol_z20",
        "rsi14",
        "ma_cross",
        "volatility20",
    ]
    work = work.dropna(subset=feature_cols)
    horizons_list = list(horizons)

    X, y = _make_supervised_sequences(work, feature_cols, horizons_list, lookback)
    meta: Dict[str, object] = {"feature_cols": feature_cols, "horizons": horizons_list}
    return X, y, meta


