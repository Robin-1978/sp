from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Set

import numpy as np
import pandas as pd

from ..data.fetch import fetch_and_cache_daily, _normalize_symbol


def _ensure_akshare():
    try:
        import akshare as _ak  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "需要安装 akshare 才能进行选股，请执行: pip install akshare"
        ) from exc


@dataclass
class ScreenConfig:
    top_n_by_turnover: int = 100
    min_history_days: int = 120
    min_avg_turnover: float = 0.5  # 最低换手阈值（%）
    min_mktcap_billion: float = 50.0  # 最低总市值（亿元）
    min_avg_amount_million: float = 50.0  # 近20日平均成交额（百万元）
    momentum_days: int = 60
    recent_days: int = 20
    top_k: int = 20


def _get_spot_df() -> pd.DataFrame:
    _ensure_akshare()
    import akshare as ak

    df = ak.stock_zh_a_spot_em()
    # 标准化字段名（尽量兼容）
    rename_map = {
        "代码": "code",
        "名称": "name",
        "换手率": "turnover",
        "总市值": "mktcap",
        "最新价": "price",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def _is_st_name(name: str) -> bool:
    name = str(name).upper()
    return "ST" in name or "*ST" in name or "退" in name


def screen_stocks(cfg: ScreenConfig = ScreenConfig(), allowed_symbols: Optional[Set[str]] = None) -> pd.DataFrame:
    spot = _get_spot_df()
    spot = spot.dropna(subset=["code", "name"]).copy()
    spot = spot[~spot["name"].apply(_is_st_name)]

    # 若限定代码池，将其限制到指定集合
    if allowed_symbols:
        # 允许的代码形态为带前缀的 sh/szXXXXXX，转为末6位与spot对齐
        allow_plain = {s[-6:] for s in allowed_symbols}
        spot = spot[spot["code"].astype(str).str[-6:].isin(allow_plain)]

    # 取换手高的前N名，提升流动性，降低请求量
    if "turnover" in spot.columns:
        spot = spot.sort_values("turnover", ascending=False).head(cfg.top_n_by_turnover)
    else:
        spot = spot.head(cfg.top_n_by_turnover)

    # 市值过滤（单位假设为亿元。若数据源为元，请将阈值调大或自行换算。）
    if "mktcap" in spot.columns and pd.api.types.is_numeric_dtype(spot["mktcap"]):
        spot = spot[spot["mktcap"] >= cfg.min_mktcap_billion]

    rows: List[dict] = []
    for _, row in spot.iterrows():
        code = row["code"]
        sym = _normalize_symbol(code)
        try:
            df = fetch_and_cache_daily(sym)
        except Exception:
            continue
        if len(df) < cfg.min_history_days:
            continue

        df = df.sort_values("date")
        df["ret1"] = df["close"].pct_change()
        # 20日与60日动量
        mom20 = (df["close"].pct_change(20).iloc[-1]) if len(df) >= 21 else np.nan
        mom60 = (df["close"].pct_change(cfg.momentum_days).iloc[-1]) if len(df) >= (cfg.momentum_days + 1) else np.nan
        # 20日平均换手
        if "turnover" in df.columns:
            avg_turnover20 = df["turnover"].iloc[-cfg.recent_days :].mean()
        else:
            avg_turnover20 = np.nan

        # 20日平均成交额（万元/百万元标准化假设：akshare返回单位为元，这里换算成百万元）
        if "amount" in df.columns:
            avg_amount20_million = float(df["amount"].iloc[-cfg.recent_days :].mean()) / 1e6
        else:
            avg_amount20_million = np.nan

        # 硬性过滤：低换手与低成交额剔除
        if np.isfinite(avg_turnover20) and avg_turnover20 < cfg.min_avg_turnover:
            continue
        if np.isfinite(avg_amount20_million) and avg_amount20_million < cfg.min_avg_amount_million:
            continue

        score = 0.0
        if not np.isnan(mom20):
            score += 0.4 * float(mom20)
        if not np.isnan(mom60):
            score += 0.6 * float(mom60)
        if not np.isnan(avg_turnover20):
            score += 0.001 * float(avg_turnover20)  # 轻度鼓励流动性

        rows.append({
            "code": sym,
            "name": row.get("name", ""),
            "mom20": mom20,
            "mom60": mom60,
            "avg_turnover20": avg_turnover20,
            "avg_amount20_million": avg_amount20_million,
            "score": score,
        })

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res = res.dropna(subset=["score"]).sort_values("score", ascending=False).head(cfg.top_k)
    res = res.reset_index(drop=True)
    return res


