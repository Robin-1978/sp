from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from ..config import DATA_CACHE_DIR


def _normalize_adjust(adjust: Optional[str]) -> str:
    if not adjust or adjust.lower() in {"", "none", "na", "no"}:
        return ""
    a = adjust.lower().strip()
    if a in {"qfq", "hfq"}:
        return a
    raise ValueError("adjust 仅支持: none/qfq/hfq")


def _ensure_akshare():
    try:
        import akshare as _ak  # noqa: F401
    except Exception as exc:  # pragma: no cover - 仅提示
        raise RuntimeError(
            "需要安装 akshare 才能获取A股数据，请执行: pip install akshare"
        ) from exc


def _normalize_symbol(symbol: str) -> str:
    s = symbol.strip().lower()
    if s.startswith("sh") or s.startswith("sz"):
        return s
    # 代码首位为6 -> 上证，其它常见为深证
    if s.startswith("6"):
        return "sh" + s
    return "sz" + s


def _cache_path(symbol: str, adjust: str = "") -> Path:
    sym = _normalize_symbol(symbol)
    adj = _normalize_adjust(adjust)
    suffix = f".{adj}" if adj else ""
    return DATA_CACHE_DIR / f"{sym}{suffix}.csv"


def fetch_daily(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    adjust: Optional[str] = None,
) -> pd.DataFrame:
    _ensure_akshare()
    import akshare as ak

    sym = _normalize_symbol(symbol)
    df = ak.stock_zh_a_daily(symbol=sym, adjust=_normalize_adjust(adjust))
    # 统一字段名
    rename_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "涨跌幅": "chg_pct",
        "涨跌额": "chg_amt",
        "振幅": "amplitude",
        "换手率": "turnover",
        "昨收": "pre_close",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    if "date" not in df.columns and "日期" in df.columns:
        df["date"] = pd.to_datetime(df["日期"])  # 兜底
    else:
        df["date"] = pd.to_datetime(df["date"])  # type: ignore[index]

    if start is not None:
        df = df[df["date"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["date"] <= pd.to_datetime(end)]

    df = df.sort_values("date").reset_index(drop=True)
    if "pre_close" not in df.columns and "close" in df.columns:
        df["pre_close"] = df["close"].shift(1)
    return df


def fetch_and_cache_daily(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    refresh: bool = False,
    adjust: Optional[str] = None,
    incremental: bool = True,
) -> pd.DataFrame:
    path = _cache_path(symbol, adjust=adjust or "")
    if path.exists() and not refresh:
        try:
            df_cache = pd.read_csv(path)
            df_cache["date"] = pd.to_datetime(df_cache["date"])  # 确保类型
            if incremental and start is None and end is None:
                last_dt = df_cache["date"].max()
                # 增量抓取：从最后日期的下一天开始
                if pd.notna(last_dt):
                    start_next = (pd.to_datetime(last_dt) + pd.Timedelta(days=1)).strftime("%Y%m%d")
                    df_new = fetch_daily(symbol, start=start_next, end=None, adjust=adjust)
                    if not df_new.empty:
                        df_all = pd.concat([df_cache, df_new], axis=0)
                        df_all = df_all.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
                        df_all.to_csv(path, index=False)
                        return df_all
                return df_cache
            # 非增量模式或指定了start/end，直接重新抓取并按条件过滤
        except Exception:
            pass  # 缓存损坏则回退到全量

    df = fetch_daily(symbol, start=start, end=end, adjust=adjust)
    df.to_csv(path, index=False)
    return df


