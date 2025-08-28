from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _ensure_akshare():
    try:
        import akshare as _ak  # noqa: F401
    except Exception as exc:
        raise RuntimeError("需要安装 akshare 才能获取情绪/宏观/财报数据: pip install akshare") from exc


def _align_to_daily(df_daily: pd.DataFrame, df_other: pd.DataFrame, on: str = "date") -> pd.DataFrame:
    out = pd.merge_asof(
        df_daily[[on]].sort_values(on),
        df_other.sort_values(on),
        on=on,
        direction="backward",
    )
    return out


def _sentiment_features(df_daily: pd.DataFrame) -> pd.DataFrame:
    """示例情绪特征：上证指数收益、北向资金净流入。
    """
    _ensure_akshare()
    import akshare as ak

    # 上证指数
    idx = ak.stock_zh_index_daily(symbol="sh000001")
    idx = idx.rename(columns={"日期": "date", "收盘": "close"})
    idx["date"] = pd.to_datetime(idx["date"]) if "date" in idx.columns else pd.to_datetime(idx["日期"])  # type: ignore[index]
    idx = idx[["date", "close"]].sort_values("date")
    idx["idx_ret1"] = idx["close"].pct_change()

    # 北向资金（净买入，日）
    try:
        north = ak.stock_hsgt_north_net_flow_in_em()
        north = north.rename(columns={"日期": "date", "北向资金净流入": "north_net"})
        if "date" not in north.columns and "日期" in north.columns:
            north["date"] = pd.to_datetime(north["日期"])  # type: ignore[index]
        else:
            north["date"] = pd.to_datetime(north["date"])  # type: ignore[index]
        north = north[["date", "north_net"]].sort_values("date")
        north["north_net_norm"] = (north["north_net"] - north["north_net"].rolling(20).mean()) / (
            north["north_net"].rolling(20).std(ddof=0) + 1e-12
        )
    except Exception:
        north = pd.DataFrame({"date": [], "north_net_norm": []})

    a_idx = _align_to_daily(df_daily, idx[["date", "idx_ret1"]])
    a_north = _align_to_daily(df_daily, north[["date", "north_net_norm"]])
    feat = pd.concat([a_idx.drop(columns=["date"]), a_north.drop(columns=["date"])], axis=1)
    return feat


def _fundamental_features(symbol: str, df_daily: pd.DataFrame) -> pd.DataFrame:
    """示例财报特征：ROE、净利润同比（按最新财报前推填充到日频）。"""
    _ensure_akshare()
    import akshare as ak

    try:
        # 个股主要财务指标
        fin = ak.stock_financial_analysis_indicator(symbol=symbol)
        # 标准化字段
        rename_map = {"报告期": "report_date", "净资产收益率-摊薄(%)": "roe", "净利润同比增长率(%)": "np_yoy"}
        fin = fin.rename(columns={k: v for k, v in rename_map.items() if k in fin.columns})
        fin["report_date"] = pd.to_datetime(fin["report_date"]) if "report_date" in fin.columns else pd.to_datetime(fin["报告期"])  # type: ignore[index]
        fin = fin[["report_date", "roe", "np_yoy"]].dropna(how="all")
        fin = fin.sort_values("report_date").rename(columns={"report_date": "date"})
        # 以报告期作为生效日期，向后填充到日频
        aligned = _align_to_daily(df_daily, fin)
        aligned = aligned.drop(columns=["date"]).rename(columns={"roe": "roe_pct", "np_yoy": "np_yoy_pct"})
    except Exception:
        aligned = pd.DataFrame({"roe_pct": [], "np_yoy_pct": []})
    return aligned


def _policy_features(df_daily: pd.DataFrame) -> pd.DataFrame:
    """示例宏观/政策特征：月频PMI、M2、CPI的变化率，向后填充到日频。"""
    _ensure_akshare()
    import akshare as ak

    feats = []
    # PMI
    try:
        pmi = ak.macro_china_pmi()
        pmi = pmi.rename(columns={"月份": "date", "制造业PMI": "pmi"})
        pmi["date"] = pd.to_datetime(pmi["date"]) if "date" in pmi.columns else pd.to_datetime(pmi["月份"])  # type: ignore[index]
        pmi = pmi[["date", "pmi"]]
        pmi["pmi_chg"] = pmi["pmi"].pct_change()
        feats.append(_align_to_daily(df_daily, pmi[["date", "pmi_chg"]]).drop(columns=["date"]))
    except Exception:
        feats.append(pd.DataFrame({"pmi_chg": []}))

    # M2
    try:
        m2 = ak.macro_china_m2_yearly()
        m2 = m2.rename(columns={"月份": "date", "货币和准货币(M2)同比增长": "m2_yoy"})
        m2["date"] = pd.to_datetime(m2["date"]) if "date" in m2.columns else pd.to_datetime(m2["月份"])  # type: ignore[index]
        feats.append(_align_to_daily(df_daily, m2[["date", "m2_yoy"]]).drop(columns=["date"]))
    except Exception:
        feats.append(pd.DataFrame({"m2_yoy": []}))

    # CPI
    try:
        cpi = ak.macro_china_cpi_yearly()
        cpi = cpi.rename(columns={"月份": "date", "当月CPI同比": "cpi_yoy"})
        cpi["date"] = pd.to_datetime(cpi["date"]) if "date" in cpi.columns else pd.to_datetime(cpi["月份"])  # type: ignore[index]
        feats.append(_align_to_daily(df_daily, cpi[["date", "cpi_yoy"]]).drop(columns=["date"]))
    except Exception:
        feats.append(pd.DataFrame({"cpi_yoy": []}))

    res = pd.concat(feats, axis=1)
    return res


def enrich_with_optional_features(
    df_daily: pd.DataFrame,
    X_base: np.ndarray,
    meta: Dict[str, object],
    *,
    enable_sentiment: bool = False,
    enable_fundamentals: bool = False,
    enable_policy: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """在现有时序样本上按时间对齐并拼接外部特征。
    约定：X_base 的样本与 df_daily[lookback: -max_h] 对齐。
    """
    lookback = X_base.shape[1]
    horizons = meta.get("horizons", [3, 5])  # type: ignore[assignment]
    max_h = max(horizons) if isinstance(horizons, (list, tuple)) else int(horizons)  # type: ignore[arg-type]

    # 对齐到用于监督学习的索引区间
    usable = df_daily.iloc[lookback : len(df_daily) - max_h].reset_index(drop=True)

    feats = []
    names = []

    if enable_sentiment:
        s = _sentiment_features(usable)
        feats.append(s)
        names.extend(list(s.columns))
    if enable_fundamentals:
        # symbol不可直接从df推断，这里要求用户传带市场前缀，直接用现成字段
        symbol = "unknown"
        if "symbol" in df_daily.columns:
            symbol = str(df_daily["symbol"].iloc[0])
        f = _fundamental_features(symbol=symbol, df_daily=usable)
        feats.append(f)
        names.extend(list(f.columns))
    if enable_policy:
        p = _policy_features(usable)
        feats.append(p)
        names.extend(list(p.columns))

    if not feats:
        return X_base, meta

    extra = pd.concat(feats, axis=1)
    extra = extra.fillna(method="ffill").fillna(0.0)
    extra_arr = extra.values.astype(float)

    # 将每日的外部特征复制到lookback长度，拼到每个样本的最后一个时间步上（简单策略）
    X_new = X_base.copy()
    # 在序列最后一步添加外部特征，其余时间步填0，避免泄漏
    pad = np.zeros((X_new.shape[0], X_new.shape[1], extra_arr.shape[1]), dtype=float)
    pad[:, -1, :] = extra_arr
    X_new = np.concatenate([X_new, pad], axis=2)

    meta2 = dict(meta)
    meta2["feature_cols"] = list(meta.get("feature_cols", [])) + names
    return X_new, meta2


