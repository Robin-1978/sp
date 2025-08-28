from __future__ import annotations

from typing import Iterable, List

import pandas as pd


def load_symbols_from_file(path: str) -> List[str]:
    """从文本文件读取代码池，每行一个代码，支持 600000 或 sh600000 格式。"""
    syms: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            syms.append(s)
    return syms


def normalize_symbols(symbols: Iterable[str]) -> List[str]:
    from .fetch import _normalize_symbol

    return [_normalize_symbol(s) for s in symbols]


def _ensure_akshare():
    try:
        import akshare as _ak  # noqa: F401
    except Exception as exc:
        raise RuntimeError("需要安装 akshare 才能生成代码池，请执行: pip install akshare") from exc


def get_full_a_symbols() -> List[str]:
    """返回全A股票代码列表（带 sh/sz 前缀）。"""
    _ensure_akshare()
    import akshare as ak

    df = ak.stock_zh_a_spot_em()
    # 兼容字段名
    code_col = None
    for c in ["代码", "code", "证券代码", "股票代码"]:
        if c in df.columns:
            code_col = c
            break
    if code_col is None:
        raise RuntimeError("无法在A股列表中找到代码字段")
    codes = df[code_col].astype(str).tolist()
    return normalize_symbols(codes)


_INDEX_ALIAS = {
    "hs300": "000300",
    "csi300": "000300",
    "sse50": "000016",
    "zz500": "000905",
    "csi500": "000905",
    "zz1000": "000852",
    "csi1000": "000852",
}


def get_index_symbols(alias: str) -> List[str]:
    """根据常用别名返回指数成分股代码（带 sh/sz 前缀）。"""
    _ensure_akshare()
    import akshare as ak

    code = _INDEX_ALIAS.get(alias.lower())
    if not code:
        raise ValueError(f"不支持的指数别名: {alias}")

    df = ak.index_stock_cons(symbol=code)
    # 兼容可能的字段名
    code_col = None
    for c in [
        "成分券代码",
        "成分股代码",
        "品种代码",
        "股票代码",
        "证券代码",
        "code",
        "代码",
    ]:
        if c in df.columns:
            code_col = c
            break
    if code_col is None:
        raise RuntimeError("无法在指数成分中找到代码字段")

    codes = df[code_col].astype(str).tolist()
    return normalize_symbols(codes)



