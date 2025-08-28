from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..config import COMMISSION_RATE, SLIPPAGE_RATE, STAMP_DUTY_SELL


@dataclass
class Fees:
    commission_rate: float = COMMISSION_RATE
    stamp_duty_sell: float = STAMP_DUTY_SELL
    slippage_rate: float = SLIPPAGE_RATE


def simulate_t1_long_only(
    df: pd.DataFrame,
    signals: pd.Series,
    fees: Fees = Fees(),
) -> pd.DataFrame:
    """最小可用的T+1多头回测（单标的）。

    - 按收盘信号在次日开盘成交
    - 成交价考虑滑点
    - 卖出收取印花税，双向佣金
    返回包含 日收益 与 权益曲线
    """
    df = df.copy().reset_index(drop=True)
    assert len(df) == len(signals)

    # 成交价：次日开盘价，加入滑点
    open_next = df["open"].shift(-1)
    buy_price = open_next * (1 + fees.slippage_rate)
    sell_price = open_next * (1 - fees.slippage_rate)

    pos = 0  # 0/1 仓位
    eq = 1.0
    eq_curve: List[float] = []
    rets: List[float] = []

    for i in range(len(df) - 1):  # 最后一日无法T+1成交
        sig = int(signals.iloc[i] > 0)
        # 执行交易
        daily_ret = 0.0
        if pos == 0 and sig == 1:
            # 买入
            cost = fees.commission_rate
            entry = float(buy_price.iloc[i])
            pos = 1
            entry_ref = entry * (1 + cost)
            # 当天收益仍为0
        elif pos == 1 and sig == 0:
            # 卖出
            cost = fees.commission_rate + fees.stamp_duty_sell
            exit_p = float(sell_price.iloc[i])
            daily_ret = (exit_p / entry_ref - 1.0) - cost
            pos = 0
        else:
            # 持有或空仓
            if pos == 1:
                # 持有期间按收盘收益估算
                close_ret = df["close"].pct_change().iloc[i]
                daily_ret = float(close_ret) if np.isfinite(close_ret) else 0.0

        eq *= (1.0 + daily_ret)
        eq_curve.append(eq)
        rets.append(daily_ret)

    res = df.iloc[:-1][["date"]].copy()
    res["ret"] = rets
    res["equity"] = eq_curve
    return res


