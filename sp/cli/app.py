import argparse
from typing import List

from .. import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sp",
        description="时序分析与预测 CLI",
    )
    parser.add_argument("--version", action="version", version=f"sp {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # fetch 子命令
    p_fetch = sub.add_parser("fetch", help="下载并缓存单个代码的历史日线")
    p_fetch.add_argument("symbol", type=str, help="代码，支持 600000 或 sh600000 格式")
    p_fetch.add_argument("--start", type=str, default="20080101", help="开始日期YYYYMMDD")
    p_fetch.add_argument("--end", type=str, default=None, help="结束日期YYYYMMDD")
    p_fetch.add_argument("--refresh", action="store_true", help="忽略缓存，强制重新下载")
    p_fetch.add_argument("--adjust", type=str, default="", choices=["", "qfq", "hfq"], help="复权方式：空/前复权/后复权")
    p_fetch.add_argument("--no-incremental", action="store_true", help="禁用增量更新，强制全量拉取")

    # predict 子命令
    p_pred = sub.add_parser("predict", help="训练并预测未来3-5日收益与价格")
    p_pred.add_argument("symbol", type=str, help="代码，支持 600000 或 sh600000 格式")
    p_pred.add_argument("--horizons", type=int, nargs="+", default=[3, 5], help="预测未来天数列表，例如 3 5")
    p_pred.add_argument("--lookback", type=int, default=60, help="模型输入窗口长度")
    p_pred.add_argument("--epochs", type=int, default=10, help="训练轮次（示例）")
    p_pred.add_argument("--adjust", type=str, default="qfq", choices=["", "qfq", "hfq"], help="价格复权方式")
    # fetch-batch 子命令
    p_batch = sub.add_parser("fetch-batch", help="批量下载与增量更新：从文件读取代码集合")
    p_batch.add_argument("symbols_file", type=str, help="包含代码列表的文本文件，每行一个")
    p_batch.add_argument("--adjust", type=str, default="", choices=["", "qfq", "hfq"], help="复权方式")
    p_batch.add_argument("--start", type=str, default=None, help="可选开始日期YYYYMMDD")
    p_batch.add_argument("--end", type=str, default=None, help="可选结束日期YYYYMMDD")
    p_batch.add_argument("--refresh", action="store_true", help="忽略缓存强制全量")
    p_batch.add_argument("--no-incremental", action="store_true", help="禁用增量更新")

    # universe 子命令
    p_uni = sub.add_parser("universe", help="生成代码集合文件：全量或预设集合")
    g = p_uni.add_mutually_exclusive_group(required=True)
    g.add_argument("--all-a", action="store_true", help="全量")
    g.add_argument("--index", type=str, help="集合别名: hs300/sse50/zz500/zz1000")
    p_uni.add_argument("--output", type=str, default="symbols.txt", help="输出文件路径")
    p_pred.add_argument("--with-sentiment", action="store_true", help="引入市场情绪特征")
    p_pred.add_argument("--with-fundamentals", action="store_true", help="引入财报因子特征")
    p_pred.add_argument("--with-policy", action="store_true", help="引入政策/宏观特征")

    # screen 子命令
    p_screen = sub.add_parser("screen", help="筛选：剔除特殊标的/退市并按动量与流动性打分")
    p_screen.add_argument("--top", type=int, default=20, help="输出前K只")
    p_screen.add_argument("--min-mktcap", type=float, default=50.0, help="最低总市值（亿元）")
    p_screen.add_argument("--min-amount", type=float, default=50.0, help="近20日平均成交额（百万元）")
    p_screen.add_argument("--universe-file", type=str, default=None, help="可选：限定代码池文件")

    # pipeline 子命令
    p_pipe = sub.add_parser("pipeline", help="一键：生成代码池→批量增量下载→筛选TopK")
    g2 = p_pipe.add_mutually_exclusive_group(required=True)
    g2.add_argument("--all-a", action="store_true", help="全A股票")
    g2.add_argument("--index", type=str, help="指数别名: hs300/sse50/zz500/zz1000")
    p_pipe.add_argument("--output", type=str, default="symbols.txt", help="代码池输出文件")
    p_pipe.add_argument("--adjust", type=str, default="qfq", choices=["", "qfq", "hfq"], help="复权方式")
    p_pipe.add_argument("--start", type=str, default=None, help="可选开始日期")
    p_pipe.add_argument("--min-mktcap", type=float, default=50.0, help="市值阈值（亿元）")
    p_pipe.add_argument("--min-amount", type=float, default=80.0, help="近20日成交额阈值（百万元）")
    p_pipe.add_argument("--top", type=int, default=50, help="筛选输出TopK")

    return parser


def _cmd_fetch(args: argparse.Namespace) -> None:
    from ..data.fetch import fetch_and_cache_daily

    df = fetch_and_cache_daily(args.symbol, start=args.start, end=args.end, refresh=args.refresh, adjust=args.adjust, incremental=not args.no_incremental)
    print(f"已获取 {args.symbol} 共 {len(df)} 行K线，已缓存。最后日期: {df['date'].max().date()}")


def _cmd_predict(args: argparse.Namespace) -> None:
    from ..data.fetch import fetch_and_cache_daily
    from ..features.indicators import build_feature_dataset
    from ..features.plus import enrich_with_optional_features
    from ..models.lstm import train_lstm_and_predict

    df = fetch_and_cache_daily(args.symbol, adjust=args.adjust)
    X, y, meta = build_feature_dataset(df, horizons=args.horizons, lookback=args.lookback)
    if args.with_sentiment or args.with_fundamentals or args.with_policy:
        X, meta = enrich_with_optional_features(
            df,
            X,
            meta,
            enable_sentiment=args.with_sentiment,
            enable_fundamentals=args.with_fundamentals,
            enable_policy=args.with_policy,
        )
    pred_returns = train_lstm_and_predict(X, y, epochs=args.epochs)

    last_close = df["close"].iloc[-1]
    future_prices = [float(last_close * (1.0 + r)) for r in pred_returns]

    print("预测未来收益:", {f"+{h}d": round(float(r), 6) for h, r in zip(meta["horizons"], pred_returns)})
    print("对应未来价格:", {f"+{h}d": round(p, 4) for h, p in zip(meta["horizons"], future_prices)})


def main(argv: List[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "fetch":
        _cmd_fetch(args)
    elif args.command == "predict":
        _cmd_predict(args)
    elif args.command == "screen":
        from ..screening.screener import ScreenConfig, screen_stocks
        allowed = None
        if args.universe_file:
            from ..data.universe import load_symbols_from_file, normalize_symbols
            allowed = set(normalize_symbols(load_symbols_from_file(args.universe_file)))
        cfg = ScreenConfig(top_k=args.top, min_mktcap_billion=args.min_mktcap, min_avg_amount_million=args.min_amount)
        res = screen_stocks(cfg, allowed_symbols=allowed)
        if res.empty:
            print("未筛选到标的，请稍后重试或调整参数。")
            return
        print(res.head(cfg.top).to_string(index=False))

    
    elif args.command == "fetch-batch":
        from ..data.universe import load_symbols_from_file, normalize_symbols
        from ..data.fetch import fetch_and_cache_daily
        syms = normalize_symbols(load_symbols_from_file(args.symbols_file))
        ok = 0
        for s in syms:
            try:
                _ = fetch_and_cache_daily(
                    s,
                    start=args.start,
                    end=args.end,
                    refresh=args.refresh,
                    adjust=args.adjust,
                    incremental=not args.no_incremental,
                )
                ok += 1
            except Exception as e:  # pragma: no cover
                print(f"{s} 下载失败: {e}")
        print(f"完成: 成功 {ok}/{len(syms)}")
    elif args.command == "universe":
        from ..data.universe import get_full_a_symbols, get_index_symbols
        if args.all_a:
            syms = get_full_a_symbols()
        else:
            syms = get_index_symbols(args.index)
        with open(args.output, "w", encoding="utf-8") as f:
            for s in syms:
                f.write(s + "\n")
        print(f"已写入 {len(syms)} 条至 {args.output}")
    elif args.command == "pipeline":
        from ..data.universe import get_full_a_symbols, get_index_symbols
        from ..data.fetch import fetch_and_cache_daily
        from ..screening.screener import ScreenConfig, screen_stocks
        # 1) 生成代码池
        syms = get_full_a_symbols() if args.all_a else get_index_symbols(args.index)
        with open(args.output, "w", encoding="utf-8") as f:
            for s in syms:
                f.write(s + "\n")
        print(f"已写入 {len(syms)} 条至 {args.output}")
        # 2) 批量增量下载
        ok = 0
        for s in syms:
            try:
                _ = fetch_and_cache_daily(s, start=args.start, adjust=args.adjust, incremental=True)
                ok += 1
            except Exception as e:  # pragma: no cover
                print(f"{s} 下载失败: {e}")
        print(f"批量完成: 成功 {ok}/{len(syms)}")
        # 3) 筛选
        cfg = ScreenConfig(top_k=args.top, min_mktcap_billion=args.min_mktcap, min_avg_amount_million=args.min_amount)
        res = screen_stocks(cfg, allowed_symbols=set(syms))
        if res.empty:
            print("未筛选到标的")
            return
        print(res.head(args.top).to_string(index=False))
    else:
        parser.error("未知命令")


if __name__ == "__main__":
    main()


