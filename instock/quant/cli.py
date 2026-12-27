#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command-Line Entrypoint for InStock Phase 1 Quant Workflow.

Examples:
  # 1. Test which A-share data providers are reachable in your network
  python -m instock.quant.cli test-sources --code 000001

  # 2. Run daily analysis + buy/sell level calculation + optional LLM review
  python -m instock.quant.cli analyze --codes 600519,000001,300750 --output reports

  # 3. Record paper-trading orders and inspect T+1 / stop-loss alerts
  python -m instock.quant.cli paper-buy --code 000001 --name 平安银行 --qty 1000 --price 11.20 --stop-loss 10.60 --take-profit 12.50
  python -m instock.quant.cli paper-status
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Dict, List

from instock.quant.ai_analyzer import AIStockAnalyzer
from instock.quant.broker_base import OrderRequest
from instock.quant.daily_report import push_webhook_notification, render_daily_markdown, save_daily_report
from instock.quant.data_provider import (
    MultiSourceDataProvider,
    fetch_spot_quotes_tencent,
    normalize_symbol,
)
from instock.quant.paper_broker import PaperBroker
from instock.quant.signal_engine import TradingPlan, analyze_stock_signals


def _cmd_test_sources(args: argparse.Namespace) -> int:
    provider = MultiSourceDataProvider()
    results = provider.check_sources(sample_code=args.code, lookback_days=args.days)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if any(r.get("ok") for r in results.values()) else 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    raw_codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    if not raw_codes:
        print("请通过 --codes 提供至少一个 A 股代码，例如 --codes 600519,000001", file=sys.stderr)
        return 2

    end_date = args.end_date or datetime.date.today().strftime("%Y%m%d")
    start_dt = datetime.datetime.strptime(end_date.replace("-", ""), "%Y%m%d").date() - datetime.timedelta(
        days=args.lookback_days
    )
    start_date = start_dt.strftime("%Y%m%d")

    provider = MultiSourceDataProvider()
    quotes: Dict[str, Dict[str, object]] = {}
    try:
        quotes = fetch_spot_quotes_tencent(raw_codes)
    except Exception:
        quotes = {}

    plans: List[TradingPlan] = []
    for raw_code in raw_codes:
        code6, _ = normalize_symbol(raw_code)
        df, src = provider.fetch_hist_with_source(code6, start_date=start_date, end_date=end_date, adjust="qfq")
        if df is None or len(df) < 20:
            print(f"[SKIP] {code6}: 无法获取足够历史行情（至少 20 个交易日）", file=sys.stderr)
            continue
        name = str(quotes.get(code6, {}).get("name") or code6)
        plan = analyze_stock_signals(code6, df, name=name, data_source=src or "")
        plans.append(plan)

    if not plans:
        print("未能生成任何有效分析结果，请检查网络或先运行 test-sources。", file=sys.stderr)
        return 1

    analyzer = AIStockAnalyzer()
    plans = analyzer.enrich_plans(plans, top_n=args.ai_top_n)

    account_snapshot = None
    if args.paper_db and Path(args.paper_db).exists():
        broker = PaperBroker(db_path=args.paper_db)
        latest_prices = {p.code: p.close for p in plans}
        account_snapshot = broker.mark_to_market(latest_prices).to_dict()

    saved = save_daily_report(plans, output_dir=args.output, account_snapshot=account_snapshot)
    md_text = render_daily_markdown(plans, account_snapshot=account_snapshot)

    if args.notify:
        pushed = push_webhook_notification(
            title=f"A 股每日量化分析报告（{plans[0].trade_date}）",
            markdown_body=md_text,
        )
        print(f"Webhook 推送结果: {'成功' if pushed else '未配置或失败'}")

    print(f"报告已生成:\n  Markdown: {saved['markdown']}\n  JSON:     {saved['json']}")
    return 0


def _cmd_paper_buy(args: argparse.Namespace) -> int:
    broker = PaperBroker(db_path=args.paper_db, initial_capital=args.capital)
    res = broker.place_order(
        OrderRequest(
            code=args.code,
            name=args.name or args.code,
            side="BUY",
            quantity=args.qty,
            price=args.price,
            trade_date=args.date or "",
            stop_loss=args.stop_loss,
            take_profit=args.take_profit,
            reason=args.reason or "manual_paper_buy",
        )
    )
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    return 0 if res.accepted else 1


def _cmd_paper_sell(args: argparse.Namespace) -> int:
    broker = PaperBroker(db_path=args.paper_db)
    res = broker.place_order(
        OrderRequest(
            code=args.code,
            side="SELL",
            quantity=args.qty,
            price=args.price,
            trade_date=args.date or "",
            reason=args.reason or "manual_paper_sell",
        )
    )
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    return 0 if res.accepted else 1


def _cmd_paper_status(args: argparse.Namespace) -> int:
    broker = PaperBroker(db_path=args.paper_db)
    acc = broker.get_account()
    print(json.dumps(acc.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_screen_core12(args: argparse.Namespace) -> int:
    from instock.quant.core12_screener import (
        run_full_market_core12_screen,
        save_core12_screening_report,
    )

    result = run_full_market_core12_screen(
        min_amount_cny=args.min_amount_yi * 1e8,
        exclude_bj=args.exclude_bj,
        max_stocks=args.max_stocks,
        max_workers=args.workers,
        end_date=args.end_date,
    )
    saved = save_core12_screening_report(result, output_dir=args.output, top_n_detail=args.top_n)
    print(json.dumps(result["funnel"], ensure_ascii=False, indent=2))
    print(f"Core 1.2 全市场筛选报告已生成:\n  Markdown: {saved['markdown']}\n  JSON:     {saved['json']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="instock-quant", description="A 股量化选股、买卖点分析与模拟盘 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_test = sub.add_parser("test-sources", help="检测各 A 股数据源连通性")
    p_test.add_argument("--code", default="000001", help="测试股票代码，默认 000001")
    p_test.add_argument("--days", type=int, default=30, help="回看自然日天数")
    p_test.set_defaults(func=_cmd_test_sources)

    p_c12 = sub.add_parser("screen-core12", help="按 Core 1.2 规则执行全市场 A 股筛选")
    p_c12.add_argument("--min-amount-yi", type=float, default=1.0, help="当日最低成交额过滤（亿元），默认 1.0")
    p_c12.add_argument("--exclude-bj", action="store_true", help="是否排除北交所标的")
    p_c12.add_argument("--max-stocks", type=int, default=None, help="可选：仅评估按成交额排序的前 N 只活跃股")
    p_c12.add_argument("--workers", type=int, default=16, help="并发拉取线程数，默认 16")
    p_c12.add_argument("--end-date", default=None, help="截止日期 YYYYMMDD（默认最新完成交易日）")
    p_c12.add_argument("--top-n", type=int, default=20, help="报告重点展示前 N 只入选标的")
    p_c12.add_argument("--output", default="instock/reports", help="报告输出目录")
    p_c12.set_defaults(func=_cmd_screen_core12)

    p_ana = sub.add_parser("analyze", help="运行每日分析、买卖点位计算与 AI 研判")
    p_ana.add_argument("--codes", required=True, help="逗号分隔的 A 股代码，如 600519,000001,300750")
    p_ana.add_argument("--end-date", default=None, help="截止日期 YYYYMMDD（默认今天）")
    p_ana.add_argument("--lookback-days", type=int, default=260, help="拉取历史日线自然日跨度")
    p_ana.add_argument("--ai-top-n", type=int, default=5, help="对评分前 N 只股票调用 AI 研判")
    p_ana.add_argument("--output", default="instock/reports", help="报告输出目录")
    p_ana.add_argument("--paper-db", default="instock/data/paper_trading.db", help="模拟盘数据库路径")
    p_ana.add_argument("--notify", action="store_true", help="通过环境变量配置的 Webhook 推送报告")
    p_ana.set_defaults(func=_cmd_analyze)

    p_buy = sub.add_parser("paper-buy", help="模拟盘买入下单（执行 A 股 T+1 与风控检查）")
    p_buy.add_argument("--code", required=True)
    p_buy.add_argument("--name", default="")
    p_buy.add_argument("--qty", type=int, required=True)
    p_buy.add_argument("--price", type=float, required=True)
    p_buy.add_argument("--date", default="")
    p_buy.add_argument("--stop-loss", type=float, default=None)
    p_buy.add_argument("--take-profit", type=float, default=None)
    p_buy.add_argument("--reason", default="")
    p_buy.add_argument("--capital", type=float, default=200000.0)
    p_buy.add_argument("--paper-db", default="instock/data/paper_trading.db")
    p_buy.set_defaults(func=_cmd_paper_buy)

    p_sell = sub.add_parser("paper-sell", help="模拟盘卖出下单")
    p_sell.add_argument("--code", required=True)
    p_sell.add_argument("--qty", type=int, required=True)
    p_sell.add_argument("--price", type=float, required=True)
    p_sell.add_argument("--date", default="")
    p_sell.add_argument("--reason", default="")
    p_sell.add_argument("--paper-db", default="instock/data/paper_trading.db")
    p_sell.set_defaults(func=_cmd_paper_sell)

    p_st = sub.add_parser("paper-status", help="查看模拟盘账户与持仓")
    p_st.add_argument("--paper-db", default="instock/data/paper_trading.db")
    p_st.set_defaults(func=_cmd_paper_status)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
