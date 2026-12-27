#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive unit tests for Phase 1 A-share quant modules."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from instock.quant.ai_analyzer import AIStockAnalyzer, LLMConfig
from instock.quant.broker_base import FeeConfig, OrderRequest, RiskConfig
from instock.quant.daily_report import render_daily_markdown, save_daily_report
from instock.quant.data_provider import (
    INSTOCK_HIST_COLUMNS,
    MultiSourceDataProvider,
    normalize_hist_df,
    normalize_symbol,
)
from instock.quant.paper_broker import PaperBroker
from instock.quant.qmt_broker import MiniQMTBroker, MiniQMTConfig, to_xt_stock_code
from instock.quant.signal_engine import analyze_stock_signals, get_board_limit_ratio


def _make_ohlcv(
    days: int = 90,
    start_price: float = 10.0,
    drift: float = 0.004,
    vol_boost_last: float = 1.0,
) -> pd.DataFrame:
    """Create a deterministic synthetic daily OHLCV DataFrame matching InStock schema."""
    rng = np.random.default_rng(42)
    base_date = datetime.date(2026, 6, 1)
    rows = []
    price = start_price
    for i in range(days):
        d = base_date + datetime.timedelta(days=i)
        ret = drift + float(rng.normal(0, 0.008))
        open_p = price * (1.0 + float(rng.normal(0, 0.003)))
        close_p = max(1.0, price * (1.0 + ret))
        high_p = max(open_p, close_p) * 1.012
        low_p = min(open_p, close_p) * 0.988
        vol = 50000.0 * (vol_boost_last if i == days - 1 else 1.0)
        rows.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "open": round(open_p, 2),
                "close": round(close_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "volume": vol,
            }
        )
        price = close_p
    df = normalize_hist_df(pd.DataFrame(rows))
    assert df is not None
    return df


# ---------------------------------------------------------------------------
# 1. Data Provider & Multi-Source Fallback Tests
# ---------------------------------------------------------------------------


def test_normalize_symbol_markets() -> None:
    assert normalize_symbol("600519") == ("600519", "sh")
    assert normalize_symbol("sh600519") == ("600519", "sh")
    assert normalize_symbol("000001.SZ") == ("000001", "sz")
    assert normalize_symbol("300750") == ("300750", "sz")
    assert normalize_symbol("830799") == ("830799", "bj")
    with pytest.raises(ValueError):
        normalize_symbol("123")


def test_normalize_hist_df_exact_instock_schema() -> None:
    raw = pd.DataFrame(
        [
            {"date": "2026-12-02", "open": 10.5, "close": 11.0, "high": 11.2, "low": 10.4, "volume": 1000},
            {"date": "2026-12-01", "open": 10.0, "close": 10.5, "high": 10.6, "low": 9.9, "volume": 800},
        ]
    )
    out = normalize_hist_df(raw)
    assert out is not None
    assert tuple(out.columns) == INSTOCK_HIST_COLUMNS
    assert list(out["date"]) == ["2026-12-01", "2026-12-02"]
    assert pytest.approx(out.loc[1, "ups_downs"], rel=1e-3) == 0.5
    assert pytest.approx(out.loc[1, "quote_change"], rel=1e-2) == 4.76


def test_multi_source_fallback_and_circuit_breaker() -> None:
    sample_df = _make_ohlcv(days=30)
    calls = {"eastmoney": 0, "tencent": 0}

    def fail_em(*args, **kwargs):
        calls["eastmoney"] += 1
        raise ConnectionError("Eastmoney rate limited")

    def ok_tx(*args, **kwargs):
        calls["tencent"] += 1
        return sample_df

    provider = MultiSourceDataProvider(
        provider_order=("eastmoney", "tencent"),
        providers={"eastmoney": fail_em, "tencent": ok_tx},
        failure_threshold=2,
        cooldown_seconds=300.0,
    )

    # First two calls fail on eastmoney and seamlessly fall back to tencent
    for _ in range(2):
        df, src = provider.fetch_hist_with_source("000001")
        assert df is not None and len(df) == 30
        assert src == "tencent"

    # Third call should skip eastmoney immediately because circuit breaker opened
    df3, src3 = provider.fetch_hist_with_source("000001")
    assert df3 is not None and src3 == "tencent"
    assert calls["eastmoney"] == 2
    assert calls["tencent"] == 3


# ---------------------------------------------------------------------------
# 2. Buy/Sell Point & Signal Engine Tests
# ---------------------------------------------------------------------------


def test_board_limit_ratios() -> None:
    assert get_board_limit_ratio("600519", "贵州茅台") == 0.10
    assert get_board_limit_ratio("300750", "宁德时代") == 0.20
    assert get_board_limit_ratio("688981", "中芯国际") == 0.20
    assert get_board_limit_ratio("830799", "北证标的") == 0.30
    assert get_board_limit_ratio("000001", "*ST测试") == 0.05


def test_signal_engine_uptrend_vs_downtrend_and_price_invariants() -> None:
    bull_df = _make_ohlcv(days=100, start_price=12.0, drift=0.005, vol_boost_last=1.6)
    bear_df = _make_ohlcv(days=100, start_price=25.0, drift=-0.006, vol_boost_last=1.8)

    bull_plan = analyze_stock_signals("600519", bull_df, name="测试多头", data_source="tencent")
    bear_plan = analyze_stock_signals("000001", bear_df, name="测试空头", data_source="tencent")

    assert bull_plan.score > bear_plan.score
    assert 0 <= bull_plan.score <= 100
    assert 0 <= bear_plan.score <= 100

    for plan in (bull_plan, bear_plan):
        assert plan.stop_loss < plan.buy_zone_low <= plan.buy_zone_high
        assert plan.take_profit_2 > plan.take_profit_1 > plan.buy_zone_high
        assert plan.support_1 >= plan.support_2
        assert plan.resistance_2 >= plan.resistance_1
        assert plan.risk_reward_ratio > 0
        assert 0.0 <= plan.suggested_position_pct <= 20.0
        assert len(plan.checklist) >= 3


# ---------------------------------------------------------------------------
# 3. AI Analyzer & Daily Report Tests
# ---------------------------------------------------------------------------


def test_ai_analyzer_rule_fallback_when_no_key() -> None:
    df = _make_ohlcv(days=80, drift=0.004)
    plan = analyze_stock_signals("300750", df, name="宁德时代", data_source="tencent")
    analyzer = AIStockAnalyzer(config=LLMConfig(api_key=""))
    summary = analyzer.analyze(plan)
    assert summary["mode"] == "rule_fallback"
    assert "core_view" in summary and "entry_plan_review" in summary


def test_ai_analyzer_openai_compatible_json_parsing() -> None:
    df = _make_ohlcv(days=80, drift=0.004)
    plan = analyze_stock_signals("600519", df, name="贵州茅台", data_source="eastmoney")

    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "core_view": "多头结构完整，逢回踩支撑位分批介入。",
                            "volume_price_analysis": "量能温和放大，均线多头排列。",
                            "entry_plan_review": "止损与第一目标盈亏比合理。",
                            "key_risks": ["大盘风格切换风险"],
                            "confidence": "高",
                        },
                        ensure_ascii=False,
                    )
                }
            }
        ]
    }
    fake_session = MagicMock()
    fake_session.post.return_value = fake_resp

    analyzer = AIStockAnalyzer(
        config=LLMConfig(api_key="test-key", base_url="https://example.invalid/v1", model="deepseek-chat"),
        session=fake_session,
    )
    enriched = analyzer.enrich_plans([plan], top_n=1)
    assert enriched[0].ai_summary is not None
    assert enriched[0].ai_summary["mode"] == "llm:deepseek-chat"
    assert enriched[0].ai_summary["confidence"] == "高"


def test_daily_report_render_and_save(tmp_path: Path) -> None:
    df = _make_ohlcv(days=80, drift=0.004)
    plan = analyze_stock_signals("000001", df, name="平安银行", data_source="tencent")
    plan.ai_summary = AIStockAnalyzer(config=LLMConfig(api_key="")).analyze(plan)

    md = render_daily_markdown([plan], report_date="2026-12-27")
    assert "A 股每日量化选股与买卖点分析报告" in md
    assert "000001" in md and "平安银行" in md

    saved = save_daily_report([plan], output_dir=tmp_path, report_date="2026-12-27")
    assert saved["markdown"].exists()
    assert saved["json"].exists()
    parsed = json.loads(saved["json"].read_text(encoding="utf-8"))
    assert parsed["report_date"] == "2026-12-27"
    assert len(parsed["plans"]) == 1


# ---------------------------------------------------------------------------
# 4. PaperBroker (T+1, Fees, Risk Controls) & MiniQMT Safety Tests
# ---------------------------------------------------------------------------


def test_paper_broker_a_share_rules_t_plus_1_fees_and_stops(tmp_path: Path) -> None:
    db_file = tmp_path / "paper.db"
    broker = PaperBroker(
        db_path=db_file,
        initial_capital=100000.0,
        risk_config=RiskConfig(max_single_position_ratio=0.25, max_daily_loss_ratio=0.03),
        fee_config=FeeConfig(),
    )

    # 1) Non-100-share buy must be rejected
    bad_lot = broker.place_order(
        OrderRequest(code="000001", name="平安银行", side="BUY", quantity=150, price=10.0, trade_date="2026-12-28")
    )
    assert not bad_lot.accepted
    assert "100" in bad_lot.message

    # 2) Exceeding 25% single-stock cap (30,000 / 100,000 = 30%) must be rejected
    too_big = broker.place_order(
        OrderRequest(code="000001", name="平安银行", side="BUY", quantity=3000, price=10.0, trade_date="2026-12-28")
    )
    assert not too_big.accepted
    assert "仓位上限" in too_big.message

    # 3) Valid buy: 2,000 shares @ 10.00 = 20,000 CNY
    buy_res = broker.place_order(
        OrderRequest(
            code="000001",
            name="平安银行",
            side="BUY",
            quantity=2000,
            price=10.0,
            trade_date="2026-12-28",
            stop_loss=9.5,
            take_profit=11.0,
        )
    )
    assert buy_res.accepted
    # Commission = max(5, 20000*0.00025)=5.0, transfer = 0.2 -> 5.20
    assert buy_res.fee == pytest.approx(5.2, abs=0.01)

    # 4) Same-day sell must be blocked by A-share T+1
    same_day_sell = broker.place_order(
        OrderRequest(code="000001", side="SELL", quantity=1000, price=10.5, trade_date="2026-12-28")
    )
    assert not same_day_sell.accepted
    assert "T+1" in same_day_sell.message

    # 5) Stop-loss & take-profit trigger detection
    sl_alerts = broker.check_stop_triggers({"000001": 9.4})
    assert len(sl_alerts) == 1 and sl_alerts[0]["trigger"] == "STOP_LOSS"
    tp_alerts = broker.check_stop_triggers({"000001": 11.2})
    assert len(tp_alerts) == 1 and tp_alerts[0]["trigger"] == "TAKE_PROFIT"

    # 6) Next trading day sell succeeds with stamp duty included
    next_day_sell = broker.place_order(
        OrderRequest(code="000001", side="SELL", quantity=2000, price=11.0, trade_date="2026-12-29")
    )
    assert next_day_sell.accepted
    # Sell turnover 22,000 -> comm 5.5 + stamp 11.0 + transfer 0.22 = 16.72
    assert next_day_sell.fee == pytest.approx(16.72, abs=0.02)

    acc = broker.get_account()
    assert acc.position_count == 0
    assert acc.total_pnl == pytest.approx(2000.0 - 5.2 - 16.72, abs=0.05)


def test_qmt_broker_dry_run_safety_switch() -> None:
    assert to_xt_stock_code("600519") == "600519.SH"
    assert to_xt_stock_code("000001") == "000001.SZ"
    assert to_xt_stock_code("830799") == "830799.BJ"

    qmt = MiniQMTBroker(MiniQMTConfig(userdata_path="", account_id="", allow_live_orders=False))
    res = qmt.place_order(OrderRequest(code="600519", side="BUY", quantity=100, price=1500.0))
    assert not res.accepted
    assert res.order_id == "DRYRUN-BLOCKED"
