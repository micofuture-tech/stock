#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests verifying Core 1.2 (CR-00..CR-10) screening gates and edge cases."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from instock.quant.core12_screener import (
    CORE12_MIN_CONSERVATIVE_RR,
    IndexSummary,
    MarketBreadth,
    compute_core12_indicators,
    evaluate_stock_core12,
    render_core12_screening_markdown,
    resample_completed_weekly,
    save_core12_screening_report,
)
from instock.quant.data_provider import normalize_hist_df


def _make_breakout_series(days: int = 300, breakout_close: float = 20.38) -> pd.DataFrame:
    """
    Construct a synthetic 300-bar Stage-2 uptrend with a clear prior advance,
    tight 20-day base around 19.35-20.15, and a high-volume breakout on the final bar.
    """
    base_date = datetime.date(2025, 9, 1)
    dates = pd.bdate_range(start=base_date, periods=days)
    rows = []
    for i, dt in enumerate(dates):
        if i < days - 65:
            c = 10.0 + (5.5 * i / (days - 65))
            o = c * 0.996
            h = c * 1.012
            lo = c * 0.988
            v = 100000.0
        elif i < days - 22:
            # Clear 43-bar Stage-2 flagpole from 15.5 -> 20.0
            frac = (i - (days - 65)) / 43.0
            c = 15.5 + 4.5 * frac
            o = c * 0.994
            h = c * 1.014
            lo = c * 0.988
            v = 120000.0
        elif i < days - 1:
            # Tight consolidation base below 20.15, above 19.45
            wave = np.sin((i - (days - 22)) * 0.6) * 0.25
            c = 19.80 + wave
            o = c - 0.04
            h = min(20.15, c + 0.14)
            lo = max(19.45, c - 0.14)
            v = 70000.0  # Volume contraction inside base
        else:
            o = 20.02
            lo = 19.98
            h = breakout_close + 0.06
            c = breakout_close
            v = 220000.0  # RVOL > 2.0
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": round(o, 2),
                "close": round(c, 2),
                "high": round(h, 2),
                "low": round(lo, 2),
                "volume": v,
            }
        )
    df = normalize_hist_df(pd.DataFrame(rows))
    assert df is not None
    return df


def _make_benchmark_series(days: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range(start=datetime.date(2025, 9, 1), periods=days)
    rows = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "open": 3800.0 + i * 0.5,
            "close": 3800.0 + i * 0.5,
            "high": 3810.0 + i * 0.5,
            "low": 3790.0 + i * 0.5,
            "volume": 1e8,
        }
        for i, dt in enumerate(dates)
    ]
    df = normalize_hist_df(pd.DataFrame(rows))
    assert df is not None
    return df


def test_core12_rejects_under_260_bars_warmup() -> None:
    short_df = _make_breakout_series(days=180)
    res = evaluate_stock_core12("000001", "sz000001", "测试新股", short_df)
    assert res is None


def test_core12_indicators_and_weekly_resampling() -> None:
    df = _make_breakout_series(days=300)
    ind = compute_core12_indicators(df)
    last = ind.iloc[-1]
    assert pd.notna(last["ma200"])
    assert pd.notna(last["rvol20"]) and last["rvol20"] > 2.0
    assert pytest.approx(last["macd_2h"], rel=1e-6) == 2.0 * last["macd_h"]

    weekly = resample_completed_weekly(df)
    assert len(weekly) >= 50
    assert pd.notna(weekly["w_ma50"].iloc[-1])


def test_core12_model_a_breakout_passes_2plus5_and_separates_stage2() -> None:
    df = _make_breakout_series(days=300, breakout_close=20.38)
    bench = _make_benchmark_series(days=300)

    cand = evaluate_stock_core12(
        code="600519",
        symbol="sh600519",
        name="测试趋势股",
        df=df,
        bench_df=bench,
        rs_rank=88.5,
        amount_cny=5.2e8,
        turnover_pct=2.3,
        data_source="tencent",
    )
    assert cand is not None
    assert cand.primary_model == "模型A：趋势突破"
    assert cand.pattern_status == "结构确认"
    assert cand.req1_clear_key_level and cand.req2_meaningful_zone
    assert cand.detail_score <= 5  # Stage-2 / VCP NEVER inflated as 6th detail
    assert cand.stage2_checks_passed is not None and cand.stage2_checks_passed >= 7
    assert cand.passed_2plus5
    assert cand.conservative_rr >= CORE12_MIN_CONSERVATIVE_RR
    assert cand.structure_stop < cand.entry_trigger < cand.first_target < cand.second_target
    assert "0.25%" in cand.risk_formula_note
    assert "未自评" in cand.psychology_gate
    assert len(cand.counter_evidence) >= 1


def test_core12_rejects_chased_breakout_with_low_rr() -> None:
    # Overextended close (+5.2% above pivot) compresses R:R below mandatory 1.5:1
    df = _make_breakout_series(days=300, breakout_close=21.20)
    bench = _make_benchmark_series(days=300)
    cand = evaluate_stock_core12(
        code="600519",
        symbol="sh600519",
        name="测试追高股",
        df=df,
        bench_df=bench,
        rs_rank=85.0,
        amount_cny=5.2e8,
    )
    assert cand is not None
    assert not cand.det5_conservative_rr_pass
    assert not cand.passed_2plus5


def test_core12_report_render_and_save(tmp_path: Path) -> None:
    df = _make_breakout_series(days=300)
    bench = _make_benchmark_series(days=300)
    cand = evaluate_stock_core12(
        code="600519",
        symbol="sh600519",
        name="测试趋势股",
        df=df,
        bench_df=bench,
        rs_rank=88.5,
        amount_cny=5.2e8,
        turnover_pct=2.3,
    )
    assert cand is not None
    result = {
        "rule_version": "Core 1.2 (2026-12-10)",
        "trade_date": cand.trade_date,
        "breadth": MarketBreadth(
            snapshot_time_bj="2026-12-27 21:00:00 CST",
            trade_date=cand.trade_date,
            total_symbols=5584,
            active_trading=5300,
            suspended_or_zero=284,
            st_count=150,
            advancing=2800,
            declining=2300,
            flat=200,
            adv_dec_ratio=1.22,
            limit_up_approx=65,
            limit_down_approx=12,
            total_amount_billion_cny=14500.0,
            bj_count=260,
        ),
        "indices": [
            IndexSummary(
                symbol="sh000001",
                name="上证指数",
                trade_date=cand.trade_date,
                close=3557.74,
                change_pct=-0.72,
                weekly_trend="上升",
                daily_trend="偏多",
                ma20=3520.0,
                ma50=3480.0,
                ma200=3300.0,
                rsi14=56.0,
                adx14=22.0,
                macd_h=5.2,
                bars=300,
            )
        ],
        "funnel": {
            "total_a_shares_snapshot": 5584,
            "active_trading": 5300,
            "after_exclude_st_and_delist": 5150,
            "after_liquidity_filter": 2000,
            "min_amount_million_cny": 100.0,
            "history_fetch_failed": 0,
            "insufficient_260d_warmup_excluded": 100,
            "valid_260d_evaluated": 1900,
            "matched_primary_model": 1,
            "passed_2plus5_hard_gate": 1,
            "watch_only_unconfirmed_or_rr_low": 0,
            "model_distribution": {"模型A：趋势突破": 1},
            "elapsed_seconds": 1.2,
        },
        "passed_candidates": [cand],
        "watch_candidates": [],
    }
    md = render_core12_screening_markdown(result)
    assert "Core 1.2 全市场 A 股选股筛选报告" in md
    assert "600519" in md
    assert "0.25%" in md
    saved = save_core12_screening_report(result, output_dir=tmp_path)
    assert saved["markdown"].exists() and saved["json"].exists()
