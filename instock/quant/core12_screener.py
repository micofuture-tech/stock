#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core 1.2 Full-Market A-Share Screener & Rule Engine.

Faithfully implements the formal gates (F), qualitative enhancements (Q), and
candidate observations (C) specified in `Core 1.2 交易规则`:
  - CR-00: Rule status separation (F / Q / C / X / NA); no score inflation from Q/C items
  - CR-01/02: Completed-bar data acceptance, >=260 daily bar warmup, weekly resampling,
              full-market breadth, major benchmark context, RS line vs RS cross-sectional rank
  - CR-03: Market structure, key levels, exact OHLC geometry, Price Action / Candlestick
           patterns (atlas codes), and 4-stage pattern confirmation status
  - CR-04: Unique primary model assignment (Models A/B/C/D + Model E RS filter),
           Minervini Stage-2 8-point quality checklist (Q/C-02) & VCP observation (Q/C-03)
           applied ONLY to Models A/B
  - CR-05: Strict 2+5 hard gate (2 necessary conditions + >=2 of 5 details + mandatory
           conservative R:R >= 1.5:1 based on first realistic structural target)
  - CR-06: 0.25% single-trade risk / 0.75% max open risk / 1.0% daily stop-line formula
  - CR-10: Standard research-candidate output (explicitly marks psychology as unassessed
           -> research/watch candidate only, NOT live personal clearance)
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from instock.quant.data_provider import (
    MultiSourceDataProvider,
    _build_http_session,
    fetch_hist_tencent,
    normalize_hist_df,
    normalize_symbol,
)
from instock.quant.signal_engine import get_board_limit_ratio

logger = logging.getLogger(__name__)

# Core 1.2 CR-06 formal simulation/research risk guardrails
CORE12_SINGLE_RISK_RATIO = 0.0025   # 0.25% NAV per trade
CORE12_TOTAL_RISK_RATIO = 0.0075    # 0.75% NAV max concurrent risk
CORE12_DAILY_STOP_RATIO = 0.0100    # 1.00% NAV daily stop line
CORE12_MIN_CONSERVATIVE_RR = 1.50   # Hard mandatory detail #5
CORE12_ROUNDTRIP_COST_SLIP = 0.0025  # ~0.25% round-trip commission + stamp duty + transfer + slippage


@dataclass
class IndexSummary:
    symbol: str
    name: str
    trade_date: str
    close: float
    change_pct: float
    weekly_trend: str
    daily_trend: str
    ma20: float
    ma50: float
    ma200: float
    rsi14: float
    adx14: float
    macd_h: float
    bars: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class MarketBreadth:
    snapshot_time_bj: str
    trade_date: str
    total_symbols: int
    active_trading: int
    suspended_or_zero: int
    st_count: int
    advancing: int
    declining: int
    flat: int
    adv_dec_ratio: Optional[float]
    limit_up_approx: int
    limit_down_approx: int
    total_amount_billion_cny: float
    bj_count: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class Core12Candidate:
    """Standardized Core 1.2 screening & evaluation record for one A-share stock."""

    code: str
    symbol: str
    name: str
    trade_date: str
    data_source: str
    data_quality: str  # A / B / C / D
    daily_bars: int
    weekly_bars: int
    close: float
    change_pct: float
    amount_million_cny: float
    turnover_pct: float
    board_limit_pct: float

    # CR-02 / CR-03 Trends & Indicators
    weekly_trend: str
    daily_trend: str
    trend_stage: str  # 初段 / 中段 / 末段候选 / 整理
    ma5: float
    ma10: float
    ma20: float
    ma50: float
    ma150: float
    ma200: float
    ema10: float
    rsi14: float
    atr14: float
    adx14: float
    macd_h: float       # 基础柱 H = DIF - DEA
    macd_2h: float      # 双倍柱 2H = 2*(DIF - DEA)
    kdj_k: float
    kdj_d: float
    kdj_j: float
    rvol20: Optional[float]

    # Model E: Relative strength (RS line vs RS cross-sectional rank separated per CR-02/04)
    rs_rank: Optional[float]
    rs_line_up: bool
    ret_60d_pct: float
    ret_250d_pct: float
    dist_52w_high_pct: float
    above_52w_low_pct: float

    # CR-03 Pattern & 4-stage status
    key_level_price: float
    key_level_type: str
    pattern_codes: List[str]
    pattern_names: List[str]
    pattern_status: str  # 形态预警 / 观察候选 / 结构确认 / 形态失效

    # CR-04 Unique primary model + Q/C enhancements (non-scoring)
    primary_model: str
    model_reason: str
    excluded_models_note: str
    stage2_checks_passed: Optional[int]  # Q/C-02 only for Model A/B, else None
    stage2_details: List[str] = field(default_factory=list)
    vcp_observed: bool = False           # Q/C-03 only for Model A/B

    # CR-05 Unified 2+5 Hard Gate
    req1_clear_key_level: bool = False
    req2_meaningful_zone: bool = False
    det1_pattern_significant: bool = False
    det2_false_breakout: bool = False
    det3_pinbar_left_eye: bool = False
    det4_htf_aligned_or_reversal: bool = False
    det5_conservative_rr_pass: bool = False
    detail_score: int = 0  # 0..5
    passed_2plus5: bool = False

    # CR-05/06 Conditional Plan & Risk Formula
    entry_method: str = ""
    entry_trigger: float = 0.0
    structure_stop: float = 0.0
    first_target: float = 0.0
    second_target: float = 0.0
    unit_risk: float = 0.0
    conservative_rr: float = 0.0
    stop_distance_pct: float = 0.0
    stop_in_atr: float = 0.0
    risk_formula_note: str = ""

    # CR-05/10 Scenarios & Counter-Evidence
    bull_scenario: str = ""
    range_scenario: str = ""
    bear_scenario: str = ""
    counter_evidence: List[str] = field(default_factory=list)
    invalidation_condition: str = ""
    psychology_gate: str = "未自评（仅研究候选/观察，不可宣称个人实盘准入通过）"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _round2(val: float) -> float:
    return round(max(0.01, float(val)), 2)


def fetch_full_a_share_snapshot(
    node: str = "hs_a",
    page_size: int = 100,
    max_pages: int = 70,
    timeout: float = 12.0,
    session: Optional[requests.Session] = None,
) -> Tuple[pd.DataFrame, MarketBreadth]:
    """
    Fetch the entire China A-share market snapshot from Sina Finance (`hs_a`)
    and compute true full-market breadth metrics per CR-02 / CR-03.
    """
    sess = session or _build_http_session()
    sess.headers.update({"Referer": "https://finance.sina.com.cn/"})

    count_url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeStockCount"
    list_url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData"

    total_expected = 0
    try:
        rc = sess.get(count_url, params={"node": node}, timeout=timeout)
        rc.raise_for_status()
        total_expected = int(str(rc.json()).strip('"'))
    except Exception as exc:
        logger.warning("Failed to fetch Sina stock count: %s", exc)

    pages_needed = min(max_pages, math.ceil(total_expected / page_size) + 1) if total_expected > 0 else max_pages
    all_rows: List[Dict[str, object]] = []
    seen_symbols = set()

    for page in range(1, pages_needed + 1):
        rows = None
        for attempt in range(3):
            try:
                resp = sess.get(
                    list_url,
                    params={
                        "page": page,
                        "num": page_size,
                        "sort": "amount",
                        "asc": 0,
                        "node": node,
                    },
                    timeout=timeout,
                )
                resp.raise_for_status()
                rows = resp.json()
                break
            except Exception as exc:
                logger.warning("Sina snapshot page %d attempt %d failed: %s", page, attempt + 1, exc)
                time.sleep(0.6 * (attempt + 1))

        if not rows or not isinstance(rows, list):
            break

        new_in_page = 0
        for r in rows:
            sym = str(r.get("symbol", "")).lower()
            if not sym or sym in seen_symbols:
                continue
            seen_symbols.add(sym)
            all_rows.append(r)
            new_in_page += 1
        if len(rows) < page_size or new_in_page == 0:
            break
        if page % 10 == 0:
            time.sleep(0.2)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError("未能获取全市场 A 股快照数据（Sina 返回为空）。")

    for col in ("trade", "pricechange", "changepercent", "open", "high", "low", "settlement", "volume", "amount", "turnoverratio", "mktcap", "nmc"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    df["code"] = df["code"].astype(str).str.zfill(6)
    df["symbol"] = df["symbol"].astype(str).str.lower()
    df["name"] = df["name"].astype(str)

    active_mask = (df["trade"] > 0) & (df["volume"] > 0) & (df["amount"] > 0)
    active_df = df.loc[active_mask]
    st_mask = df["name"].str.upper().str.contains(r"^\*?S?ST|退", regex=True)
    bj_mask = df["symbol"].str.startswith("bj")

    adv = int((active_df["changepercent"] > 0).sum())
    dec = int((active_df["changepercent"] < 0).sum())
    flat = int((active_df["changepercent"] == 0).sum())

    # Approximate limit-up/down counts respecting board ratios
    limit_up = 0
    limit_down = 0
    for code, name, pct in zip(active_df["code"], active_df["name"], active_df["changepercent"]):
        try:
            lim = get_board_limit_ratio(code, name) * 100.0
        except ValueError:
            lim = 10.0
        if pct >= lim * 0.96:
            limit_up += 1
        elif pct <= -lim * 0.96:
            limit_down += 1

    bj_now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S CST")
    breadth = MarketBreadth(
        snapshot_time_bj=bj_now,
        trade_date="",  # Populated from verified completed daily K-line date
        total_symbols=int(len(df)),
        active_trading=int(len(active_df)),
        suspended_or_zero=int(len(df) - len(active_df)),
        st_count=int(st_mask.sum()),
        advancing=adv,
        declining=dec,
        flat=flat,
        adv_dec_ratio=round(adv / dec, 2) if dec > 0 else None,
        limit_up_approx=limit_up,
        limit_down_approx=limit_down,
        total_amount_billion_cny=round(float(active_df["amount"].sum()) / 1e8, 2),
        bj_count=int(bj_mask.sum()),
    )
    return df, breadth


def compute_core12_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Core 1.2 approved daily indicators (CR-02):
    MA5/10/20/50/150/200, EMA10, RSI(14), ATR(14), ADX(14), MACD(12,26,9) [H & 2H],
    KDJ(9,3,3), RVOL20, and candle geometry.
    """
    work = df.copy().sort_values("date").reset_index(drop=True)
    close = work["close"].astype(float)
    open_ = work["open"].astype(float)
    high = work["high"].astype(float)
    low = work["low"].astype(float)
    vol = work["volume"].astype(float)

    for period in (5, 10, 20, 50, 150, 200):
        work[f"ma{period}"] = close.rolling(window=period, min_periods=period).mean()

    work["ema10"] = close.ewm(span=10, adjust=False).mean()

    # MACD (12, 26, 9) - keep both base H and 2H clearly separated per CR-02
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    work["dif"] = ema12 - ema26
    work["dea"] = work["dif"].ewm(span=9, adjust=False).mean()
    work["macd_h"] = work["dif"] - work["dea"]
    work["macd_2h"] = 2.0 * work["macd_h"]

    # RSI(14) Wilder
    delta = close.diff()
    gain = delta.clip(lower=0.0).fillna(0.0)
    loss = (-delta).clip(lower=0.0).fillna(0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    work["rsi14"] = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)

    # TR & ATR(14) Wilder
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    work["tr"] = tr
    work["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    # ADX(14) Wilder (strength only, not direction)
    up_move = high.diff().fillna(0.0)
    down_move = (-low.diff()).fillna(0.0)
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=work.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=work.index)
    atr_safe = work["atr14"].replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_safe
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_safe
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    work["adx14"] = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().fillna(0.0)

    # KDJ(9, 3, 3) with explicit 50/50 initialization & zero-range guard
    low9 = low.rolling(window=9, min_periods=1).min()
    high9 = high.rolling(window=9, min_periods=1).max()
    rsv = ((close - low9) / (high9 - low9).replace(0.0, np.nan) * 100.0).fillna(50.0)
    k_arr = np.empty(len(work), dtype=float)
    d_arr = np.empty(len(work), dtype=float)
    kp, dp = 50.0, 50.0
    for idx, rv in enumerate(rsv.to_numpy()):
        kp = (2.0 / 3.0) * kp + (1.0 / 3.0) * rv
        dp = (2.0 / 3.0) * dp + (1.0 / 3.0) * kp
        k_arr[idx] = kp
        d_arr[idx] = dp
    work["kdj_k"] = k_arr
    work["kdj_d"] = d_arr
    work["kdj_j"] = 3.0 * k_arr - 2.0 * d_arr

    # RVOL20 using strictly prior 20 completed bars (shift(1)) per CR-02
    prior_vol20 = vol.shift(1).rolling(window=20, min_periods=20).mean()
    work["rvol20"] = vol / prior_vol20.replace(0.0, np.nan)
    work["vol_ma50"] = vol.rolling(window=50, min_periods=50).mean()

    # Exact CR-03 candle geometry
    rng = high - low
    work["body"] = (close - open_).abs()
    work["range"] = rng
    work["body_ratio"] = np.where(rng > 0, work["body"] / rng, np.nan)
    work["upper_shadow"] = high - np.maximum(open_, close)
    work["lower_shadow"] = np.minimum(open_, close) - low
    work["close_pos"] = np.where(rng > 0, (close - low) / rng, np.nan)

    return work


def resample_completed_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample completed daily bars into weekly OHLCV bars (ending Friday)."""
    work = df.copy()
    work["dt"] = pd.to_datetime(work["date"])
    work = work.set_index("dt").sort_index()
    weekly = pd.DataFrame(
        {
            "date": work["date"].resample("W-FRI").last(),
            "open": work["open"].resample("W-FRI").first(),
            "high": work["high"].resample("W-FRI").max(),
            "low": work["low"].resample("W-FRI").min(),
            "close": work["close"].resample("W-FRI").last(),
            "volume": work["volume"].resample("W-FRI").sum(),
        }
    ).dropna(subset=["open", "close", "high", "low"])
    weekly = weekly.reset_index(drop=True)
    weekly["w_ma20"] = weekly["close"].rolling(window=20, min_periods=20).mean()
    weekly["w_ma50"] = weekly["close"].rolling(window=50, min_periods=50).mean()
    return weekly


def classify_weekly_trend(weekly: pd.DataFrame) -> str:
    """Classify higher-timeframe weekly trend per CR-02 / CR-03."""
    if len(weekly) < 25:
        return "数据不足"
    last = weekly.iloc[-1]
    prev4 = weekly.iloc[-5] if len(weekly) >= 5 else weekly.iloc[0]
    close = float(last["close"])
    w_ma20 = float(last["w_ma20"]) if pd.notna(last["w_ma20"]) else np.nan
    w_ma50 = float(last["w_ma50"]) if pd.notna(last["w_ma50"]) else np.nan
    w_ma20_prev = float(prev4["w_ma20"]) if pd.notna(prev4["w_ma20"]) else np.nan

    recent_hi = float(weekly["high"].tail(12).max())
    prior_hi = float(weekly["high"].iloc[-24:-12].max()) if len(weekly) >= 24 else recent_hi
    recent_lo = float(weekly["low"].tail(12).min())
    prior_lo = float(weekly["low"].iloc[-24:-12].min()) if len(weekly) >= 24 else recent_lo

    if pd.notna(w_ma20) and close > w_ma20 and (pd.isna(w_ma20_prev) or w_ma20 >= w_ma20_prev * 0.995):
        if pd.isna(w_ma50) or (close > w_ma50 and recent_lo >= prior_lo * 0.97):
            return "上升"
        return "转换待确认"
    if pd.notna(w_ma20) and close < w_ma20 and (pd.isna(w_ma20_prev) or w_ma20 <= w_ma20_prev * 1.005):
        if pd.isna(w_ma50) or (close < w_ma50 and recent_hi <= prior_hi * 1.03):
            return "下降"
        return "转换待确认"
    return "区间"


def evaluate_index_benchmark(symbol: str, name: str, df: pd.DataFrame) -> IndexSummary:
    work = compute_core12_indicators(df)
    weekly = resample_completed_weekly(df)
    last = work.iloc[-1]
    w_trend = classify_weekly_trend(weekly)
    close = float(last["close"])
    ma20 = float(last["ma20"]) if pd.notna(last["ma20"]) else close
    ma50 = float(last["ma50"]) if pd.notna(last["ma50"]) else close
    ma200 = float(last["ma200"]) if pd.notna(last["ma200"]) else close
    if close > ma20 > ma50:
        d_trend = "偏多"
    elif close < ma20 < ma50:
        d_trend = "偏空"
    else:
        d_trend = "中性震荡"
    return IndexSummary(
        symbol=symbol,
        name=name,
        trade_date=str(last["date"]),
        close=_round2(close),
        change_pct=round(float(last["quote_change"]), 2),
        weekly_trend=w_trend,
        daily_trend=d_trend,
        ma20=_round2(ma20),
        ma50=_round2(ma50),
        ma200=_round2(ma200),
        rsi14=round(float(last["rsi14"]), 2),
        adx14=round(float(last["adx14"]), 2),
        macd_h=round(float(last["macd_h"]), 4),
        bars=int(len(work)),
    )


def _check_vcp_observation(work: pd.DataFrame) -> bool:
    """
    Qualitative VCP observation (C-03, non-scoring):
    Checks progressive range contraction across 3 sub-windows in the recent 30 bars
    plus volume dry-up in the rightmost 5 bars relative to 50-day average volume.
    """
    if len(work) < 60:
        return False
    tail30 = work.tail(30)
    w1 = tail30.iloc[0:10]
    w2 = tail30.iloc[10:20]
    w3 = tail30.iloc[20:30]

    def _span_pct(seg: pd.DataFrame) -> float:
        lo = float(seg["low"].min())
        hi = float(seg["high"].max())
        return (hi - lo) / max(lo, 0.01)

    s1, s2, s3 = _span_pct(w1), _span_pct(w2), _span_pct(w3)
    vol5 = float(work["volume"].tail(6).iloc[:-1].mean())  # 5 bars before breakout/last bar
    vol50 = float(work["vol_ma50"].iloc[-1]) if pd.notna(work["vol_ma50"].iloc[-1]) else float(work["volume"].tail(50).mean())
    return (s1 > s2 > s3) and (s3 <= 0.12) and (vol50 > 0) and (vol5 < vol50 * 0.90)


def _compute_rs_line_up(stock_df: pd.DataFrame, bench_df: Optional[pd.DataFrame]) -> bool:
    """Check whether RS line (stock_close / benchmark_close) is trending upward."""
    if bench_df is None or bench_df.empty:
        return False
    merged = pd.merge(
        stock_df[["date", "close"]],
        bench_df[["date", "close"]].rename(columns={"close": "bench_close"}),
        on="date",
        how="inner",
    )
    if len(merged) < 25:
        return False
    rs_line = merged["close"].astype(float) / merged["bench_close"].astype(float).replace(0.0, np.nan)
    rs_ma20 = rs_line.rolling(20).mean()
    if pd.isna(rs_ma20.iloc[-1]) or pd.isna(rs_ma20.iloc[-6]):
        return False
    return bool(rs_line.iloc[-1] > rs_ma20.iloc[-1] and rs_ma20.iloc[-1] > rs_ma20.iloc[-6])


def evaluate_stock_core12(
    code: str,
    symbol: str,
    name: str,
    df: pd.DataFrame,
    bench_df: Optional[pd.DataFrame] = None,
    rs_rank: Optional[float] = None,
    amount_cny: float = 0.0,
    turnover_pct: float = 0.0,
    data_source: str = "tencent",
) -> Optional[Core12Candidate]:
    """
    Evaluate a single A-share stock strictly under Core 1.2 (CR-02..CR-06).
    Returns None if data warmup (<260 completed daily bars) is insufficient.
    """
    if df is None or len(df) < 260:
        return None

    code6, _ = normalize_symbol(code)
    work = compute_core12_indicators(df)
    weekly = resample_completed_weekly(df)
    if len(weekly) < 50:
        return None

    last = work.iloc[-1]
    prev = work.iloc[-2]
    prev2 = work.iloc[-3]

    # Verify MA200 warmed up
    if pd.isna(last["ma200"]) or pd.isna(last["ma150"]) or pd.isna(last["ma50"]):
        return None

    close = float(last["close"])
    open_ = float(last["open"])
    high = float(last["high"])
    low = float(last["low"])
    ma5 = float(last["ma5"])
    ma10 = float(last["ma10"])
    ma20 = float(last["ma20"])
    ma50 = float(last["ma50"])
    ma150 = float(last["ma150"])
    ma200 = float(last["ma200"])
    ema10 = float(last["ema10"])
    atr14 = max(float(last["atr14"]), close * 0.01)
    rsi14 = float(last["rsi14"])
    adx14 = float(last["adx14"])
    macd_h = float(last["macd_h"])
    macd_2h = float(last["macd_2h"])
    kdj_k, kdj_d, kdj_j = float(last["kdj_k"]), float(last["kdj_d"]), float(last["kdj_j"])
    rvol20 = round(float(last["rvol20"]), 2) if pd.notna(last["rvol20"]) else None
    change_pct = round(float(last["quote_change"]), 2)
    limit_pct = round(get_board_limit_ratio(code6, name) * 100.0, 1)

    # Reject limit-up/down locked bars where entry cannot execute safely
    if abs(change_pct) >= limit_pct * 0.96:
        return None

    # 52-week stats (250 trading days)
    win250 = work.tail(250)
    high_52w = float(win250["high"].max())
    low_52w = float(win250["low"].min())
    dist_52w_high = round((high_52w - close) / max(high_52w, 0.01) * 100.0, 2)
    above_52w_low = round((close - low_52w) / max(low_52w, 0.01) * 100.0, 2)
    ret_60d = round((close / float(work["close"].iloc[-61]) - 1.0) * 100.0, 2)
    ret_250d = round((close / float(work["close"].iloc[-251]) - 1.0) * 100.0, 2)
    ma200_1m_ago = float(work["ma200"].iloc[-22]) if pd.notna(work["ma200"].iloc[-22]) else ma200

    weekly_trend = classify_weekly_trend(weekly)
    rs_line_up = _compute_rs_line_up(work, bench_df)

    # Daily trend classification
    if close > ma20 and ma20 > ma50 and ma50 >= ma150:
        daily_trend = "上升"
    elif close < ma20 and ma20 < ma50:
        daily_trend = "下降"
    elif close > ma20 and ma20 <= ma50:
        daily_trend = "转换候选"
    else:
        daily_trend = "横向整理"

    # Prior structural pivots (excluding current bar for clean breakout/false-break checks)
    prior20 = work.iloc[-21:-1]
    prior60 = work.iloc[-61:-1]
    prior120 = work.iloc[-121:-1]
    hi20 = float(prior20["high"].max())
    lo20 = float(prior20["low"].min())
    hi60 = float(prior60["high"].max())
    lo60 = float(prior60["low"].min())
    hi120 = float(prior120["high"].max())
    lo120 = float(prior120["low"].min())

    # Candle geometry on latest completed bar
    body = float(last["body"])
    rng = float(last["range"])
    body_ratio = float(last["body_ratio"]) if pd.notna(last["body_ratio"]) else 0.0
    lower_shadow = float(last["lower_shadow"])
    close_pos = float(last["close_pos"]) if pd.notna(last["close_pos"]) else 0.5
    avg_rng20 = float(prior20["range"].mean())

    # Strict CR-03/CR-05 Pinbar (PA01): body inside left eye [low, high] AND range > left eye range
    left_hi, left_lo = float(prev["high"]), float(prev["low"])
    left_rng = float(prev["range"])
    sig_body_hi, sig_body_lo = max(open_, close), min(open_, close)
    is_pa01_pinbar = (
        rng > 0
        and left_rng > 0
        and sig_body_hi <= left_hi
        and sig_body_lo >= left_lo
        and rng > left_rng
        and lower_shadow >= 1.8 * max(body, rng * 0.12)
        and close_pos >= 0.62
    )

    # K08 Bullish Engulfing (entity coverage per 图2校勘)
    prev_bear = float(prev["close"]) < float(prev["open"])
    curr_bull = close > open_
    is_k08_engulf = (
        prev_bear
        and curr_bull
        and open_ <= float(prev["close"]) * 1.005
        and close >= float(prev["open"])
        and body >= 0.8 * atr14
    )

    # K10 Piercing / K16 Morning Star
    prev2_bear = float(prev2["close"]) < float(prev2["open"])
    is_k16_morning_star = (
        prev2_bear
        and float(prev["body_ratio"]) < 0.35
        and curr_bull
        and close > (float(prev2["open"]) + float(prev2["close"])) / 2.0
    )

    # Detect key patterns & assign UNIQUE primary model (CR-04)
    pattern_codes: List[str] = []
    pattern_names: List[str] = []
    if is_pa01_pinbar:
        pattern_codes.append("PA01")
        pattern_names.append("看涨Pinbar(含左眼)")
    if is_k08_engulf:
        pattern_codes.append("K08")
        pattern_names.append("看涨实体吞没")
    if is_k16_morning_star:
        pattern_codes.append("K16")
        pattern_names.append("晨星反转")

    # Box detection (Model D): 60-day range bounded <= 22% with multiple boundary tests
    box_height_pct = (hi60 - lo60) / max(lo60, 0.01)
    touches_lo = int((prior60["low"] <= lo60 * 1.025).sum())
    touches_hi = int((prior60["high"] >= hi60 * 0.975).sum())
    is_box_env = (box_height_pct <= 0.24) and (touches_lo >= 2) and (touches_hi >= 2)

    # False breakdown check (PA05) near key support
    false_breakdown = False
    for lvl in (lo20, ma20, ma50, lo60):
        if low < lvl * 0.997 and close > lvl * 1.003 and close_pos >= 0.60 and curr_bull:
            false_breakdown = True
            break
    if false_breakdown:
        pattern_codes.append("PA05")
        pattern_names.append("假跌破收回")

    # Breakout & Pullback checks
    is_breakout_20 = (close > hi20) and (float(prev["close"]) <= hi20 * 1.005) and curr_bull and (close_pos >= 0.65)
    is_breakout_60 = (close > hi60) and (float(prev["close"]) <= hi60 * 1.005) and curr_bull and (close_pos >= 0.65)
    vol_expand = (rvol20 is not None) and (rvol20 >= 1.25)

    # Pullback volume contraction (prior 3-5 bars shrunk vs 20d avg)
    pb_vol_ratio = float(work["volume"].iloc[-5:-1].mean()) / max(float(prior20["volume"].mean()), 1.0)
    near_ma20 = abs(low - ma20) / ma20 <= 0.025 or (low <= ma20 <= close)
    near_ma50 = abs(low - ma50) / ma50 <= 0.025 or (low <= ma50 <= close)
    near_ma10 = abs(low - ma10) / ma10 <= 0.020 or (low <= ma10 <= close)
    # Check if stock had a recent pullback from 20-day high (between 3% and 14% off hi20)
    pullback_depth = (hi20 - low) / max(hi20, 0.01)
    is_orderly_pullback = (
        weekly_trend == "上升"
        and close > ma50
        and 0.03 <= pullback_depth <= 0.14
        and pb_vol_ratio <= 0.95
        and (near_ma10 or near_ma20 or near_ma50)
        and curr_bull
        and close_pos >= 0.60
    )

    # Assign UNIQUE primary model & key level + realistic structural target (CR-04 / CR-05)
    primary_model = ""
    model_reason = ""
    excluded_note = ""
    key_level_price = 0.0
    key_level_type = ""
    pattern_status = "观察候选"
    entry_method = ""
    entry_trigger = _round2(close)
    structure_stop = 0.0
    first_target = 0.0
    second_target = 0.0
    req2_meaningful_zone = False
    trend_stage = "中段"

    # Candidate A: Trend Breakout
    if (is_breakout_20 or is_breakout_60) and weekly_trend == "上升" and close > ma50:
        pivot = hi60 if is_breakout_60 else hi20
        ext_from_pivot = (close - pivot) / max(pivot, 0.01)
        if ext_from_pivot <= 0.055:  # Not overextended chasing
            primary_model = "模型A：趋势突破"
            key_level_price = _round2(pivot)
            key_level_type = "60日基底枢轴/前高" if is_breakout_60 else "20日整理枢轴/前高"
            pattern_codes.append("PA10" if vol_expand else "PA06")
            pattern_names.append("放量突破关键位" if vol_expand else "枢轴突破")
            pattern_status = "结构确认" if (vol_expand and close_pos >= 0.65) else "观察候选"
            req2_meaningful_zone = True
            model_reason = f"周线上升且收盘有效突破{key_level_type}（{key_level_price:.2f}），突破未过度延伸（+{ext_from_pivot*100:.1f}%）。"
            excluded_note = "非模型B（当前为突破扩张而非回调）；非模型C（无长期下行衰竭）；非模型D（已脱离箱体）。"
            entry_method = "突破确认/回踩枢轴低吸"
            entry_trigger = _round2(close)
            # Structural invalidation strictly below breakout bar low & pivot (CR-06: never artificially tighten above structure)
            structure_stop = _round2(min(low - 0.25 * atr14, pivot - 0.35 * atr14))
            # First realistic structural target: overhead 120d/52w high if meaningfully above, else conservative 1.8*base_height or 2.2*ATR
            overhead = [lvl for lvl in (hi120, high_52w) if lvl > entry_trigger + 1.2 * atr14]
            if overhead:
                first_target = _round2(min(overhead))
                second_target = _round2(max(max(overhead), first_target + 1.8 * atr14))
            else:
                # Blue-sky breakout (no 52w overhead resistance): project 60-day base/flagpole height from pivot
                base_span = max(hi60 - lo60, hi20 - lo20, 4.0 * atr14)
                first_target = _round2(max(pivot + 0.65 * base_span, entry_trigger + 3.0 * atr14))
                second_target = _round2(max(pivot + 1.15 * base_span, first_target + 2.5 * atr14))
            trend_stage = "初段" if ret_60d < 25 else ("末段候选" if ret_60d > 65 else "中段")

    # Candidate B: Trend Pullback
    elif is_orderly_pullback:
        primary_model = "模型B：趋势回调"
        if near_ma20:
            key_level_price, key_level_type = _round2(ma20), "MA20动态支撑区"
        elif near_ma10:
            key_level_price, key_level_type = _round2(ma10), "MA10短期支撑区"
        else:
            key_level_price, key_level_type = _round2(ma50), "MA50中期支撑区"
        pattern_codes.append("PA07")
        pattern_names.append("趋势缩量回调企稳")
        pattern_status = "结构确认" if (is_pa01_pinbar or is_k08_engulf or false_breakdown or (close > float(prev["high"]) and close_pos >= 0.65)) else "观察候选"
        req2_meaningful_zone = True
        model_reason = f"周/日上升趋势未坏，缩量回撤{pullback_depth*100:.1f}%至{key_level_type}（{key_level_price:.2f}）出现看涨拒绝。"
        excluded_note = "非模型A（尚未突破前高）；非模型C（顺势回调非逆势反转）；非模型D（高周期呈明确上升趋势）。"
        entry_method = "回踩企稳/突破信号K高点确认"
        entry_trigger = _round2(close)
        structure_stop = _round2(min(low, key_level_price) - 0.35 * atr14)
        # Per CR-04 Model B: first target is prior swing high!
        first_target = _round2(max(hi20, hi60 if hi60 > entry_trigger * 1.04 else hi20))
        second_target = _round2(max(high_52w, first_target + 1.5 * atr14))
        trend_stage = "初段" if ret_60d < 20 else ("末段候选" if ret_60d > 60 else "中段")

    # Candidate D: Box Range (lower boundary only, NEVER mid-range!)
    elif is_box_env and close <= lo60 + 0.30 * (hi60 - lo60) and curr_bull and (is_pa01_pinbar or is_k08_engulf or false_breakdown):
        primary_model = "模型D：箱体震荡"
        key_level_price = _round2(lo60)
        key_level_type = f"60日箱体下沿（区间 {lo60:.2f}-{hi60:.2f}）"
        pattern_codes.append("P12")
        pattern_names.append("箱体下沿企稳")
        pattern_status = "结构确认" if (false_breakdown or is_k08_engulf or (is_pa01_pinbar and close_pos >= 0.68)) else "观察候选"
        req2_meaningful_zone = True
        model_reason = f"60日箱体上下沿经多次测试（振幅{box_height_pct*100:.1f}%），现价位于下沿边缘出现看涨拒绝。"
        excluded_note = "非模型A/B（处于横向整理非趋势推进，不套用VCP）；非模型C（无明显长期单边下行衰竭）。"
        entry_method = "箱体下沿右侧确认"
        entry_trigger = _round2(close)
        structure_stop = _round2(min(low, lo60) - 0.4 * atr14)
        # Per CR-04 Model D: first target is box midline, second target is upper boundary!
        box_mid = (hi60 + lo60) / 2.0
        first_target = _round2(box_mid)
        second_target = _round2(hi60 * 0.99)
        trend_stage = "整理"

    # Candidate C: Bottom Reversal (strict confirmation required!)
    elif (
        weekly_trend in ("下降", "转换待确认")
        and close <= low_52w * 1.25
        and close > ma20
        and close > hi20
        and vol_expand
        and curr_bull
        and close_pos >= 0.68
        and (is_k08_engulf or is_k16_morning_star or false_breakdown or body >= 1.1 * atr14)
    ):
        primary_model = "模型C：顶底反转"
        key_level_price = _round2(hi20)
        key_level_type = "低位底部颈线/20日结构高点"
        pattern_codes.append("P04")
        pattern_names.append("底部颈线放量突破")
        pattern_status = "结构确认"
        req2_meaningful_zone = True
        model_reason = f"长期回落至52周低位区后，放量收盘突破底部颈线（{key_level_price:.2f}）并站上MA20。"
        excluded_note = "非模型A/B（周线尚未进入第二阶段多头，不套用趋势模板）；非模型D（为下行后颈线突破而非箱体均值回归）。"
        entry_method = "颈线突破确认/回踩颈线"
        entry_trigger = _round2(close)
        structure_stop = _round2(max(lo20 - 0.25 * atr14, entry_trigger - 2.2 * atr14))
        overhead_c = [lvl for lvl in (ma50, ma150, hi60, hi120) if lvl > entry_trigger * 1.05]
        first_target = _round2(min(overhead_c)) if overhead_c else _round2(entry_trigger + (hi20 - lo20))
        second_target = _round2(max(hi60, first_target + 1.5 * atr14))
        trend_stage = "反转初段候选"

    if not primary_model:
        return None

    # Validate stop & conservative R:R strictly per CR-05 / CR-06 (target NEVER back-solves stop!)
    if structure_stop >= entry_trigger - 0.02:
        return None

    stop_dist_pct = round((entry_trigger - structure_stop) / entry_trigger * 100.0, 2)
    stop_in_atr = round((entry_trigger - structure_stop) / max(atr14, 0.01), 2)
    # Reject structurally invalid stops that are absurdly tight (<0.5 ATR) or overly wide (>12%)
    if stop_in_atr < 0.5 or stop_dist_pct > 12.0:
        return None

    unit_cost = entry_trigger * CORE12_ROUNDTRIP_COST_SLIP
    unit_risk = round((entry_trigger - structure_stop) + unit_cost, 4)
    net_reward_t1 = (first_target - entry_trigger) - unit_cost
    conservative_rr = round(net_reward_t1 / unit_risk, 2) if unit_risk > 0 else 0.0

    # Minervini Stage-2 8-point quality checklist (Q/C-02 ONLY for Model A/B, non-scoring!)
    stage2_passed: Optional[int] = None
    stage2_details: List[str] = []
    vcp_observed = False
    if primary_model.startswith(("模型A", "模型B")):
        checks = [
            (close > ma150 and close > ma200, "1.股价>MA150且>MA200"),
            (ma150 > ma200, "2.MA150>MA200"),
            (ma200 > ma200_1m_ago, "3.MA200近1月向上"),
            (ma50 > ma150 and ma50 > ma200, "4.MA50>MA150且>MA200"),
            (above_52w_low >= 25.0, f"5.较52周低+{above_52w_low:.1f}%≥25%"),
            (dist_52w_high <= 25.0, f"6.距52周高-{dist_52w_high:.1f}%≤25%"),
            ((rs_rank is not None and rs_rank >= 70.0) and rs_line_up, f"7.RS排名({f'{rs_rank:.1f}' if rs_rank is not None else 'NA'})≥70且RS线向上"),
            (close > ma50, "8.股价>MA50"),
        ]
        stage2_passed = sum(1 for ok, _ in checks if ok)
        stage2_details = [f"{'✓' if ok else '×'} {label}" for ok, label in checks]
        vcp_observed = _check_vcp_observation(work)
        if vcp_observed and "PA11" not in pattern_codes:
            pattern_codes.append("PA11")
            pattern_names.append("VCP收缩观察(C-03)")

    # CR-05 Unified 2+5 Hard Filter (STRICT: no Q/C items added as 6th detail!)
    req1 = key_level_price > 0 and bool(key_level_type)
    req2 = req2_meaningful_zone
    det1 = (pattern_status == "结构确认") and (rng >= 0.85 * avg_rng20 or body_ratio >= 0.55)
    det2 = false_breakdown
    det3 = is_pa01_pinbar
    det4 = (weekly_trend == "上升") or (primary_model.startswith("模型C") and pattern_status == "结构确认")
    det5 = conservative_rr >= CORE12_MIN_CONSERVATIVE_RR

    detail_score = int(det1) + int(det2) + int(det3) + int(det4) + int(det5)
    passed_2plus5 = bool(req1 and req2 and (pattern_status == "结构确认") and detail_score >= 2 and det5)

    # Risk budget formula note per CR-06 (0.25% NAV per trade, 0.75% total, 1% daily stop)
    sample_100k_budget = 100000.0 * CORE12_SINGLE_RISK_RATIO
    sample_100k_shares = int(sample_100k_budget // unit_risk // 100) * 100
    risk_formula = (
        f"单笔风险预算=净值×0.25%（同时持仓总风险≤0.75%，单日止损线1%）；"
        f"每股计划风险1R={unit_risk:.3f}元（含0.25%往返费滑）；"
        f"股数=floor(预算/{unit_risk:.3f})向下取100股整数倍"
        f"（仅公式演示：若10万净值→预算250元→约{sample_100k_shares}股，未取得本人账户数据前不视作实盘指令）。"
    )

    # Counter-evidence & invalidation (mandatory per CR-05 Gate #5)
    counters: List[str] = []
    if rvol20 is not None and rvol20 < 1.0:
        counters.append(f"当日相对量能偏弱（RVOL20={rvol20:.2f}<1.0），若后续无补量易演变为假突破/弱反抽")
    if rsi14 > 72:
        counters.append(f"RSI(14)={rsi14:.1f}偏高，短线存在获利回吐波动风险")
    if ret_60d > 45:
        counters.append(f"近60日累计涨幅已达+{ret_60d:.1f}%，需防趋势末段加速派发")
    if not rs_line_up:
        counters.append("相对沪深300的RS线尚未形成明确向上斜率，需留意相对强度转弱")
    if not counters:
        counters.append(f"若次日放量跌回关键位{key_level_price:.2f}下方且无法收复，或大盘系统性转弱，则本结构失效")
    invalidation = f"收盘有效跌破结构失效位 {structure_stop:.2f} 元（- {stop_dist_pct:.2f}% / {stop_in_atr:.2f} ATR），无条件按计划止损退出"

    bull_sc = f"看涨情景：守住 {key_level_price:.2f} 元并获持续买盘跟随，优先测试第一目标 {first_target:.2f} 元，突破后看 {second_target:.2f} 元。"
    range_sc = f"震荡情景：在 {structure_stop:.2f}—{first_target:.2f} 区间缩量整理，观察是否形成“网球行为”并启动时间失效复核。"
    bear_sc = f"看跌/失效情景：放量跌破 {key_level_price:.2f} 且触发结构止损 {structure_stop:.2f}，按既定 1R 退出，禁止扛单或摊平。"

    return Core12Candidate(
        code=code6,
        symbol=symbol,
        name=name,
        trade_date=str(last["date"]),
        data_source=data_source,
        data_quality="B",  # Free public multi-source verified daily completed bars
        daily_bars=int(len(work)),
        weekly_bars=int(len(weekly)),
        close=_round2(close),
        change_pct=change_pct,
        amount_million_cny=round(amount_cny / 1e6, 2),
        turnover_pct=round(turnover_pct, 2),
        board_limit_pct=limit_pct,
        weekly_trend=weekly_trend,
        daily_trend=daily_trend,
        trend_stage=trend_stage,
        ma5=_round2(ma5),
        ma10=_round2(ma10),
        ma20=_round2(ma20),
        ma50=_round2(ma50),
        ma150=_round2(ma150),
        ma200=_round2(ma200),
        ema10=_round2(ema10),
        rsi14=round(rsi14, 2),
        atr14=round(atr14, 3),
        adx14=round(adx14, 2),
        macd_h=round(macd_h, 4),
        macd_2h=round(macd_2h, 4),
        kdj_k=round(kdj_k, 2),
        kdj_d=round(kdj_d, 2),
        kdj_j=round(kdj_j, 2),
        rvol20=rvol20,
        rs_rank=round(rs_rank, 1) if rs_rank is not None else None,
        rs_line_up=rs_line_up,
        ret_60d_pct=ret_60d,
        ret_250d_pct=ret_250d,
        dist_52w_high_pct=dist_52w_high,
        above_52w_low_pct=above_52w_low,
        key_level_price=key_level_price,
        key_level_type=key_level_type,
        pattern_codes=pattern_codes,
        pattern_names=pattern_names,
        pattern_status=pattern_status,
        primary_model=primary_model,
        model_reason=model_reason,
        excluded_models_note=excluded_note,
        stage2_checks_passed=stage2_passed,
        stage2_details=stage2_details,
        vcp_observed=vcp_observed,
        req1_clear_key_level=req1,
        req2_meaningful_zone=req2,
        det1_pattern_significant=det1,
        det2_false_breakout=det2,
        det3_pinbar_left_eye=det3,
        det4_htf_aligned_or_reversal=det4,
        det5_conservative_rr_pass=det5,
        detail_score=detail_score,
        passed_2plus5=passed_2plus5,
        entry_method=entry_method,
        entry_trigger=entry_trigger,
        structure_stop=structure_stop,
        first_target=first_target,
        second_target=second_target,
        unit_risk=unit_risk,
        conservative_rr=conservative_rr,
        stop_distance_pct=stop_dist_pct,
        stop_in_atr=stop_in_atr,
        risk_formula_note=risk_formula,
        bull_scenario=bull_sc,
        range_scenario=range_sc,
        bear_scenario=bear_sc,
        counter_evidence=counters,
        invalidation_condition=invalidation,
    )


def run_full_market_core12_screen(
    min_amount_cny: float = 1e8,
    exclude_bj: bool = False,
    max_stocks: Optional[int] = None,
    max_workers: int = 16,
    cache_dir: Optional[str | Path] = "instock/cache/core12_hist",
    start_date: str = "20250601",
    end_date: Optional[str] = None,
) -> Dict[str, object]:
    """
    Execute a full-market A-share screening pipeline strictly under Core 1.2:
      1. Pull complete A-share snapshot (~5,500+ symbols) & compute true market breadth
      2. Fetch major index benchmarks (上证/深成/沪深300/创业板)
      3. Filter active non-ST liquid universe, fetch >=260-bar qfq daily K-lines concurrently
      4. Compute true cross-sectional RS percentile rank across all valid histories
      5. Evaluate every stock through CR-02..CR-06 (unique model + strict 2+5 + R:R >= 1.5)
    """
    t_start = time.monotonic()
    end_ymd = end_date or datetime.date.today().strftime("%Y%m%d")
    cache_root = Path(cache_dir) if cache_dir else None
    if cache_root:
        cache_root.mkdir(parents=True, exist_ok=True)

    # 1. Full market snapshot & breadth
    snap_df, breadth = fetch_full_a_share_snapshot()

    # 2. Benchmark indices (using Tencent day K-line)
    bench_specs = [
        ("sh000001", "上证指数"),
        ("sz399001", "深证成指"),
        ("sh000300", "沪深300"),
        ("sz399006", "创业板指"),
    ]
    index_summaries: List[IndexSummary] = []
    hs300_df: Optional[pd.DataFrame] = None
    for bsym, bname in bench_specs:
        try:
            bdf = fetch_hist_tencent(bsym, start_date=start_date, end_date=end_ymd, adjust="")
            if bdf is not None and len(bdf) >= 200:
                index_summaries.append(evaluate_index_benchmark(bsym, bname, bdf))
                if bsym == "sh000300":
                    hs300_df = bdf
        except Exception as exc:
            logger.warning("Benchmark fetch failed for %s: %s", bsym, exc)

    latest_trade_date = index_summaries[0].trade_date if index_summaries else datetime.date.today().strftime("%Y-%m-%d")
    breadth.trade_date = latest_trade_date

    # 3. Transparent Stage-1 liquidity & risk-warning pre-filter
    work_snap = snap_df.copy()
    active_df = work_snap.loc[(work_snap["trade"] > 0) & (work_snap["volume"] > 0) & (work_snap["amount"] > 0)]
    non_st_df = active_df.loc[~active_df["name"].str.upper().str.contains(r"^\*?S?ST|退", regex=True)]
    if exclude_bj:
        non_st_df = non_st_df.loc[~non_st_df["symbol"].str.startswith("bj")]
    liquid_df = non_st_df.loc[non_st_df["amount"] >= min_amount_cny].sort_values("amount", ascending=False)
    if max_stocks is not None and max_stocks > 0:
        liquid_df = liquid_df.head(max_stocks)

    # 4. Concurrent 260+ bar qfq daily K-line fetch with optional disk cache
    records = liquid_df[["code", "symbol", "name", "amount", "turnoverratio"]].to_dict("records")
    shared_fallback = MultiSourceDataProvider(
        provider_order=("sina", "eastmoney"),
        timeout=6.0,
        failure_threshold=2,
        cooldown_seconds=600.0,
    )

    def _load_or_fetch(rec: Dict[str, object]) -> Tuple[Dict[str, object], Optional[pd.DataFrame], str]:
        sym = str(rec["symbol"])
        code = str(rec["code"])
        cpath = (cache_root / f"{latest_trade_date}_{sym}_qfq.pkl.gz") if cache_root else None
        if cpath and cpath.exists():
            try:
                return rec, pd.read_pickle(cpath, compression="gzip"), "tencent(cache)"
            except Exception:
                pass
        df_hist = None
        src = "tencent"
        for attempt in range(2):
            try:
                df_hist = fetch_hist_tencent(sym, start_date=start_date, end_date=end_ymd, adjust="qfq", timeout=8.0)
                if df_hist is not None and not df_hist.empty:
                    break
            except Exception:
                time.sleep(0.2 * (attempt + 1))
        if df_hist is None or df_hist.empty:
            df_hist, alt_src = shared_fallback.fetch_hist_with_source(
                code, start_date=start_date, end_date=end_ymd, adjust="qfq"
            )
            if alt_src:
                src = alt_src
        if cpath and df_hist is not None and len(df_hist) >= 260:
            try:
                df_hist.to_pickle(cpath, compression="gzip")
            except Exception:
                pass
        return rec, df_hist, src

    fetched_items: List[Tuple[Dict[str, object], pd.DataFrame, str]] = []
    insufficient_warmup = 0
    fetch_failed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for rec, df_hist, src in ex.map(_load_or_fetch, records):
            if df_hist is None or df_hist.empty:
                fetch_failed += 1
                continue
            # Enforce completed-bar cutoff
            df_hist = df_hist.loc[df_hist["date"] <= latest_trade_date].reset_index(drop=True)
            if len(df_hist) < 260:
                insufficient_warmup += 1
                continue
            fetched_items.append((rec, df_hist, src))

    # 5. Compute true cross-sectional RS score & percentile rank (0..99) across valid universe
    rs_raw_scores: Dict[str, float] = {}
    for rec, df_hist, _ in fetched_items:
        code = str(rec["code"])
        c_now = float(df_hist["close"].iloc[-1])
        c_60 = float(df_hist["close"].iloc[-61])
        c_120 = float(df_hist["close"].iloc[-121])
        c_250 = float(df_hist["close"].iloc[-251])
        # Weighted relative momentum (40% 60d + 30% 120d + 30% 250d)
        rs_raw_scores[code] = 0.40 * (c_now / c_60 - 1.0) + 0.30 * (c_now / c_120 - 1.0) + 0.30 * (c_now / c_250 - 1.0)

    rs_series = pd.Series(rs_raw_scores)
    rs_ranks: Dict[str, float] = (
        (rs_series.rank(pct=True) * 99.0).to_dict() if not rs_series.empty else {}
    )

    # 6. Evaluate every valid stock under Core 1.2
    passed_candidates: List[Core12Candidate] = []
    watch_candidates: List[Core12Candidate] = []
    model_counts: Dict[str, int] = {}

    for rec, df_hist, src in fetched_items:
        code = str(rec["code"])
        cand = evaluate_stock_core12(
            code=code,
            symbol=str(rec["symbol"]),
            name=str(rec["name"]),
            df=df_hist,
            bench_df=hs300_df,
            rs_rank=rs_ranks.get(code),
            amount_cny=float(rec["amount"]),
            turnover_pct=float(rec["turnoverratio"]),
            data_source=src,
        )
        if cand is None:
            continue
        model_counts[cand.primary_model] = model_counts.get(cand.primary_model, 0) + 1
        if cand.passed_2plus5:
            passed_candidates.append(cand)
        else:
            watch_candidates.append(cand)

    # Sort passed candidates by: detail_score desc -> RS rank desc -> conservative R:R desc
    passed_candidates.sort(
        key=lambda c: (c.detail_score, c.rs_rank or 0.0, c.conservative_rr),
        reverse=True,
    )
    watch_candidates.sort(
        key=lambda c: (c.detail_score, c.conservative_rr, c.rs_rank or 0.0),
        reverse=True,
    )

    funnel = {
        "total_a_shares_snapshot": breadth.total_symbols,
        "active_trading": breadth.active_trading,
        "after_exclude_st_and_delist": int(len(non_st_df)),
        "after_liquidity_filter": int(len(liquid_df)),
        "min_amount_million_cny": round(min_amount_cny / 1e6, 2),
        "history_fetch_failed": fetch_failed,
        "insufficient_260d_warmup_excluded": insufficient_warmup,
        "valid_260d_evaluated": int(len(fetched_items)),
        "matched_primary_model": int(len(passed_candidates) + len(watch_candidates)),
        "passed_2plus5_hard_gate": int(len(passed_candidates)),
        "watch_only_unconfirmed_or_rr_low": int(len(watch_candidates)),
        "model_distribution": model_counts,
        "elapsed_seconds": round(time.monotonic() - t_start, 1),
    }

    return {
        "rule_version": "Core 1.2 (2026-12-10)",
        "trade_date": latest_trade_date,
        "breadth": breadth,
        "indices": index_summaries,
        "funnel": funnel,
        "passed_candidates": passed_candidates,
        "watch_candidates": watch_candidates,
    }


def render_core12_screening_markdown(result: Dict[str, object], top_n_detail: int = 20) -> str:
    """Render a Core 1.2 (CR-10) compliant full-market screening report in Markdown."""
    breadth: MarketBreadth = result["breadth"]  # type: ignore
    indices: List[IndexSummary] = result["indices"]  # type: ignore
    funnel: Dict[str, object] = result["funnel"]  # type: ignore
    passed: List[Core12Candidate] = result["passed_candidates"]  # type: ignore
    watch: List[Core12Candidate] = result["watch_candidates"]  # type: ignore
    trade_date = str(result["trade_date"])

    lines: List[str] = [
        f"# Core 1.2 全市场 A 股选股筛选报告（{trade_date} 收盘）",
        "",
        f"> **规则版本**：{result['rule_version']} | **数据抓取时间**：{breadth.snapshot_time_bj} | **口径**：已完成日线 & 周线（前复权 qfq，≥260交易日预热）",
        "> **准入声明（CR-00 / CR-05）**：因未采集个人盘前心理自评与账户净值授权，本报告全部入选标的均为 **研究候选/观察名单**，不构成个人实盘准入通过或投资建议。",
        "",
        "## 一、大盘环境与全市场广度验收（CR-02 / CR-03）",
        "",
        f"- **全市场快照**：共抓取 `{breadth.total_symbols}` 只 A 股（正常交易 `{breadth.active_trading}`、停牌/零成交 `{breadth.suspended_or_zero}`、ST/退市警示 `{breadth.st_count}`、北交所 `{breadth.bj_count}`）。",
        f"- **市场广度**：上涨 **{breadth.advancing}** 家 / 下跌 **{breadth.declining}** 家 / 平盘 **{breadth.flat}** 家（涨跌比 `{breadth.adv_dec_ratio}`），近似涨停 `{breadth.limit_up_approx}` 家 / 近似跌停 `{breadth.limit_down_approx}` 家，全市场总成交额 **{breadth.total_amount_billion_cny:.2f} 亿元**。",
        "",
        "| 指数 | 交易日 | 收盘 | 涨跌幅 | 周线趋势 | 日线结构 | MA20 | MA50 | MA200 | RSI14 | ADX14 | MACD(H) |",
        "| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for idx in indices:
        lines.append(
            f"| {idx.name} (`{idx.symbol}`) | {idx.trade_date} | {idx.close:.2f} | {idx.change_pct:+.2f}% | "
            f"{idx.weekly_trend} | {idx.daily_trend} | {idx.ma20:.2f} | {idx.ma50:.2f} | {idx.ma200:.2f} | "
            f"{idx.rsi14:.1f} | {idx.adx14:.1f} | {idx.macd_h:+.4f} |"
        )

    weekly_down = [idx.name for idx in indices if "下降" in str(idx.weekly_trend)]
    weak_breadth = breadth.adv_dec_ratio is not None and breadth.adv_dec_ratio < 0.5
    if weekly_down or weak_breadth:
        lines.extend(
            [
                "",
                "> [!WARNING]",
                "> **大盘环境警报（CR-03 / CR-05 / CR-06）**："
                + (f"{'、'.join(weekly_down)} 周线趋势为“下降”；" if weekly_down else "")
                + (f"全市场涨跌比仅 `{breadth.adv_dec_ratio}`，广度显著偏弱。" if weak_breadth else ""),
                "> 按 Core 1.2：大盘周线逆风时，做多模型 A/B 的准入第1条（大级别方向一致）不成立或存疑，"
                "所有候选仅可作为观察/研究；若仍需执行，应降低单笔风险（≤0.25% 或更低）、减少同时持仓数，"
                "并优先等待指数周线企稳后再考虑触发。",
            ]
        )

    lines.extend(
        [
            "",
            "## 二、全市场筛选漏斗统计（CR-01 / CR-02 / CR-05）",
            "",
            f"1. 全市场 A 股快照：`{funnel['total_a_shares_snapshot']}` 只 → 剔除停牌/零成交：`{funnel['active_trading']}` 只 → 剔除 ST/退市警示：`{funnel['after_exclude_st_and_delist']}` 只",
            f"2. 流动性过滤（当日成交额 ≥ `{funnel['min_amount_million_cny']}` 百万元）：`{funnel['after_liquidity_filter']}` 只",
            f"3. 260 日线预热验收（剔除上市不足 260 交易日 `{funnel['insufficient_260d_warmup_excluded']}` 只、抓取失败 `{funnel['history_fetch_failed']}` 只）：有效深度评估 **`{funnel['valid_260d_evaluated']}`** 只",
            f"4. 匹配唯一主模型（模型 A/B/C/D）：`{funnel['matched_primary_model']}` 只（分布：`{json.dumps(funnel['model_distribution'], ensure_ascii=False)}`）",
            f"5. **通过统一 2+5 硬性过滤（两必要 + 形态结构确认 + ≥2/5细节 + 保守 R:R ≥ 1.5:1）**：**`{funnel['passed_2plus5_hard_gate']}`** 只（其余 `{funnel['watch_only_unconfirmed_or_rr_low']}` 只降级为观察候选）",
            f"6. 本次全量筛选耗时：`{funnel['elapsed_seconds']}` 秒",
            "",
            f"## 三、通过 Core 1.2 统一 2+5 硬闸门的研究候选（共 {len(passed)} 只，展示前 {min(len(passed), top_n_detail)} 只）",
            "",
        ]
    )

    if not passed:
        lines.append("> 本交易日全市场无标的完全满足 Core 1.2 统一 2+5 硬性闸门（按 CR-01/CR-08：无合格信号时坚持等待，不为报告制造机会）。")
    else:
        lines.extend(
            [
                "| 排名 | 代码 | 名称 | 唯一主模型 | 收盘(涨跌) | 成交额(亿) | 2+5细节 | 保守R:R | RS排名 | 趋势模板(Q) | 触发参考 | 结构止损 | 第一目标 | 形态(四级状态) |",
                "| ---: | :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for rank, c in enumerate(passed[:top_n_detail], 1):
            s2_str = f"{c.stage2_checks_passed}/8" if c.stage2_checks_passed is not None else "NA"
            rs_str = f"{c.rs_rank:.0f}{'↑' if c.rs_line_up else ''}" if c.rs_rank is not None else "NA"
            pats = ",".join(c.pattern_codes) if c.pattern_codes else "-"
            lines.append(
                f"| {rank} | `{c.code}` | {c.name} | {c.primary_model} | {c.close:.2f} ({c.change_pct:+.2f}%) | "
                f"{c.amount_million_cny/100:.2f} | **{c.detail_score}/5** | **{c.conservative_rr:.2f}:1** | "
                f"{rs_str} | {s2_str} | {c.entry_trigger:.2f} | {c.structure_stop:.2f} | {c.first_target:.2f} | "
                f"{pats} ({c.pattern_status}) |"
            )

        lines.extend(["", "## 四、重点入选标的 Core 1.2 条件计划详情（CR-05 / CR-06 / CR-10）", ""])
        for rank, c in enumerate(passed[: min(10, top_n_detail)], 1):
            det_flags = (
                f"①形态显著={'✓' if c.det1_pattern_significant else '×'} | "
                f"②假跌破={'✓' if c.det2_false_breakout else '×'} | "
                f"③Pinbar左眼={'✓' if c.det3_pinbar_left_eye else '×'} | "
                f"④高周期/反转={'✓' if c.det4_htf_aligned_or_reversal else '×'} | "
                f"⑤保守R:R≥1.5={'✓' if c.det5_conservative_rr_pass else '×'}"
            )
            lines.extend(
                [
                    f"### {rank}. `{c.code}` {c.name} — {c.primary_model}（{c.trend_stage}）",
                    f"- **数据验收**：源 `{c.data_source}`（评级 `{c.data_quality}`），已完成日线 `{c.daily_bars}` 根 / 周线 `{c.weekly_bars}` 根，截止 `{c.trade_date}`。",
                    f"- **主模型与排除说明**：{c.model_reason} {c.excluded_models_note}",
                    f"- **关键位与形态**：{c.key_level_type} `{c.key_level_price:.2f}`；形态 `{', '.join(c.pattern_names)}`（编号 `{', '.join(c.pattern_codes)}`，状态：**{c.pattern_status}**）。",
                    f"- **统一 2+5 逐项**：必要①关键位✓、必要②阶段/边缘✓；细节 **{c.detail_score}/5**（{det_flags}）。",
                    f"- **指标与相对强度**：周线 `{c.weekly_trend}` / 日线 `{c.daily_trend}`；MA20 `{c.ma20:.2f}` / MA50 `{c.ma50:.2f}` / MA200 `{c.ma200:.2f}`；RSI14 `{c.rsi14:.1f}` / ADX14 `{c.adx14:.1f}` / ATR14 `{c.atr14:.2f}` / RVOL20 `{c.rvol20}`；RS排名 `{c.rs_rank}`（RS线{'向上' if c.rs_line_up else '未向上'}）。",
                ]
            )
            if c.stage2_details:
                lines.append(
                    f"- **第二阶段趋势质量参考（Q/C-02，不额外加分）**：`{c.stage2_checks_passed}/8`（{'；'.join(c.stage2_details)}）；VCP收缩观察(C-03)：`{'是' if c.vcp_observed else '否'}`。"
                )
            lines.extend(
                [
                    f"- **条件计划**：触发方式「{c.entry_method}」参考价 `{c.entry_trigger:.2f}` | 结构止损 `{c.structure_stop:.2f}`（-{c.stop_distance_pct:.2f}% / {c.stop_in_atr:.2f} ATR）| 第一结构目标 `{c.first_target:.2f}` | 第二参考目标 `{c.second_target:.2f}` | **保守 R:R = `{c.conservative_rr:.2f}:1`**。",
                    f"- **风险预算（CR-06）**：{c.risk_formula_note}",
                    f"- **三情景**：",
                    f"  - {c.bull_scenario}",
                    f"  - {c.range_scenario}",
                    f"  - {c.bear_scenario}",
                    f"- **反方证据与失效条件**：{'；'.join(c.counter_evidence)}。失效：{c.invalidation_condition}。",
                    f"- **心理闸门**：{c.psychology_gate}",
                    "",
                ]
            )

    if watch:
        lines.extend(
            [
                f"## 五、次级观察候选（匹配主模型但未通过 2+5 确认或保守 R:R<1.5，展示前 {min(10, len(watch))} 只）",
                "",
                "| 代码 | 名称 | 主模型 | 形态状态 | 2+5细节 | 保守R:R | 关键位 | 未通过主因 |",
                "| :--- | :--- | :--- | :--- | :---: | ---: | ---: | :--- |",
            ]
        )
        for c in watch[:10]:
            reasons = []
            if c.pattern_status != "结构确认":
                reasons.append(f"形态仅{c.pattern_status}")
            if not c.det5_conservative_rr_pass:
                reasons.append(f"保守R:R={c.conservative_rr:.2f}<1.5")
            if c.detail_score < 2:
                reasons.append(f"细节仅{c.detail_score}/5")
            lines.append(
                f"| `{c.code}` | {c.name} | {c.primary_model} | {c.pattern_status} | {c.detail_score}/5 | "
                f"{c.conservative_rr:.2f}:1 | {c.key_level_price:.2f} | {'、'.join(reasons) or '观察'} |"
            )

    return "\n".join(lines).strip() + "\n"


def save_core12_screening_report(
    result: Dict[str, object],
    output_dir: str | Path = "instock/reports",
    top_n_detail: int = 20,
) -> Dict[str, Path]:
    """Save Core 1.2 full-market screening results as Markdown + JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trade_date = str(result["trade_date"])

    md_text = render_core12_screening_markdown(result, top_n_detail=top_n_detail)
    md_path = out / f"core12_screen_{trade_date}.md"
    json_path = out / f"core12_screen_{trade_date}.json"

    md_path.write_text(md_text, encoding="utf-8")
    serializable = {
        "rule_version": result["rule_version"],
        "trade_date": trade_date,
        "breadth": result["breadth"].to_dict(),  # type: ignore
        "indices": [idx.to_dict() for idx in result["indices"]],  # type: ignore
        "funnel": result["funnel"],
        "passed_candidates": [c.to_dict() for c in result["passed_candidates"]],  # type: ignore
        "watch_candidates": [c.to_dict() for c in result["watch_candidates"][:50]],  # type: ignore
    }
    json_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"markdown": md_path, "json": json_path}
