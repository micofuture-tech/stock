#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A-Share Buy/Sell Point & Technical Scoring Engine.

Computes pure NumPy/Pandas indicators (no mandatory C TA-Lib compilation),
scores each stock on trend/momentum/volume/structure, and outputs concrete
A-share entry zones, support/resistance levels, stop-loss, take-profit targets,
risk/reward ratio, position sizing, and risk warnings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from instock.quant.data_provider import normalize_symbol


def get_board_limit_ratio(code: str, name: str = "") -> float:
    """Return A-share daily price-limit ratio based on board & ST status."""
    code6, _ = normalize_symbol(code)
    upper_name = (name or "").upper()
    is_st = upper_name.startswith(("ST", "*ST", "S*ST", "SST"))

    if code6.startswith(("300", "301", "688", "689")):
        return 0.20
    if code6.startswith(("4", "8", "92")):
        return 0.30
    if is_st:
        return 0.05
    return 0.10


def _round_price(value: float) -> float:
    return round(max(0.01, float(value)), 2)


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute core technical indicators on a normalized OHLCV DataFrame.
    Input must contain columns: date, open, close, high, low, volume.
    """
    if df is None or len(df) < 20:
        raise ValueError("Need at least 20 daily bars to compute reliable indicators.")

    work = df.copy().sort_values("date").reset_index(drop=True)
    close = work["close"].astype(float)
    high = work["high"].astype(float)
    low = work["low"].astype(float)
    vol = work["volume"].astype(float)

    # Moving averages
    for period in (5, 10, 20, 60, 120, 250):
        work[f"ma{period}"] = close.rolling(window=period, min_periods=1).mean()

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    work["dif"] = ema12 - ema26
    work["dea"] = work["dif"].ewm(span=9, adjust=False).mean()
    work["macd_hist"] = 2.0 * (work["dif"] - work["dea"])

    # KDJ (9, 3, 3)
    low_9 = low.rolling(window=9, min_periods=1).min()
    high_9 = high.rolling(window=9, min_periods=1).max()
    denom = (high_9 - low_9).replace(0.0, np.nan)
    rsv = ((close - low_9) / denom * 100.0).fillna(50.0)
    k_vals = np.empty(len(work), dtype=float)
    d_vals = np.empty(len(work), dtype=float)
    k_prev, d_prev = 50.0, 50.0
    for idx, r_val in enumerate(rsv.to_numpy()):
        k_prev = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * r_val
        d_prev = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_prev
        k_vals[idx] = k_prev
        d_vals[idx] = d_prev
    work["kdj_k"] = k_vals
    work["kdj_d"] = d_vals
    work["kdj_j"] = 3.0 * k_vals - 2.0 * d_vals

    # RSI (6, 14)
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    for period in (6, 14):
        avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        work[f"rsi{period}"] = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)

    # Bollinger Bands (20, 2)
    std20 = close.rolling(window=20, min_periods=1).std().fillna(0.0)
    work["boll_mid"] = work["ma20"]
    work["boll_upper"] = work["ma20"] + 2.0 * std20
    work["boll_lower"] = work["ma20"] - 2.0 * std20

    # ATR (14)
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    work["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    # Volume Ratio & 20-day VWAP (approximate chip cost center)
    vol_ma5 = vol.rolling(window=5, min_periods=1).mean().replace(0.0, np.nan)
    work["vol_ratio"] = (vol / vol_ma5).fillna(1.0)
    vol_20_sum = vol.rolling(window=20, min_periods=1).sum().replace(0.0, np.nan)
    work["vwap20"] = ((close * vol).rolling(window=20, min_periods=1).sum() / vol_20_sum).fillna(close)

    # Bias vs MA5 / MA20 (%)
    work["bias5"] = ((close - work["ma5"]) / work["ma5"].replace(0.0, np.nan) * 100.0).fillna(0.0)
    work["bias20"] = ((close - work["ma20"]) / work["ma20"].replace(0.0, np.nan) * 100.0).fillna(0.0)

    return work


@dataclass
class TradingPlan:
    """Structured daily analysis and concrete A-share buy/sell plan for one stock."""

    code: str
    name: str
    trade_date: str
    close: float
    change_pct: float
    score: int
    action: str  # 强烈买入 / 逢低买入 / 观望持有 / 逢高减仓 / 止损卖出
    trend: str  # 多头趋势 / 震荡筑底 / 高位震荡 / 空头趋势
    buy_zone_low: float
    buy_zone_high: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    support_1: float
    support_2: float
    resistance_1: float
    resistance_2: float
    risk_reward_ratio: float
    suggested_position_pct: float
    atr14: float
    vol_ratio: float
    rsi6: float
    kdj_k: float
    kdj_d: float
    kdj_j: float
    macd_hist: float
    ma5: float
    ma10: float
    ma20: float
    ma60: float
    vwap20: float
    bias5: float
    board_limit_pct: float
    data_source: str = ""
    bullish_reasons: List[str] = field(default_factory=list)
    risk_warnings: List[str] = field(default_factory=list)
    checklist: List[str] = field(default_factory=list)
    ai_summary: Optional[Dict[str, object]] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _compute_support_resistance(work: pd.DataFrame) -> Tuple[float, float, float, float]:
    """Derive 2 support levels (S1 >= S2) and 2 resistance levels (R1 <= R2)."""
    last = work.iloc[-1]
    close = float(last["close"])
    atr = max(float(last["atr14"]), close * 0.01)

    recent20 = work.tail(20)
    recent60 = work.tail(min(60, len(work)))

    low20 = float(recent20["low"].min())
    high20 = float(recent20["high"].max())
    low60 = float(recent60["low"].min())
    high60 = float(recent60["high"].max())

    support_candidates = sorted(
        {
            lvl
            for lvl in (
                float(last["ma5"]),
                float(last["ma10"]),
                float(last["ma20"]),
                float(last["ma60"]),
                float(last["boll_lower"]),
                float(last["vwap20"]),
                low20,
                low60,
            )
            if 0 < lvl <= close * 1.005
        },
        reverse=True,
    )
    if len(support_candidates) >= 2:
        s1, s2 = support_candidates[0], support_candidates[1]
    elif len(support_candidates) == 1:
        s1 = support_candidates[0]
        s2 = max(0.01, s1 - 1.5 * atr)
    else:
        s1 = max(0.01, close - 1.0 * atr)
        s2 = max(0.01, close - 2.2 * atr)

    # Ensure meaningful separation between S1 and S2
    if s1 - s2 < 0.4 * atr:
        s2 = max(0.01, min(low20, s1 - 1.2 * atr))

    resistance_candidates = sorted(
        {
            lvl
            for lvl in (
                float(last["ma20"]),
                float(last["ma60"]),
                float(last["boll_upper"]),
                high20,
                high60,
            )
            if lvl >= close * 1.005
        }
    )
    if len(resistance_candidates) >= 2:
        r1, r2 = resistance_candidates[0], resistance_candidates[1]
    elif len(resistance_candidates) == 1:
        r1 = resistance_candidates[0]
        r2 = r1 + 1.8 * atr
    else:
        r1 = close + 1.5 * atr
        r2 = close + 3.0 * atr

    if r2 - r1 < 0.5 * atr:
        r2 = r1 + 1.5 * atr

    return _round_price(s1), _round_price(s2), _round_price(r1), _round_price(r2)


def analyze_stock_signals(
    code: str,
    df: pd.DataFrame,
    name: str = "",
    data_source: str = "",
) -> TradingPlan:
    """
    Analyze an A-share stock's daily history and generate a concrete TradingPlan
    with score, trend classification, entry zone, stop-loss, take-profit, and checklist.
    """
    code6, _ = normalize_symbol(code)
    work = compute_technical_indicators(df)
    last = work.iloc[-1]
    prev = work.iloc[-2] if len(work) >= 2 else last

    close = float(last["close"])
    prev_close = float(prev["close"])
    change_pct = float(last.get("quote_change", 0.0))
    if change_pct == 0.0 and prev_close > 0:
        change_pct = round((close - prev_close) / prev_close * 100.0, 2)

    ma5, ma10, ma20, ma60 = (
        float(last["ma5"]),
        float(last["ma10"]),
        float(last["ma20"]),
        float(last["ma60"]),
    )
    atr14 = max(float(last["atr14"]), close * 0.01)
    vol_ratio = float(last["vol_ratio"])
    rsi6 = float(last["rsi6"])
    kdj_k, kdj_d, kdj_j = float(last["kdj_k"]), float(last["kdj_d"]), float(last["kdj_j"])
    prev_kdj_k, prev_kdj_d = float(prev["kdj_k"]), float(prev["kdj_d"])
    dif, dea, macd_hist = float(last["dif"]), float(last["dea"]), float(last["macd_hist"])
    prev_dif, prev_dea, prev_hist = float(prev["dif"]), float(prev["dea"]), float(prev["macd_hist"])
    vwap20 = float(last["vwap20"])
    bias5 = float(last["bias5"])
    limit_ratio = get_board_limit_ratio(code6, name)

    score = 50
    bullish: List[str] = []
    warnings: List[str] = []
    checklist: List[str] = []

    # 1. Trend & Moving Average alignment (+/- 20)
    if ma5 > ma10 > ma20 and close >= ma10:
        score += 15
        bullish.append("均线呈多头排列（MA5 > MA10 > MA20），中期结构偏强")
        if close > ma60:
            score += 5
            bullish.append("股价站稳 60 日生命线上方")
        trend = "多头趋势"
    elif close > ma20 and ma5 >= ma20:
        score += 8
        bullish.append("股价站上 20 日均线，短中期趋势转暖")
        trend = "震荡筑底"
    elif ma5 < ma10 < ma20 and close < ma20:
        score -= 15
        warnings.append("均线呈空头排列（MA5 < MA10 < MA20），下行压力较大")
        trend = "空头趋势"
    else:
        trend = "高位震荡" if close > ma60 else "震荡筑底"

    # 2. MACD momentum (+/- 12)
    if prev_dif <= prev_dea and dif > dea:
        score += 12
        bullish.append("MACD 刚刚形成金叉，动量由弱转强")
    elif dif > dea and macd_hist > prev_hist:
        score += 7
        bullish.append("MACD 多头区间且红柱放大")
    elif prev_dif >= prev_dea and dif < dea:
        score -= 12
        warnings.append("MACD 形成死叉，短线动量衰减")
    elif dif < dea and macd_hist < prev_hist:
        score -= 6
        warnings.append("MACD 处于空头区间且绿柱扩大")

    # 3. KDJ & RSI timing (+/- 12)
    if prev_kdj_k <= prev_kdj_d and kdj_k > kdj_d and kdj_k < 55:
        score += 10
        bullish.append(f"KDJ 低位金叉（K={kdj_k:.1f}, D={kdj_d:.1f}），具备波段介入信号")
    elif kdj_j < 15 or rsi6 < 25:
        score += 6
        bullish.append(f"短线进入超卖区（RSI6={rsi6:.1f}, J={kdj_j:.1f}），留意企稳反弹")
    elif kdj_j > 95 or rsi6 > 82:
        score -= 10
        warnings.append(f"短线明显超买（RSI6={rsi6:.1f}, J={kdj_j:.1f}），切忌盲目追高")

    # 4. Volume-price confirmation (+/- 8)
    if change_pct > 1.5 and vol_ratio >= 1.3:
        score += 8
        bullish.append(f"放量上涨（量比 {vol_ratio:.2f}），资金主动进场")
    elif change_pct < -2.0 and vol_ratio >= 1.5:
        score -= 8
        warnings.append(f"放量下跌（量比 {vol_ratio:.2f}），存在资金出逃风险")
    elif -1.5 <= change_pct <= 1.0 and vol_ratio <= 0.85 and close >= ma20:
        score += 4
        bullish.append(f"趋势上方缩量回踩整理（量比 {vol_ratio:.2f}），筹码锁定良好")

    # 5. Chip / VWAP cost support (+/- 5)
    if 0.98 * vwap20 <= close <= 1.06 * vwap20:
        score += 5
        bullish.append(f"现价贴近 20 日量价成本区（{vwap20:.2f} 元），获利盘压力适中")
    elif close > 1.18 * vwap20:
        score -= 5
        warnings.append(f"现价大幅偏离 20 日均成本（{vwap20:.2f} 元），短期获利回吐压力大")

    # 6. A-share specific guardrails (chase protection, limit-up/down, ST)
    if bias5 > 5.0:
        score -= 6
        warnings.append(f"5 日乖离率偏高（+{bias5:.2f}%），建议等待回踩均线低吸而非追涨")
    if abs(change_pct) >= limit_ratio * 100.0 * 0.95:
        if change_pct > 0:
            warnings.append(f"当日接近涨停（+{change_pct:.2f}%），打板/追高次日回撤风险大")
        else:
            score -= 8
            warnings.append(f"当日接近跌停（{change_pct:.2f}%），流动性风险高，严禁盲目抄底")
    if (name or "").upper().startswith(("ST", "*ST")):
        score -= 10
        warnings.append("ST 风险警示标的，存在退市及连续一字跌停风险")

    score = max(0, min(100, int(round(score))))

    # Support / Resistance & Concrete Buy/Sell Levels
    s1, s2, r1, r2 = _compute_support_resistance(work)

    # Anti-chasing entry zone
    if bias5 > 4.0:
        # Wait for pullback toward MA5 / S1
        buy_high = _round_price(min(close * 0.99, max(ma5, s1)))
        buy_low = _round_price(max(s2, buy_high - 0.8 * atr14))
    else:
        buy_high = _round_price(min(close * 1.005, max(close, ma5)))
        buy_low = _round_price(max(s2, min(s1, close - 0.6 * atr14)))
    if buy_low > buy_high:
        buy_low = _round_price(buy_high - 0.5 * atr14)

    entry_ref = (buy_low + buy_high) / 2.0

    # Stop loss: bounded between 3% and 8% below entry, anchored to S2 and ATR
    raw_stop = min(s2 * 0.985, entry_ref - 1.8 * atr14)
    min_stop = entry_ref * 0.92
    max_stop = entry_ref * 0.97
    stop_loss = _round_price(min(max_stop, max(min_stop, raw_stop)))
    if stop_loss >= buy_low:
        stop_loss = _round_price(buy_low * 0.96)

    risk_per_share = max(0.01, entry_ref - stop_loss)

    # Take-profit targets aligned with resistance & at least 1.5R / 2.8R
    tp1 = _round_price(max(r1, entry_ref + 1.5 * risk_per_share))
    tp2 = _round_price(max(r2, entry_ref + 2.8 * risk_per_share, tp1 + 1.0 * atr14))
    rr_ratio = round((tp1 - entry_ref) / risk_per_share, 2)

    # Action mapping
    if score >= 75 and rr_ratio >= 1.5 and bias5 <= 5.0:
        action = "强烈买入"
    elif score >= 62 and rr_ratio >= 1.2:
        action = "逢低买入"
    elif score >= 45:
        action = "观望持有"
    elif score >= 32:
        action = "逢高减仓"
    else:
        action = "止损卖出"

    # Volatility-scaled single-stock position size (capped at 20% for A-share diversification)
    atr_pct = atr14 / max(close, 0.01)
    if action in ("强烈买入", "逢低买入"):
        # Risk ~1% of total portfolio per trade -> position = 0.01 / stop_loss_pct
        stop_loss_pct = max(0.03, (entry_ref - stop_loss) / max(entry_ref, 0.01))
        base_pos = min(0.20, 0.01 / stop_loss_pct)
        if atr_pct > 0.05:
            base_pos *= 0.75
        if action == "逢低买入":
            base_pos *= 0.8
        suggested_pos = round(max(0.05, min(0.20, base_pos)) * 100.0, 1)
    else:
        suggested_pos = 0.0

    # Operational discipline checklist (A-share specific)
    checklist.append(f"A 股 T+1 纪律：当日买入次日方可卖出，建仓前确认止损位 {stop_loss:.2f} 元")
    checklist.append(
        f"建议分批低吸区间：{buy_low:.2f} ~ {buy_high:.2f} 元（现价 {close:.2f} 元），不追高乖离"
    )
    checklist.append(
        f"盈亏比 {rr_ratio:.2f}:1；若触及第一目标 {tp1:.2f} 元可减仓锁利，剩余仓位移动止损博弈 {tp2:.2f} 元"
    )
    checklist.append(f"该标的涨跌停限制 ±{int(limit_ratio * 100)}%，盘前务必核对最新公告与财报排雷")

    return TradingPlan(
        code=code6,
        name=name or code6,
        trade_date=str(last["date"]),
        close=_round_price(close),
        change_pct=round(change_pct, 2),
        score=score,
        action=action,
        trend=trend,
        buy_zone_low=buy_low,
        buy_zone_high=buy_high,
        stop_loss=stop_loss,
        take_profit_1=tp1,
        take_profit_2=tp2,
        support_1=s1,
        support_2=s2,
        resistance_1=r1,
        resistance_2=r2,
        risk_reward_ratio=rr_ratio,
        suggested_position_pct=suggested_pos,
        atr14=round(atr14, 3),
        vol_ratio=round(vol_ratio, 2),
        rsi6=round(rsi6, 2),
        kdj_k=round(kdj_k, 2),
        kdj_d=round(kdj_d, 2),
        kdj_j=round(kdj_j, 2),
        macd_hist=round(macd_hist, 4),
        ma5=_round_price(ma5),
        ma10=_round_price(ma10),
        ma20=_round_price(ma20),
        ma60=_round_price(ma60),
        vwap20=_round_price(vwap20),
        bias5=round(bias5, 2),
        board_limit_pct=round(limit_ratio * 100.0, 1),
        data_source=data_source,
        bullish_reasons=bullish,
        risk_warnings=warnings,
        checklist=checklist,
    )
