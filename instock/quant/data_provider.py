#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A-Share Multi-Source Data Provider with Automatic Fallback & Circuit Breaker.

Solves Eastmoney rate-limiting / cookie-expiry failures by cascading through
multiple A-share data providers while normalizing outputs to InStock's exact
11-column CN_STOCK_HIST_DATA schema.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# Exact 11-column schema expected by InStock's CN_STOCK_HIST_DATA
INSTOCK_HIST_COLUMNS: Tuple[str, ...] = (
    "date",
    "open",
    "close",
    "high",
    "low",
    "volume",
    "amount",
    "amplitude",
    "quote_change",
    "ups_downs",
    "turnover",
)

CHINESE_HIST_COLUMNS: Tuple[str, ...] = (
    "日期",
    "开盘",
    "收盘",
    "最高",
    "最低",
    "成交量",
    "成交额",
    "振幅",
    "涨跌幅",
    "涨跌额",
    "换手率",
)

DEFAULT_PROVIDER_ORDER: Tuple[str, ...] = (
    "eastmoney",
    "tencent",
    "sina",
    "akshare",
    "baostock",
    "tushare",
)


def normalize_symbol(symbol: str) -> Tuple[str, str]:
    """
    Normalize an A-share stock symbol to (6-digit code, market prefix).

    Supports inputs like '600519', 'sh600519', '600519.SH', '000001.SZ', '830799'.
    Returns ('600519', 'sh'), ('000001', 'sz'), or ('830799', 'bj').
    """
    raw = str(symbol).strip().lower()
    explicit_market = None
    if raw.startswith(("sh", "sz", "bj")):
        explicit_market = raw[:2]
        raw = raw[2:]
    elif "." in raw:
        parts = raw.split(".", 1)
        if parts[1] in ("sh", "sz", "bj"):
            raw, explicit_market = parts[0], parts[1]

    digits = re.sub(r"\D", "", raw)
    if len(digits) != 6:
        raise ValueError(f"Invalid A-share symbol: {symbol!r}")

    if explicit_market:
        return digits, explicit_market

    if digits.startswith(("6", "9")):
        return digits, "sh"
    if digits.startswith(("0", "2", "3")):
        return digits, "sz"
    if digits.startswith(("4", "8", "92")):
        return digits, "bj"
    return digits, "sz"


def _format_ymd(date_str: Optional[str], default: str) -> str:
    """Normalize 'YYYY-MM-DD' or 'YYYYMMDD' to 'YYYYMMDD'."""
    if not date_str:
        return default
    cleaned = re.sub(r"\D", "", str(date_str))
    if len(cleaned) != 8:
        raise ValueError(f"Invalid date string: {date_str!r}")
    return cleaned


def _to_dashed_date(ymd: str) -> str:
    return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"


def normalize_hist_df(
    df: Optional[pd.DataFrame],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    chinese_columns: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Normalize any provider DataFrame into InStock's exact 11-column schema.

    Volume convention follows InStock's `stock_zh_a_hist` (lots / 手) so that
    existing callers multiplying volume by 100 produce shares consistently.
    """
    if df is None or df.empty:
        return None

    work = df.copy()
    rename_map = dict(zip(CHINESE_HIST_COLUMNS, INSTOCK_HIST_COLUMNS))
    work = work.rename(columns=rename_map)

    required = ("date", "open", "close", "high", "low", "volume")
    for col in required:
        if col not in work.columns:
            return None

    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    work = work.dropna(subset=["date"])
    if work.empty:
        return None

    for col in ("open", "close", "high", "low", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["open", "close", "high", "low"])
    work["volume"] = work["volume"].fillna(0.0)

    work = work.sort_values("date").drop_duplicates(subset=["date"], keep="last")

    if start_date:
        start_dashed = _to_dashed_date(_format_ymd(start_date, "19900101"))
        work = work.loc[work["date"] >= start_dashed]
    if end_date:
        end_dashed = _to_dashed_date(_format_ymd(end_date, "20991231"))
        work = work.loc[work["date"] <= end_dashed]

    if work.empty:
        return None

    prev_close = work["close"].shift(1)

    if "amount" not in work.columns or work["amount"].isna().all():
        # Approximate amount (CNY) = close * volume(lots) * 100 shares/lot
        work["amount"] = (work["close"] * work["volume"] * 100.0).round(2)
    else:
        work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)

    if "ups_downs" not in work.columns or work["ups_downs"].isna().all():
        work["ups_downs"] = (work["close"] - prev_close).fillna(0.0).round(4)
    else:
        work["ups_downs"] = pd.to_numeric(work["ups_downs"], errors="coerce").fillna(0.0)

    if "quote_change" not in work.columns or work["quote_change"].isna().all():
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = np.where(prev_close > 0, (work["close"] - prev_close) / prev_close * 100.0, 0.0)
        work["quote_change"] = np.nan_to_num(pct, nan=0.0, posinf=0.0, neginf=0.0).round(2)
    else:
        work["quote_change"] = pd.to_numeric(work["quote_change"], errors="coerce").fillna(0.0)

    if "amplitude" not in work.columns or work["amplitude"].isna().all():
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.where(prev_close > 0, prev_close, work["open"])
            amp = np.where(denom > 0, (work["high"] - work["low"]) / denom * 100.0, 0.0)
        work["amplitude"] = np.nan_to_num(amp, nan=0.0, posinf=0.0, neginf=0.0).round(2)
    else:
        work["amplitude"] = pd.to_numeric(work["amplitude"], errors="coerce").fillna(0.0)

    if "turnover" not in work.columns or work["turnover"].isna().all():
        work["turnover"] = 0.0
    else:
        work["turnover"] = pd.to_numeric(work["turnover"], errors="coerce").fillna(0.0)

    work = work.loc[:, list(INSTOCK_HIST_COLUMNS)].reset_index(drop=True)
    if chinese_columns:
        work.columns = list(CHINESE_HIST_COLUMNS)
    return work


@dataclass
class ProviderHealth:
    """Tracks consecutive failures for lightweight circuit-breaking."""

    consecutive_failures: int = 0
    disabled_until: float = 0.0
    last_error: str = ""
    success_count: int = 0

    def is_available(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        return now >= self.disabled_until

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.disabled_until = 0.0
        self.last_error = ""
        self.success_count += 1

    def record_failure(
        self,
        error: str,
        threshold: int = 3,
        cooldown_seconds: float = 180.0,
        now: Optional[float] = None,
    ) -> None:
        now = time.monotonic() if now is None else now
        self.consecutive_failures += 1
        self.last_error = error
        if self.consecutive_failures >= threshold:
            self.disabled_until = now + cooldown_seconds


def _build_http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Accept-Language": "zh-CN,zh;q=0.9",
        }
    )
    return session


def fetch_hist_eastmoney(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    timeout: float = 10.0,
    session: Optional[requests.Session] = None,
) -> Optional[pd.DataFrame]:
    """Primary provider: Eastmoney push2his daily K-line (without redundant code map call)."""
    code, market = normalize_symbol(symbol)
    secid_prefix = "1" if market == "sh" else "0"
    adjust_map = {"qfq": "1", "hfq": "2", "": "0"}
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "ut": "7eea3edcaed734bea9cbfc24409ed989",
        "klt": "101",
        "fqt": adjust_map.get(adjust, "1"),
        "secid": f"{secid_prefix}.{code}",
        "beg": _format_ymd(start_date, "19900101"),
        "end": _format_ymd(end_date, "20500101"),
    }
    sess = session or _build_http_session()
    headers = {"Referer": "https://quote.eastmoney.com/"}
    cookie = os.environ.get("EAST_MONEY_COOKIE")
    if cookie:
        headers["Cookie"] = cookie

    resp = sess.get(url, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    klines = data.get("klines") if isinstance(data, dict) else None
    if not klines:
        return None

    rows = [item.split(",")[:11] for item in klines]
    df = pd.DataFrame(rows, columns=list(INSTOCK_HIST_COLUMNS))
    return normalize_hist_df(df, start_date=start_date, end_date=end_date)


def fetch_hist_tencent(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    timeout: float = 10.0,
    session: Optional[requests.Session] = None,
) -> Optional[pd.DataFrame]:
    """
    Fallback 1: Tencent Finance daily K-line API (no cookies/token required).

    Endpoint: https://web.ifzq.gtimg.cn/appstock/app/fqkline/get
    """
    code, market = normalize_symbol(symbol)
    tsym = f"{market}{code}"
    start_ymd = _format_ymd(start_date, "20200101")
    end_ymd = _format_ymd(end_date, datetime.date.today().strftime("%Y%m%d"))
    start_d = _to_dashed_date(start_ymd)
    end_d = _to_dashed_date(end_ymd)

    # Estimate trading bars needed (+ buffer)
    d0 = datetime.datetime.strptime(start_ymd, "%Y%m%d").date()
    d1 = datetime.datetime.strptime(end_ymd, "%Y%m%d").date()
    bars = max(60, min(1500, int((d1 - d0).days * 0.8) + 30))

    adj_param = adjust if adjust in ("qfq", "hfq") else ""
    if adj_param:
        url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        params = {"param": f"{tsym},day,{start_d},{end_d},{bars},{adj_param}"}
    else:
        url = "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
        params = {"param": f"{tsym},day,{start_d},{end_d},{bars}"}
    sess = session or _build_http_session()
    resp = sess.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    stock_node = (payload.get("data") or {}).get(tsym) if isinstance(payload, dict) else None
    if not isinstance(stock_node, dict):
        return None

    kline_key = f"{adj_param}day" if adj_param else "day"
    raw_rows = stock_node.get(kline_key) or stock_node.get("day")
    if not raw_rows:
        return None

    parsed = []
    for row in raw_rows:
        if len(row) < 6:
            continue
        # Tencent format: [date, open, close, high, low, volume(lots), ...]
        parsed.append(
            {
                "date": row[0],
                "open": row[1],
                "close": row[2],
                "high": row[3],
                "low": row[4],
                "volume": row[5],
            }
        )
    if not parsed:
        return None
    return normalize_hist_df(pd.DataFrame(parsed), start_date=start_ymd, end_date=end_ymd)


def fetch_hist_sina(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    timeout: float = 10.0,
    session: Optional[requests.Session] = None,
) -> Optional[pd.DataFrame]:
    """
    Fallback 2: Sina Finance daily K-line JSON API (no cookies/token required).

    Note: Sina's CN_MarketData.getKLineData returns unadjusted daily bars.
    """
    code, market = normalize_symbol(symbol)
    if market == "bj":
        return None
    ssym = f"{market}{code}"
    start_ymd = _format_ymd(start_date, "20200101")
    end_ymd = _format_ymd(end_date, datetime.date.today().strftime("%Y%m%d"))

    d0 = datetime.datetime.strptime(start_ymd, "%Y%m%d").date()
    d1 = datetime.datetime.strptime(end_ymd, "%Y%m%d").date()
    datalen = max(60, min(1023, int((d1 - d0).days * 0.8) + 60))

    url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    params = {"symbol": ssym, "scale": "240", "ma": "no", "datalen": str(datalen)}
    sess = session or _build_http_session()
    resp = sess.get(url, params=params, headers={"Referer": "https://finance.sina.com.cn/"}, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json()
    if not isinstance(rows, list) or not rows:
        return None

    parsed = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        # Sina returns volume in shares -> convert to lots (手) for InStock consistency
        vol_shares = float(item.get("volume", 0) or 0)
        parsed.append(
            {
                "date": str(item.get("day", ""))[:10],
                "open": item.get("open"),
                "close": item.get("close"),
                "high": item.get("high"),
                "low": item.get("low"),
                "volume": vol_shares / 100.0,
            }
        )
    if not parsed:
        return None
    return normalize_hist_df(pd.DataFrame(parsed), start_date=start_ymd, end_date=end_ymd)


def fetch_hist_akshare(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    timeout: float = 10.0,
    session: Optional[requests.Session] = None,
) -> Optional[pd.DataFrame]:
    """Optional Fallback 3: AkShare (used automatically when `akshare` is installed)."""
    try:
        import akshare as ak  # type: ignore
    except ImportError:
        return None

    code, market = normalize_symbol(symbol)
    start_ymd = _format_ymd(start_date, "20200101")
    end_ymd = _format_ymd(end_date, datetime.date.today().strftime("%Y%m%d"))
    df = ak.stock_zh_a_daily(
        symbol=f"{market}{code}",
        start_date=start_ymd,
        end_date=end_ymd,
        adjust=adjust,
    )
    if df is None or df.empty:
        return None
    # stock_zh_a_daily volume is in shares -> convert to lots
    if "volume" in df.columns:
        df = df.copy()
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce") / 100.0
    return normalize_hist_df(df, start_date=start_ymd, end_date=end_ymd)


def fetch_hist_baostock(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    timeout: float = 10.0,
    session: Optional[requests.Session] = None,
) -> Optional[pd.DataFrame]:
    """Optional Fallback 4: Baostock (used automatically when `baostock` is installed)."""
    try:
        import baostock as bs  # type: ignore
    except ImportError:
        return None

    code, market = normalize_symbol(symbol)
    if market == "bj":
        return None
    start_ymd = _format_ymd(start_date, "20200101")
    end_ymd = _format_ymd(end_date, datetime.date.today().strftime("%Y%m%d"))
    adj_flag = {"qfq": "2", "hfq": "1", "": "3"}.get(adjust, "2")

    lg = bs.login()
    if lg.error_code != "0":
        return None
    try:
        rs = bs.query_history_k_data_plus(
            f"{market}.{code}",
            "date,open,close,high,low,volume,amount,pctChg,turn",
            start_date=_to_dashed_date(start_ymd),
            end_date=_to_dashed_date(end_ymd),
            frequency="d",
            adjustflag=adj_flag,
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
    finally:
        bs.logout()

    if not rows:
        return None
    df = pd.DataFrame(
        rows,
        columns=["date", "open", "close", "high", "low", "volume", "amount", "quote_change", "turnover"],
    )
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce") / 100.0
    return normalize_hist_df(df, start_date=start_ymd, end_date=end_ymd)


def fetch_hist_tushare(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    timeout: float = 10.0,
    session: Optional[requests.Session] = None,
) -> Optional[pd.DataFrame]:
    """Optional Fallback 5: Tushare Pro (requires `tushare` and TUSHARE_TOKEN env var)."""
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        return None
    try:
        import tushare as ts  # type: ignore
    except ImportError:
        return None

    code, market = normalize_symbol(symbol)
    ts_code = f"{code}.{market.upper()}"
    start_ymd = _format_ymd(start_date, "20200101")
    end_ymd = _format_ymd(end_date, datetime.date.today().strftime("%Y%m%d"))

    pro = ts.pro_api(token)
    df = pro.daily(ts_code=ts_code, start_date=start_ymd, end_date=end_ymd)
    if df is None or df.empty:
        return None
    df = df.rename(
        columns={
            "trade_date": "date",
            "vol": "volume",  # Tushare vol is already in lots (手)
            "change": "ups_downs",
            "pct_chg": "quote_change",
        }
    )
    # Tushare amount is in thousand CNY
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce") * 1000.0
    return normalize_hist_df(df, start_date=start_ymd, end_date=end_ymd)


def fetch_spot_quotes_tencent(
    codes: Sequence[str],
    timeout: float = 8.0,
    session: Optional[requests.Session] = None,
) -> Dict[str, Dict[str, object]]:
    """
    Fetch lightweight real-time A-share spot quotes (name, price, prev_close, open, high, low, pct)
    in a single batch request from Tencent qt.gtimg.cn (no cookies needed).
    """
    if not codes:
        return {}

    query_syms = []
    sym_to_code: Dict[str, str] = {}
    for c in codes:
        code, market = normalize_symbol(c)
        tsym = f"{market}{code}"
        query_syms.append(tsym)
        sym_to_code[tsym] = code

    url = f"https://qt.gtimg.cn/q={','.join(query_syms)}"
    sess = session or _build_http_session()
    resp = sess.get(url, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = "gbk"

    quotes: Dict[str, Dict[str, object]] = {}
    for line in resp.text.splitlines():
        match = re.match(r'^v_([a-z]{2}\d{6})="(.*)";?$', line.strip())
        if not match:
            continue
        tsym, body = match.group(1), match.group(2)
        fields = body.split("~")
        if len(fields) < 38:
            continue
        code = sym_to_code.get(tsym, fields[2])
        try:
            quotes[code] = {
                "code": code,
                "name": fields[1],
                "price": float(fields[3] or 0.0),
                "prev_close": float(fields[4] or 0.0),
                "open": float(fields[5] or 0.0),
                "volume_lots": float(fields[6] or 0.0),
                "change": float(fields[31] or 0.0),
                "change_pct": float(fields[32] or 0.0),
                "high": float(fields[33] or 0.0),
                "low": float(fields[34] or 0.0),
                "turnover": float(fields[38] or 0.0) if len(fields) > 38 and fields[38] else 0.0,
            }
        except ValueError:
            continue
    return quotes


ProviderFunc = Callable[[str, str, str, str, float, Optional[requests.Session]], Optional[pd.DataFrame]]

BUILTIN_PROVIDERS: Dict[str, ProviderFunc] = {
    "eastmoney": fetch_hist_eastmoney,
    "tencent": fetch_hist_tencent,
    "sina": fetch_hist_sina,
    "akshare": fetch_hist_akshare,
    "baostock": fetch_hist_baostock,
    "tushare": fetch_hist_tushare,
}


@dataclass
class MultiSourceDataProvider:
    """
    Orchestrates ordered fallback across multiple A-share data providers with
    per-provider circuit breaking so a blocked upstream does not stall batch runs.
    """

    provider_order: Optional[Sequence[str]] = None
    providers: Dict[str, ProviderFunc] = field(default_factory=lambda: dict(BUILTIN_PROVIDERS))
    timeout: float = 10.0
    failure_threshold: int = 3
    cooldown_seconds: float = 180.0
    health: Dict[str, ProviderHealth] = field(default_factory=dict)
    session: Optional[requests.Session] = None

    def __post_init__(self) -> None:
        if self.provider_order is None:
            env_order = os.environ.get("QUANT_DATA_SOURCES", "").strip()
            if env_order:
                self.provider_order = tuple(p.strip().lower() for p in env_order.split(",") if p.strip())
            else:
                self.provider_order = DEFAULT_PROVIDER_ORDER
        if self.session is None:
            self.session = _build_http_session()
        for name in self.providers:
            self.health.setdefault(name, ProviderHealth())

    def fetch_hist_with_source(
        self,
        symbol: str,
        start_date: str = "20240101",
        end_date: Optional[str] = None,
        adjust: str = "qfq",
        chinese_columns: bool = False,
    ) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """
        Fetch A-share daily history trying providers in configured priority order.
        Returns (DataFrame, provider_name) or (None, None) if all providers fail.
        """
        end_ymd = _format_ymd(end_date, datetime.date.today().strftime("%Y%m%d"))
        start_ymd = _format_ymd(start_date, "20240101")

        for name in self.provider_order or ():
            fn = self.providers.get(name)
            if fn is None:
                continue
            st = self.health.setdefault(name, ProviderHealth())
            if not st.is_available():
                logger.debug("Skipping provider %s (circuit breaker open)", name)
                continue
            try:
                df = fn(symbol, start_ymd, end_ymd, adjust, self.timeout, self.session)
                if df is not None and not df.empty:
                    st.record_success()
                    if chinese_columns:
                        df = df.copy()
                        df.columns = list(CHINESE_HIST_COLUMNS)
                    return df, name
                st.record_failure(
                    "empty response",
                    threshold=self.failure_threshold,
                    cooldown_seconds=self.cooldown_seconds,
                )
            except Exception as exc:
                logger.warning("Data provider %s failed for %s: %s", name, symbol, exc)
                st.record_failure(
                    str(exc),
                    threshold=self.failure_threshold,
                    cooldown_seconds=self.cooldown_seconds,
                )
        return None, None

    def fetch_hist(
        self,
        symbol: str,
        start_date: str = "20240101",
        end_date: Optional[str] = None,
        adjust: str = "qfq",
        chinese_columns: bool = False,
    ) -> Optional[pd.DataFrame]:
        df, _ = self.fetch_hist_with_source(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
            chinese_columns=chinese_columns,
        )
        return df

    def check_sources(self, sample_code: str = "000001", lookback_days: int = 30) -> Dict[str, Dict[str, object]]:
        """Probe every configured provider individually and report availability/latency."""
        end_d = datetime.date.today()
        start_d = end_d - datetime.timedelta(days=lookback_days)
        start_ymd = start_d.strftime("%Y%m%d")
        end_ymd = end_d.strftime("%Y%m%d")

        results: Dict[str, Dict[str, object]] = {}
        for name in self.provider_order or ():
            fn = self.providers.get(name)
            if fn is None:
                continue
            t0 = time.monotonic()
            try:
                df = fn(sample_code, start_ymd, end_ymd, "qfq", self.timeout, self.session)
                elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
                if df is not None and not df.empty:
                    results[name] = {
                        "ok": True,
                        "rows": int(len(df)),
                        "last_date": str(df["date"].iloc[-1]),
                        "elapsed_ms": elapsed_ms,
                    }
                else:
                    results[name] = {"ok": False, "reason": "empty_or_not_installed", "elapsed_ms": elapsed_ms}
            except Exception as exc:
                elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
                results[name] = {"ok": False, "reason": str(exc), "elapsed_ms": elapsed_ms}
        return results


_default_provider: Optional[MultiSourceDataProvider] = None


def get_default_provider() -> MultiSourceDataProvider:
    """Return process-wide singleton MultiSourceDataProvider."""
    global _default_provider
    if _default_provider is None:
        _default_provider = MultiSourceDataProvider()
    return _default_provider
