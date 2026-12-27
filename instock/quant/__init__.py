#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InStock Phase 1 Quant Enhancement Package.

Provides:
- Multi-source A-share market data fallback (Eastmoney / Tencent / Sina / optional AkShare / Baostock / Tushare)
- Technical + A-share rule-aware buy/sell point & scoring engine
- Optional LLM daily research analyzer (OpenAI-compatible API)
- Daily Markdown/JSON report generator & optional webhook notifications
- Paper-trading broker with strict A-share T+1, lot-size, fee & risk controls
- Reserved miniQMT (xtquant) live broker adapter interface
"""

__all__ = [
    "data_provider",
    "signal_engine",
    "core12_screener",
    "ai_analyzer",
    "daily_report",
    "broker_base",
    "paper_broker",
    "qmt_broker",
]
