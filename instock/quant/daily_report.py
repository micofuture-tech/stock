#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Daily A-Share Analysis Report Generator & Optional Webhook Notifier.

Outputs structured Markdown and JSON daily dashboards combining:
- Ranked screening summary table (with concrete buy/stop/target levels)
- Per-stock detailed buy/sell cards and AI/rule commentary
- Optional paper-trading account snapshot
- Optional push to Feishu / WeCom / DingTalk webhooks via env vars
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import requests

from instock.quant.signal_engine import TradingPlan

logger = logging.getLogger(__name__)


def render_daily_markdown(
    plans: Sequence[TradingPlan],
    report_date: Optional[str] = None,
    account_snapshot: Optional[Dict[str, object]] = None,
) -> str:
    """Render a clean, human-readable Markdown daily decision dashboard."""
    date_str = report_date or (
        plans[0].trade_date if plans else datetime.date.today().strftime("%Y-%m-%d")
    )
    ordered = sorted(plans, key=lambda p: p.score, reverse=True)

    lines: List[str] = [
        f"# A 股每日量化选股与买卖点分析报告（{date_str}）",
        "",
        f"> 共分析 **{len(ordered)}** 只标的 | 生成时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "> ⚠️ 免责声明：本报告仅基于公开历史行情与技术模型自动生成，不构成任何投资建议；A 股投资有风险，请结合基本面与仓位纪律独立决策。",
        "",
        "## 一、核心标的速览（按量化评分排序）",
        "",
        "| 代码 | 名称 | 收盘价 | 涨跌幅 | 评分 | 建议动作 | 建议买点区间 | 止损位 | 第一目标 | 第二目标 | 盈亏比 | 建议仓位 | 数据源 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for p in ordered:
        lines.append(
            f"| `{p.code}` | {p.name} | {p.close:.2f} | {p.change_pct:+.2f}% | **{p.score}** | "
            f"{p.action} | {p.buy_zone_low:.2f} ~ {p.buy_zone_high:.2f} | {p.stop_loss:.2f} | "
            f"{p.take_profit_1:.2f} | {p.take_profit_2:.2f} | {p.risk_reward_ratio:.2f}:1 | "
            f"{p.suggested_position_pct:.1f}% | {p.data_source or '-'} |"
        )

    if account_snapshot:
        lines.extend(
            [
                "",
                "## 二、模拟盘账户概览",
                "",
                f"- **总资产**：{account_snapshot.get('total_equity', 0):.2f} 元"
                f"（可用资金：{account_snapshot.get('cash', 0):.2f} 元，持仓市值：{account_snapshot.get('market_value', 0):.2f} 元）",
                f"- **累计盈亏**：{account_snapshot.get('total_pnl', 0):+.2f} 元（{account_snapshot.get('total_return_pct', 0):+.2f}%）",
                f"- **持仓数量**：{account_snapshot.get('position_count', 0)} 只",
            ]
        )

    lines.extend(["", "## 三、个股买卖点位与研判详情", ""])

    for p in ordered:
        lines.extend(
            [
                f"### {p.code} {p.name} — 【{p.action}】评分 {p.score}/100（{p.trend}）",
                "",
                f"- **关键点位**：现价 `{p.close:.2f}` | 买点 `{p.buy_zone_low:.2f} ~ {p.buy_zone_high:.2f}` | "
                f"止损 `{p.stop_loss:.2f}` | 目标1 `{p.take_profit_1:.2f}` | 目标2 `{p.take_profit_2:.2f}`",
                f"- **支撑 / 压力**：S1 `{p.support_1:.2f}` / S2 `{p.support_2:.2f}` | "
                f"R1 `{p.resistance_1:.2f}` / R2 `{p.resistance_2:.2f}` | 20日成本 `{p.vwap20:.2f}`",
                f"- **技术快照**：MA5 `{p.ma5:.2f}` / MA10 `{p.ma10:.2f}` / MA20 `{p.ma20:.2f}` / MA60 `{p.ma60:.2f}` | "
                f"量比 `{p.vol_ratio:.2f}` | RSI6 `{p.rsi6:.1f}` | KDJ `({p.kdj_k:.1f}, {p.kdj_d:.1f}, {p.kdj_j:.1f})` | 5日乖离 `{p.bias5:+.2f}%`",
            ]
        )
        if p.bullish_reasons:
            lines.append("- **偏多依据**：" + "；".join(p.bullish_reasons))
        if p.risk_warnings:
            lines.append("- **风险预警**：" + "；".join(p.risk_warnings))

        if p.ai_summary:
            mode = p.ai_summary.get("mode", "rule_fallback")
            lines.append(f"- **综合研判（`{mode}`）**：{p.ai_summary.get('core_view', '')}")
            if p.ai_summary.get("volume_price_analysis"):
                lines.append(f"  - 量价结构：{p.ai_summary['volume_price_analysis']}")
            if p.ai_summary.get("entry_plan_review"):
                lines.append(f"  - 点位复核：{p.ai_summary['entry_plan_review']}")

        lines.append("- **操作纪律**：")
        for item in p.checklist:
            lines.append(f"  - {item}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def save_daily_report(
    plans: Sequence[TradingPlan],
    output_dir: str | Path,
    report_date: Optional[str] = None,
    account_snapshot: Optional[Dict[str, object]] = None,
) -> Dict[str, Path]:
    """Save both Markdown and JSON reports under `output_dir`."""
    date_str = report_date or (
        plans[0].trade_date if plans else datetime.date.today().strftime("%Y-%m-%d")
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    md_text = render_daily_markdown(plans, report_date=date_str, account_snapshot=account_snapshot)
    md_path = out / f"daily_report_{date_str}.md"
    json_path = out / f"daily_report_{date_str}.json"

    md_path.write_text(md_text, encoding="utf-8")
    payload = {
        "report_date": date_str,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "account_snapshot": account_snapshot,
        "plans": [p.to_dict() for p in sorted(plans, key=lambda item: item.score, reverse=True)],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"markdown": md_path, "json": json_path}


def push_webhook_notification(
    title: str,
    markdown_body: str,
    webhook_url: Optional[str] = None,
    channel: Optional[str] = None,
    timeout: float = 10.0,
) -> bool:
    """
    Push report summary to Feishu, WeCom, or DingTalk webhook if configured.
    Reads QUANT_WEBHOOK_URL and QUANT_WEBHOOK_CHANNEL (feishu|wecom|dingtalk) from env by default.
    """
    url = (webhook_url or os.environ.get("QUANT_WEBHOOK_URL", "")).strip()
    if not url:
        return False

    ch = (channel or os.environ.get("QUANT_WEBHOOK_CHANNEL", "")).strip().lower()
    if not ch:
        if "feishu" in url or "larksuite" in url:
            ch = "feishu"
        elif "qyapi.weixin.qq.com" in url:
            ch = "wecom"
        elif "oapi.dingtalk.com" in url:
            ch = "dingtalk"
        else:
            ch = "feishu"

    snippet = markdown_body[:3800]
    if ch == "wecom":
        payload = {"msgtype": "markdown", "markdown": {"content": snippet}}
    elif ch == "dingtalk":
        payload = {"msgtype": "markdown", "markdown": {"title": title, "text": snippet}}
    else:
        payload = {
            "msg_type": "text",
            "content": {"text": f"{title}\n\n{snippet}"},
        }

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return True
    except Exception as exc:
        logger.warning("Failed to push webhook notification (%s): %s", ch, exc)
        return False
