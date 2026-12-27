#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optional LLM Daily Stock Analyzer (OpenAI-Compatible API).

Supports DeepSeek, Qwen (DashScope), OpenAI, Gemini OpenAI-compat, and local
Ollama via environment variables:
  - QUANT_LLM_API_KEY
  - QUANT_LLM_BASE_URL (default: https://api.deepseek.com/v1)
  - QUANT_LLM_MODEL    (default: deepseek-chat)

When QUANT_LLM_API_KEY is unset (or network call fails), gracefully degrades
to a deterministic rule-based commentary so daily jobs never break.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import requests

from instock.quant.signal_engine import TradingPlan

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一位严谨、克制的中国 A 股量化投研分析师。
请严格基于输入的结构化量价指标、买卖点位和风险提示进行分析，不得编造未提供的财报数据或内幕消息。
必须严格输出合法 JSON，不要包含 Markdown 代码块之外的多余解释，JSON 字段如下：
{
  "core_view": "一句话核心结论（不超过40字）",
  "volume_price_analysis": "量价与均线结构解读（50-100字）",
  "entry_plan_review": "对建议买点、止损、止盈点位的复核建议（50-100字）",
  "key_risks": ["风险点1", "风险点2"],
  "confidence": "高/中/低"
}"""


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    timeout: float = 30.0
    temperature: float = 0.2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            api_key=os.environ.get("QUANT_LLM_API_KEY", "").strip(),
            base_url=os.environ.get("QUANT_LLM_BASE_URL", "https://api.deepseek.com/v1").strip().rstrip("/"),
            model=os.environ.get("QUANT_LLM_MODEL", "deepseek-chat").strip(),
            timeout=float(os.environ.get("QUANT_LLM_TIMEOUT", "30")),
        )

    @property
    def is_enabled(self) -> bool:
        return bool(self.api_key)


def build_rule_based_summary(plan: TradingPlan) -> Dict[str, object]:
    """Deterministic fallback summary when LLM is disabled or unreachable."""
    bull_text = "；".join(plan.bullish_reasons) if plan.bullish_reasons else "暂无明显多头共振信号"
    risk_list = list(plan.risk_warnings) if plan.risk_warnings else ["注意大盘系统性风险与盘后公告排雷"]

    if plan.score >= 70:
        confidence = "高"
    elif plan.score >= 50:
        confidence = "中"
    else:
        confidence = "低"

    return {
        "mode": "rule_fallback",
        "core_view": f"{plan.trend}，综合评分 {plan.score}/100，当前建议【{plan.action}】。",
        "volume_price_analysis": (
            f"收盘 {plan.close:.2f}（{plan.change_pct:+.2f}%），量比 {plan.vol_ratio:.2f}，"
            f"RSI6={plan.rsi6:.1f}，KDJ(J={plan.kdj_j:.1f})。核心信号：{bull_text}。"
        ),
        "entry_plan_review": (
            f"参考低吸区间 {plan.buy_zone_low:.2f}-{plan.buy_zone_high:.2f}，"
            f"跌破 {plan.stop_loss:.2f} 严格止损，第一目标 {plan.take_profit_1:.2f}，"
            f"盈亏比 {plan.risk_reward_ratio:.2f}:1。"
        ),
        "key_risks": risk_list[:3],
        "confidence": confidence,
    }


def _extract_json_object(text: str) -> Optional[Dict[str, object]]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class AIStockAnalyzer:
    """Calls an OpenAI-compatible chat/completions endpoint for structured A-share commentary."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self.session = session or requests.Session()

    def build_user_prompt(
        self,
        plan: TradingPlan,
        extra_context: Optional[str] = None,
    ) -> str:
        payload = {
            "code": plan.code,
            "name": plan.name,
            "trade_date": plan.trade_date,
            "close": plan.close,
            "change_pct": plan.change_pct,
            "score": plan.score,
            "action": plan.action,
            "trend": plan.trend,
            "levels": {
                "buy_zone": [plan.buy_zone_low, plan.buy_zone_high],
                "stop_loss": plan.stop_loss,
                "take_profit_1": plan.take_profit_1,
                "take_profit_2": plan.take_profit_2,
                "support": [plan.support_1, plan.support_2],
                "resistance": [plan.resistance_1, plan.resistance_2],
                "risk_reward_ratio": plan.risk_reward_ratio,
                "suggested_position_pct": plan.suggested_position_pct,
            },
            "indicators": {
                "ma5": plan.ma5,
                "ma10": plan.ma10,
                "ma20": plan.ma20,
                "ma60": plan.ma60,
                "vwap20": plan.vwap20,
                "bias5": plan.bias5,
                "vol_ratio": plan.vol_ratio,
                "rsi6": plan.rsi6,
                "kdj": [plan.kdj_k, plan.kdj_d, plan.kdj_j],
                "macd_hist": plan.macd_hist,
                "atr14": plan.atr14,
            },
            "bullish_reasons": plan.bullish_reasons,
            "risk_warnings": plan.risk_warnings,
        }
        prompt = f"以下是该 A 股标的的最新量化扫描结果，请给出结构化研判：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
        if extra_context:
            prompt += f"\n\n补充背景/新闻公告：\n{extra_context}"
        return prompt

    def analyze(
        self,
        plan: TradingPlan,
        extra_context: Optional[str] = None,
    ) -> Dict[str, object]:
        if not self.config.is_enabled:
            return build_rule_based_summary(plan)

        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_user_prompt(plan, extra_context=extra_context)},
            ],
        }
        try:
            resp = self.session.post(url, headers=headers, json=body, timeout=self.config.timeout)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = _extract_json_object(content)
            if parsed:
                parsed["mode"] = f"llm:{self.config.model}"
                return parsed
            logger.warning("LLM response for %s was not valid JSON; using rule fallback.", plan.code)
        except Exception as exc:
            logger.warning("LLM analysis failed for %s (%s); using rule fallback.", plan.code, exc)

        return build_rule_based_summary(plan)

    def enrich_plans(
        self,
        plans: List[TradingPlan],
        top_n: int = 5,
    ) -> List[TradingPlan]:
        """Enrich top-N highest-scoring plans with AI/rule commentary in-place."""
        ordered = sorted(plans, key=lambda p: p.score, reverse=True)
        for idx, plan in enumerate(ordered):
            if idx < top_n:
                plan.ai_summary = self.analyze(plan)
            else:
                plan.ai_summary = build_rule_based_summary(plan)
        return ordered
