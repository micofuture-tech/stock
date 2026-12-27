#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified A-Share Broker Interface, Fee Model, and Risk Controls.

Replaces the deprecated/removed `easytrader` dependency with a clean,
broker-agnostic abstraction (`BaseBroker`) shared by both:
  - Phase 1: PaperBroker (local SQLite simulation with strict T+1 & fees)
  - Phase 2: MiniQMTBroker (compliant domestic broker execution via xtquant)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from instock.quant.data_provider import normalize_symbol


@dataclass
class FeeConfig:
    """Standard China A-share retail fee schedule."""

    commission_rate: float = 0.00025  # 万 2.5 双向佣金
    min_commission: float = 5.0       # 单笔最低 5 元
    stamp_duty_rate: float = 0.0005   # 卖出千 0.5 印花税（2023-08 减半后）
    transfer_fee_rate: float = 0.00001  # 过户费十万分之一（双向）

    def calculate(self, code: str, side: str, price: float, quantity: int) -> float:
        turnover = abs(price * quantity)
        commission = max(self.min_commission, turnover * self.commission_rate)
        stamp_duty = turnover * self.stamp_duty_rate if side.upper() == "SELL" else 0.0
        transfer_fee = turnover * self.transfer_fee_rate
        return round(commission + stamp_duty + transfer_fee, 2)


@dataclass
class RiskConfig:
    """Pre-trade risk guardrails enforced on both paper and live brokers."""

    max_single_position_ratio: float = 0.20  # 单票最大仓位 20%
    max_total_position_ratio: float = 0.85   # 总仓位上限 85%
    max_daily_loss_ratio: float = 0.03       # 单日最大亏损熔断 3%
    enforce_t_plus_1: bool = True            # 严格执行 A 股 T+1
    lot_size: int = 100                      # A 股买入必须为 100 股整数倍


@dataclass
class OrderRequest:
    code: str
    side: str  # "BUY" or "SELL"
    quantity: int
    price: float
    trade_date: str = ""
    name: str = ""
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    reason: str = ""


@dataclass
class OrderResult:
    accepted: bool
    order_id: str
    code: str
    side: str
    quantity: int
    filled_price: float
    fee: float
    message: str = ""
    trade_date: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class Position:
    code: str
    name: str
    total_qty: int
    available_qty: int  # T+1 可卖数量
    avg_cost: float
    last_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    last_buy_date: str = ""

    @property
    def market_value(self) -> float:
        return round(self.total_qty * self.last_price, 2)

    @property
    def unrealized_pnl(self) -> float:
        return round((self.last_price - self.avg_cost) * self.total_qty, 2)

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.avg_cost <= 0 or self.total_qty <= 0:
            return 0.0
        return round((self.last_price - self.avg_cost) / self.avg_cost * 100.0, 2)

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["market_value"] = self.market_value
        data["unrealized_pnl"] = self.unrealized_pnl
        data["unrealized_pnl_pct"] = self.unrealized_pnl_pct
        return data


@dataclass
class AccountInfo:
    initial_capital: float
    cash: float
    market_value: float
    total_equity: float
    total_pnl: float
    total_return_pct: float
    daily_pnl_pct: float = 0.0
    position_count: int = 0
    positions: List[Position] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["positions"] = [p.to_dict() for p in self.positions]
        return data


class RiskManager:
    """Validates orders against A-share rules and configurable risk caps."""

    def __init__(self, risk_config: Optional[RiskConfig] = None, fee_config: Optional[FeeConfig] = None) -> None:
        self.risk = risk_config or RiskConfig()
        self.fees = fee_config or FeeConfig()

    def validate_order(
        self,
        order: OrderRequest,
        account: AccountInfo,
        position: Optional[Position],
    ) -> Tuple[bool, str]:
        side = order.side.upper()
        if side not in ("BUY", "SELL"):
            return False, f"非法方向: {order.side}"

        try:
            code6, _ = normalize_symbol(order.code)
        except ValueError as exc:
            return False, str(exc)

        if order.price <= 0:
            return False, "委托价格必须大于 0"
        if order.quantity <= 0:
            return False, "委托数量必须大于 0"

        if side == "BUY":
            if order.quantity % self.risk.lot_size != 0:
                return False, f"A 股买入数量必须为 {self.risk.lot_size} 股（1 手）的整数倍"

            if account.daily_pnl_pct <= -self.risk.max_daily_loss_ratio * 100.0:
                return (
                    False,
                    f"触发单日亏损熔断（当日 {account.daily_pnl_pct:.2f}% <= -{self.risk.max_daily_loss_ratio * 100:.1f}%），禁止新开仓",
                )

            fee = self.fees.calculate(code6, "BUY", order.price, order.quantity)
            needed_cash = order.price * order.quantity + fee
            if needed_cash > account.cash + 1e-6:
                return False, f"可用资金不足：需要 {needed_cash:.2f} 元，当前仅 {account.cash:.2f} 元"

            if account.total_equity > 0:
                existing_mv = position.market_value if position else 0.0
                projected_stock_mv = existing_mv + order.price * order.quantity
                if projected_stock_mv / account.total_equity > self.risk.max_single_position_ratio + 1e-6:
                    return (
                        False,
                        f"超出单票仓位上限 {self.risk.max_single_position_ratio * 100:.0f}%（预计占比 {projected_stock_mv / account.total_equity * 100:.1f}%）",
                    )

                projected_total_mv = account.market_value + order.price * order.quantity
                if projected_total_mv / account.total_equity > self.risk.max_total_position_ratio + 1e-6:
                    return (
                        False,
                        f"超出总仓位上限 {self.risk.max_total_position_ratio * 100:.0f}%（预计占比 {projected_total_mv / account.total_equity * 100:.1f}%）",
                    )
            return True, "OK"

        # SELL checks
        if position is None or position.total_qty <= 0:
            return False, f"未持有标的 {code6}，无法卖出"

        if order.quantity > position.total_qty:
            return False, f"卖出数量（{order.quantity}）超过总持仓（{position.total_qty}）"

        if self.risk.enforce_t_plus_1 and order.quantity > position.available_qty:
            return (
                False,
                f"违反 A 股 T+1 规则：当前可卖仅 {position.available_qty} 股（当日买入 {position.total_qty - position.available_qty} 股需次日解冻）",
            )

        # Allow odd-lot full liquidation; partial sells must be multiples of lot_size
        if order.quantity < position.total_qty and order.quantity % self.risk.lot_size != 0:
            return False, f"非清仓卖出数量必须为 {self.risk.lot_size} 股整数倍"

        return True, "OK"


class BaseBroker(ABC):
    """Abstract broker interface implemented by PaperBroker and MiniQMTBroker."""

    @abstractmethod
    def get_account(self) -> AccountInfo:
        raise NotImplementedError

    @abstractmethod
    def get_positions(self) -> List[Position]:
        raise NotImplementedError

    @abstractmethod
    def place_order(self, order: OrderRequest) -> OrderResult:
        raise NotImplementedError
