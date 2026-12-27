#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reserved Compliant Domestic Broker Adapter for miniQMT (xtquant).

Phase 1 keeps `allow_live_orders=False` by default so orders are validated
through the exact same RiskManager without sending live orders until the user
explicitly opens a domestic broker QMT/miniQMT account and enables live mode.

Prerequisites for Phase 2 live execution (Windows host running miniQMT):
  1. Open a QMT/miniQMT量化权限 account with a supporting Chinese broker.
  2. Install `xtquant` inside the Python environment on the miniQMT host.
  3. Provide `qmt_userdata_path` (e.g. C:\\国金QMT交易端\\userdata_mini) and `account_id`.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import List, Optional

from instock.quant.broker_base import (
    AccountInfo,
    BaseBroker,
    FeeConfig,
    OrderRequest,
    OrderResult,
    Position,
    RiskConfig,
    RiskManager,
)
from instock.quant.data_provider import normalize_symbol

logger = logging.getLogger(__name__)


@dataclass
class MiniQMTConfig:
    userdata_path: str = ""
    account_id: str = ""
    session_id: int = 0
    allow_live_orders: bool = False  # 安全开关：默认仅演练校验，不向实盘发单


def to_xt_stock_code(code: str) -> str:
    """Convert '600519' -> '600519.SH', '000001' -> '000001.SZ', '830799' -> '830799.BJ'."""
    code6, market = normalize_symbol(code)
    return f"{code6}.{market.upper()}"


class MiniQMTBroker(BaseBroker):
    """Broker adapter skeleton wrapping `xtquant.xttrader.XtQuantTrader`."""

    def __init__(
        self,
        config: MiniQMTConfig,
        risk_config: Optional[RiskConfig] = None,
        fee_config: Optional[FeeConfig] = None,
    ) -> None:
        self.config = config
        self.risk_manager = RiskManager(risk_config=risk_config, fee_config=fee_config)
        self._trader = None
        self._account = None

    def connect(self) -> None:
        """Connect to local miniQMT client via xtquant (requires Windows miniQMT runtime)."""
        try:
            from xtquant.xttrader import XtQuantTrader  # type: ignore
            from xtquant.xttype import StockAccount  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 xtquant，无法连接 miniQMT。请先向国内券商开通 QMT/miniQMT 权限并在客户端主机安装 xtquant。"
            ) from exc

        if not self.config.userdata_path or not self.config.account_id:
            raise ValueError("请配置 MiniQMTConfig.userdata_path 与 account_id。")

        session_id = self.config.session_id or random.randint(100000, 999999)
        trader = XtQuantTrader(self.config.userdata_path, session_id)
        trader.start()
        res = trader.connect()
        if res != 0:
            raise RuntimeError(f"连接 miniQMT 失败，错误码: {res}")

        acc = StockAccount(self.config.account_id, "STOCK")
        sub_res = trader.subscribe(acc)
        if sub_res != 0:
            raise RuntimeError(f"订阅资金账号 {self.config.account_id} 失败，错误码: {sub_res}")

        self._trader = trader
        self._account = acc
        logger.info("Connected to miniQMT account %s (live=%s)", self.config.account_id, self.config.allow_live_orders)

    def get_positions(self) -> List[Position]:
        if self._trader is None or self._account is None:
            raise RuntimeError("MiniQMTBroker 尚未连接，请先调用 connect()。")
        raw_positions = self._trader.query_stock_positions(self._account) or []
        result: List[Position] = []
        for p in raw_positions:
            code6, _ = normalize_symbol(p.stock_code)
            qty = int(getattr(p, "volume", 0))
            if qty <= 0:
                continue
            avail = int(getattr(p, "can_use_volume", 0))
            avg_cost = float(getattr(p, "open_price", 0.0))
            mv = float(getattr(p, "market_value", 0.0))
            last_price = round(mv / qty, 4) if qty > 0 and mv > 0 else avg_cost
            result.append(
                Position(
                    code=code6,
                    name=code6,
                    total_qty=qty,
                    available_qty=avail,
                    avg_cost=avg_cost,
                    last_price=last_price,
                )
            )
        return result

    def get_account(self) -> AccountInfo:
        if self._trader is None or self._account is None:
            raise RuntimeError("MiniQMTBroker 尚未连接，请先调用 connect()。")
        asset = self._trader.query_stock_asset(self._account)
        positions = self.get_positions()
        cash = float(getattr(asset, "cash", 0.0))
        mv = float(getattr(asset, "market_value", 0.0))
        total = float(getattr(asset, "total_asset", cash + mv))
        return AccountInfo(
            initial_capital=total,
            cash=round(cash, 2),
            market_value=round(mv, 2),
            total_equity=round(total, 2),
            total_pnl=0.0,
            total_return_pct=0.0,
            position_count=len(positions),
            positions=positions,
        )

    def place_order(self, order: OrderRequest) -> OrderResult:
        code6, _ = normalize_symbol(order.code)
        side = order.side.upper()

        if not self.config.allow_live_orders:
            return OrderResult(
                accepted=False,
                order_id="DRYRUN-BLOCKED",
                code=code6,
                side=side,
                quantity=order.quantity,
                filled_price=order.price,
                fee=0.0,
                message="安全开关已启用（allow_live_orders=False），已拦截实盘发单；请先在模拟盘验证后再显式开启。",
                trade_date=order.trade_date,
            )

        if self._trader is None or self._account is None:
            raise RuntimeError("MiniQMTBroker 尚未连接，请先调用 connect()。")

        account = self.get_account()
        pos = next((p for p in account.positions if p.code == code6), None)
        ok, msg = self.risk_manager.validate_order(order, account, pos)
        if not ok:
            return OrderResult(
                accepted=False,
                order_id="",
                code=code6,
                side=side,
                quantity=order.quantity,
                filled_price=order.price,
                fee=0.0,
                message=f"风控拦截: {msg}",
                trade_date=order.trade_date,
            )

        from xtquant import xtconstant  # type: ignore

        xt_code = to_xt_stock_code(code6)
        order_type = xtconstant.STOCK_BUY if side == "BUY" else xtconstant.STOCK_SELL
        seq = self._trader.order_stock(
            self._account,
            xt_code,
            order_type,
            int(order.quantity),
            xtconstant.FIX_PRICE,
            float(order.price),
            "instock_quant",
            order.reason[:32],
        )
        accepted = seq is not None and int(seq) > 0
        return OrderResult(
            accepted=accepted,
            order_id=str(seq),
            code=code6,
            side=side,
            quantity=order.quantity,
            filled_price=order.price,
            fee=0.0,
            message="已委托至 miniQMT" if accepted else f"miniQMT 委托失败（返回码 {seq}）",
            trade_date=order.trade_date,
        )
