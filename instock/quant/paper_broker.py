#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SQLite-Backed A-Share Paper Trading Broker.

Designed for Phase 1 strategy & buy/sell-level forward validation before
connecting a live broker account. Enforces:
  - A-share T+1 settlement (today's buys unlock on the next trading day)
  - 100-share lot size & realistic commission / stamp-duty / transfer fees
  - Per-stock & total position caps and daily loss circuit breaker
  - Automatic stop-loss / take-profit trigger checks
  - Persistent order log and daily equity curve in local SQLite
"""

from __future__ import annotations

import datetime
import sqlite3
import uuid
from pathlib import Path
from typing import Dict, List, Optional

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


class PaperBroker(BaseBroker):
    """Local SQLite paper-trading ledger tailored for China A-shares."""

    def __init__(
        self,
        db_path: str | Path = "instock/data/paper_trading.db",
        initial_capital: float = 200000.0,
        risk_config: Optional[RiskConfig] = None,
        fee_config: Optional[FeeConfig] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.fee_config = fee_config or FeeConfig()
        self.risk_manager = RiskManager(risk_config=risk_config, fee_config=self.fee_config)
        self._init_db(initial_capital)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self, initial_capital: float) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    last_trade_date TEXT NOT NULL,
                    prev_day_equity REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS positions (
                    code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    total_qty INTEGER NOT NULL,
                    available_qty INTEGER NOT NULL,
                    avg_cost REAL NOT NULL,
                    last_price REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    last_buy_date TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    trade_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    price REAL NOT NULL,
                    fee REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    reason TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS equity_history (
                    trade_date TEXT PRIMARY KEY,
                    cash REAL NOT NULL,
                    market_value REAL NOT NULL,
                    total_equity REAL NOT NULL,
                    total_return_pct REAL NOT NULL
                );
                """
            )
            cur = conn.execute("SELECT id FROM account WHERE id = 1")
            if cur.fetchone() is None:
                today = datetime.date.today().strftime("%Y-%m-%d")
                conn.execute(
                    """
                    INSERT INTO account (id, initial_capital, cash, last_trade_date, prev_day_equity)
                    VALUES (1, ?, ?, ?, ?)
                    """,
                    (float(initial_capital), float(initial_capital), today, float(initial_capital)),
                )

    def roll_trading_day(self, new_trade_date: str) -> None:
        """
        Advance ledger to a new trading date: unlocks T+1 bought shares and
        updates prev_day_equity baseline for daily loss circuit-breaker tracking.
        """
        with self._connect() as conn:
            row = conn.execute("SELECT last_trade_date, cash FROM account WHERE id = 1").fetchone()
            if row is None or new_trade_date <= row["last_trade_date"]:
                return

            # Unlock all T+1 shares bought on earlier trading days
            conn.execute(
                "UPDATE positions SET available_qty = total_qty WHERE last_buy_date < ?",
                (new_trade_date,),
            )
            mv_row = conn.execute("SELECT COALESCE(SUM(total_qty * last_price), 0) AS mv FROM positions").fetchone()
            current_equity = float(row["cash"]) + float(mv_row["mv"])
            conn.execute(
                "UPDATE account SET last_trade_date = ?, prev_day_equity = ? WHERE id = 1",
                (new_trade_date, round(current_equity, 2)),
            )

    def get_positions(self) -> List[Position]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM positions WHERE total_qty > 0 ORDER BY code").fetchall()
        return [
            Position(
                code=r["code"],
                name=r["name"],
                total_qty=int(r["total_qty"]),
                available_qty=int(r["available_qty"]),
                avg_cost=float(r["avg_cost"]),
                last_price=float(r["last_price"]),
                stop_loss=float(r["stop_loss"]) if r["stop_loss"] is not None else None,
                take_profit=float(r["take_profit"]) if r["take_profit"] is not None else None,
                last_buy_date=str(r["last_buy_date"]),
            )
            for r in rows
        ]

    def get_position(self, code: str) -> Optional[Position]:
        code6, _ = normalize_symbol(code)
        for pos in self.get_positions():
            if pos.code == code6:
                return pos
        return None

    def get_account(self) -> AccountInfo:
        positions = self.get_positions()
        with self._connect() as conn:
            acc = conn.execute("SELECT * FROM account WHERE id = 1").fetchone()
        initial_cap = float(acc["initial_capital"])
        cash = round(float(acc["cash"]), 2)
        prev_day_equity = float(acc["prev_day_equity"])
        market_value = round(sum(p.market_value for p in positions), 2)
        total_equity = round(cash + market_value, 2)
        total_pnl = round(total_equity - initial_cap, 2)
        total_return_pct = round(total_pnl / initial_cap * 100.0, 2) if initial_cap > 0 else 0.0
        daily_pnl_pct = (
            round((total_equity - prev_day_equity) / prev_day_equity * 100.0, 2)
            if prev_day_equity > 0
            else 0.0
        )
        return AccountInfo(
            initial_capital=initial_cap,
            cash=cash,
            market_value=market_value,
            total_equity=total_equity,
            total_pnl=total_pnl,
            total_return_pct=total_return_pct,
            daily_pnl_pct=daily_pnl_pct,
            position_count=len(positions),
            positions=positions,
        )

    def place_order(self, order: OrderRequest) -> OrderResult:
        trade_date = order.trade_date or datetime.date.today().strftime("%Y-%m-%d")
        self.roll_trading_day(trade_date)

        code6, _ = normalize_symbol(order.code)
        side = order.side.upper()
        account = self.get_account()
        position = self.get_position(code6)

        ok, msg = self.risk_manager.validate_order(order, account, position)
        if not ok:
            return OrderResult(
                accepted=False,
                order_id="",
                code=code6,
                side=side,
                quantity=order.quantity,
                filled_price=order.price,
                fee=0.0,
                message=msg,
                trade_date=trade_date,
            )

        fee = self.fee_config.calculate(code6, side, order.price, order.quantity)
        order_id = f"PAPER-{uuid.uuid4().hex[:10].upper()}"
        now_iso = datetime.datetime.now().isoformat(timespec="seconds")
        realized_pnl = 0.0

        with self._connect() as conn:
            if side == "BUY":
                cost_total = round(order.price * order.quantity + fee, 2)
                new_cash = round(account.cash - cost_total, 2)
                conn.execute("UPDATE account SET cash = ? WHERE id = 1", (new_cash,))

                if position is None:
                    avail = 0 if self.risk_manager.risk.enforce_t_plus_1 else order.quantity
                    avg_cost = round(cost_total / order.quantity, 4)
                    conn.execute(
                        """
                        INSERT INTO positions
                        (code, name, total_qty, available_qty, avg_cost, last_price, stop_loss, take_profit, last_buy_date)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            code6,
                            order.name or code6,
                            order.quantity,
                            avail,
                            avg_cost,
                            order.price,
                            order.stop_loss,
                            order.take_profit,
                            trade_date,
                        ),
                    )
                else:
                    new_total = position.total_qty + order.quantity
                    new_avail = position.available_qty + (
                        0 if self.risk_manager.risk.enforce_t_plus_1 else order.quantity
                    )
                    new_avg = round(
                        (position.avg_cost * position.total_qty + cost_total) / new_total,
                        4,
                    )
                    conn.execute(
                        """
                        UPDATE positions
                        SET name = ?, total_qty = ?, available_qty = ?, avg_cost = ?,
                            last_price = ?, stop_loss = COALESCE(?, stop_loss),
                            take_profit = COALESCE(?, take_profit), last_buy_date = ?
                        WHERE code = ?
                        """,
                        (
                            order.name or position.name,
                            new_total,
                            new_avail,
                            new_avg,
                            order.price,
                            order.stop_loss,
                            order.take_profit,
                            trade_date,
                            code6,
                        ),
                    )
            else:
                assert position is not None
                proceeds = round(order.price * order.quantity - fee, 2)
                realized_pnl = round(proceeds - position.avg_cost * order.quantity, 2)
                new_cash = round(account.cash + proceeds, 2)
                conn.execute("UPDATE account SET cash = ? WHERE id = 1", (new_cash,))

                remaining = position.total_qty - order.quantity
                if remaining <= 0:
                    conn.execute("DELETE FROM positions WHERE code = ?", (code6,))
                else:
                    new_avail = max(0, position.available_qty - order.quantity)
                    conn.execute(
                        """
                        UPDATE positions
                        SET total_qty = ?, available_qty = ?, last_price = ?
                        WHERE code = ?
                        """,
                        (remaining, new_avail, order.price, code6),
                    )

            conn.execute(
                """
                INSERT INTO orders
                (order_id, trade_date, created_at, code, name, side, quantity, price, fee, realized_pnl, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    trade_date,
                    now_iso,
                    code6,
                    order.name or (position.name if position else code6),
                    side,
                    order.quantity,
                    order.price,
                    fee,
                    realized_pnl,
                    order.reason,
                ),
            )

        return OrderResult(
            accepted=True,
            order_id=order_id,
            code=code6,
            side=side,
            quantity=order.quantity,
            filled_price=order.price,
            fee=fee,
            message="模拟盘成交",
            trade_date=trade_date,
        )

    def mark_to_market(self, prices: Dict[str, float], trade_date: Optional[str] = None) -> AccountInfo:
        """Update last prices for open positions and record daily equity snapshot."""
        date_str = trade_date or datetime.date.today().strftime("%Y-%m-%d")
        self.roll_trading_day(date_str)
        with self._connect() as conn:
            for raw_code, price in prices.items():
                if price <= 0:
                    continue
                code6, _ = normalize_symbol(raw_code)
                conn.execute("UPDATE positions SET last_price = ? WHERE code = ?", (float(price), code6))

        acc = self.get_account()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO equity_history
                (trade_date, cash, market_value, total_equity, total_return_pct)
                VALUES (?, ?, ?, ?, ?)
                """,
                (date_str, acc.cash, acc.market_value, acc.total_equity, acc.total_return_pct),
            )
        return acc

    def check_stop_triggers(self, prices: Dict[str, float]) -> List[Dict[str, object]]:
        """Inspect open positions and flag any stop-loss or take-profit breaches."""
        alerts: List[Dict[str, object]] = []
        norm_prices = {normalize_symbol(k)[0]: float(v) for k, v in prices.items() if v > 0}
        for pos in self.get_positions():
            price = norm_prices.get(pos.code, pos.last_price)
            if pos.stop_loss is not None and price <= pos.stop_loss:
                alerts.append(
                    {
                        "code": pos.code,
                        "name": pos.name,
                        "trigger": "STOP_LOSS",
                        "price": price,
                        "threshold": pos.stop_loss,
                        "available_qty": pos.available_qty,
                        "message": f"{pos.code} {pos.name} 现价 {price:.2f} <= 止损位 {pos.stop_loss:.2f}",
                    }
                )
            elif pos.take_profit is not None and price >= pos.take_profit:
                alerts.append(
                    {
                        "code": pos.code,
                        "name": pos.name,
                        "trigger": "TAKE_PROFIT",
                        "price": price,
                        "threshold": pos.take_profit,
                        "available_qty": pos.available_qty,
                        "message": f"{pos.code} {pos.name} 现价 {price:.2f} >= 止盈位 {pos.take_profit:.2f}",
                    }
                )
        return alerts

    def get_order_history(self, limit: int = 50) -> List[Dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
