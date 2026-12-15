"""The ledger: every fill as a cashflow, positions at average cost, and NAV.

Accounting rules, all checked by `Ledger.check` after every run:

* A fill moves cash by -quantity x 100 x price - fee. Buying is a positive
  quantity, selling a negative one.
* A position carries a signed basis: the net cash paid to hold it, fees
  included. A long position has a positive basis, a short one a negative basis.
* A fill that reduces a position releases basis in proportion (average cost)
  and realizes P&L = cashflow - released basis. Fees on both sides are in it.
* At any time: cash - starting cash = realized P&L - basis still open.
* NAV = cash + sum of quantity x 100 x price over open positions.
"""
import math
from dataclasses import dataclass

import pandas as pd

from .quotes import Contract

MULTIPLIER = 100


@dataclass(frozen=True)
class Fill:
    trade_id: str
    timestamp: pd.Timestamp
    contract: Contract
    quantity: int            # contracts, positive bought, negative sold
    price: float             # per share
    fee: float               # dollars, always a cost
    bid: float
    ask: float
    quote_time: pd.Timestamp

    @property
    def cashflow(self) -> float:
        return -self.quantity * MULTIPLIER * self.price - self.fee


@dataclass
class Position:
    quantity: int = 0
    basis: float = 0.0


class Ledger:
    def __init__(self, starting_cash: float = 0.0):
        self.starting_cash = float(starting_cash)
        self.cash = self.starting_cash
        self.realized = 0.0
        self.positions: dict[tuple[str, Contract], Position] = {}
        self.rows: list[dict] = []

    def position(self, trade_id: str, contract: Contract) -> Position:
        return self.positions.get((trade_id, contract), Position())

    def open_positions(self) -> dict[tuple[str, Contract], Position]:
        return {key: held for key, held in self.positions.items() if held.quantity != 0}

    def apply(self, fill: Fill) -> None:
        if fill.quantity == 0 or not math.isfinite(fill.price) or fill.price < 0 or fill.fee < 0:
            raise ValueError("A fill needs a nonzero quantity, a price at or above zero and a fee that is a cost")
        held = self.positions.setdefault((fill.trade_id, fill.contract), Position())
        flow = fill.cashflow
        opening = held.quantity == 0 or (held.quantity > 0) == (fill.quantity > 0)
        released = realized = 0.0
        if opening:
            held.basis -= flow
        else:
            if abs(fill.quantity) > abs(held.quantity):
                raise ValueError("A fill may close a position but not reverse it. Send two orders.")
            released = held.basis * abs(fill.quantity) / abs(held.quantity)
            realized = flow - released
            held.basis -= released
        held.quantity += fill.quantity
        if held.quantity == 0:
            held.basis = 0.0
        self.cash += flow
        self.realized += realized
        self.rows.append({
            "trade_id": fill.trade_id, "timestamp": fill.timestamp,
            "expiration": fill.contract.expiration, "strike": fill.contract.strike,
            "right": fill.contract.right, "quantity": fill.quantity, "price": fill.price,
            "fee": fill.fee, "bid": fill.bid, "ask": fill.ask, "quote_time": fill.quote_time,
            "cashflow": flow, "opening_cash": -flow if opening else 0.0,
            "realized_pnl": realized, "position_after": held.quantity,
            "basis_after": held.basis, "cash_after": self.cash,
        })

    def check(self) -> None:
        """Raise if cash, realized P&L and open basis do not reconcile."""
        basis = sum(held.basis for held in self.positions.values())
        flows = sum(row["cashflow"] for row in self.rows)
        moved = self.cash - self.starting_cash
        if not math.isclose(moved, flows, rel_tol=1e-10, abs_tol=1e-7):
            raise AssertionError("Cash does not equal the sum of the fill cashflows")
        if not math.isclose(moved, self.realized - basis, rel_tol=1e-10, abs_tol=1e-7):
            raise AssertionError("Cash does not equal realized P&L minus open basis")

    def nav(self, prices: dict[Contract, float]) -> float:
        """Cash plus open positions valued at `prices`. A missing price raises."""
        value = self.cash
        for (_, contract), held in self.open_positions().items():
            value += held.quantity * MULTIPLIER * prices[contract]
        return value

    def fills(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def trades(self) -> pd.DataFrame:
        """One row per trade id.

        `entry_cash` is the net cash paid to open, fees included. A trade is
        flat when every contract it touched is back to zero. Only then does it
        have a net P&L, and a return when it was opened for a net debit.
        """
        output = []
        for trade_id, rows in self.fills().groupby("trade_id", sort=False) if self.rows else []:
            flat = all(held.quantity == 0 for (owner, _), held in self.positions.items() if owner == trade_id)
            entry_cash = float(rows["opening_cash"].sum())
            net = float(rows["cashflow"].sum()) if flat else None
            output.append({
                "trade_id": trade_id, "flat": flat,
                "entry_time": rows["timestamp"].iloc[0],
                "exit_time": rows["timestamp"].iloc[-1] if flat else pd.NaT,
                "fills": len(rows), "entry_cash": entry_cash, "fees": float(rows["fee"].sum()),
                "net_pnl": net,
                "roi_pct": 100.0 * net / entry_cash if flat and entry_cash > 0 else None,
            })
        columns = ["trade_id", "flat", "entry_time", "exit_time", "fills", "entry_cash", "fees", "net_pnl", "roi_pct"]
        return pd.DataFrame(output, columns=columns)
