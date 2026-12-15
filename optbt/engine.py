"""The event loop: one bar at a time, decide, fill, mark.

On each bar the engine first fills the orders that are due, then shows the
strategy a view of the market at that instant, then queues what the strategy
sends. An order is filled `latency_bars` bars after the decision (one by
default), so a strategy never trades on the same quote it decided on unless
that is asked for.

The strategy only ever receives a `MarketView`, which is pinned to the
current bar. It has no way to ask for a later quote.

A trade ends in one of four states.

* completed: opened and closed. It has a net P&L and a return.
* skipped: the strategy found nothing to trade and said why.
* rejected: an entry order was sent and could not be filled.
* incomplete: opened and still open when the data ends. It has no P&L. It is
  never closed at an invented price and never valued at zero.
"""
from dataclasses import dataclass, field
from typing import Iterable, Protocol

import numpy as np
import pandas as pd

from .execution import Order, Rejection, execute
from .fees import FeeModel
from .ledger import MULTIPLIER, Ledger
from .quotes import Contract, NoQuote, Quote, QuoteBook


@dataclass(frozen=True)
class Skip:
    trade_id: str
    reason: str


@dataclass(frozen=True)
class EngineConfig:
    fill_line: float = 1.0        # 1 = buy at the ask, sell at the bid
    latency_bars: int = 1         # bars between a decision and its fill
    starting_cash: float = 0.0
    fees: FeeModel = field(default_factory=FeeModel)

    def __post_init__(self):
        if not 0.0 <= self.fill_line <= 1.0 or self.latency_bars < 0:
            raise ValueError("fill_line must be in [0, 1] and latency_bars at least 0")


class MarketView:
    """The market as it could be seen at one instant, and nothing later."""

    def __init__(self, book: QuoteBook, when: pd.Timestamp):
        self._book, self.when = book, when

    def chain(self, expiration=None) -> pd.DataFrame:
        return self._book.chain(self.when, expiration=expiration)

    def quote(self, contract: Contract, *, opening: bool = True) -> Quote:
        return self._book.quote(contract, self.when, opening=opening)


class Strategy(Protocol):
    def on_bar(self, view: MarketView, ledger: Ledger,
               pending: frozenset[str]) -> Iterable[Order | Skip]:
        """Return the orders to send now. `pending` holds trade ids with an order waiting."""


@dataclass
class Result:
    fills: pd.DataFrame
    trades: pd.DataFrame
    nav: pd.DataFrame
    rejections: pd.DataFrame
    ledger: Ledger


def _mark(ledger: Ledger, book: QuoteBook, when: pd.Timestamp, fees: FeeModel) -> dict:
    """NAV at the mid and at liquidation. Unknown when any leg has no quote."""
    at_mid = at_exit = 0.0
    unmarked = 0
    held_now = ledger.open_positions()
    for (_, contract), held in held_now.items():
        try:
            quote = book.quote(contract, when, opening=False)
        except NoQuote:
            unmarked += 1
            continue
        at_mid += held.quantity * MULTIPLIER * quote.mid
        far_side = quote.bid if held.quantity > 0 else quote.ask
        if far_side > 0:   # a long position with a zero bid cannot be sold: worth nothing, no fee
            at_exit += held.quantity * MULTIPLIER * far_side - fees.fee(held.quantity)
    known = unmarked == 0
    return {"timestamp": when, "cash": ledger.cash,
            "nav_mid": ledger.cash + at_mid if known else np.nan,
            "nav_liquidation": ledger.cash + at_exit if known else np.nan,
            "open_positions": len(held_now), "unmarked": unmarked}


def _trades(ledger: Ledger, seen: list[str], skips: dict[str, str],
            rejections: list[Rejection]) -> pd.DataFrame:
    filled = ledger.trades().set_index("trade_id")
    first, last = {}, {}
    for rejection in rejections:
        first.setdefault(rejection.trade_id, rejection.reason)
        last[rejection.trade_id] = rejection.reason
    rows = []
    for trade_id in seen:
        row = {"trade_id": trade_id}
        if trade_id in filled.index:
            values = filled.loc[trade_id].to_dict()
            flat = bool(values.pop("flat"))
            row.update(status="completed" if flat else "incomplete",
                       reason="" if flat else last.get(trade_id, "open_at_end_of_data"), **values)
        elif trade_id in first:
            row.update(status="rejected", reason=first[trade_id])
        else:
            row.update(status="skipped", reason=skips[trade_id])
        rows.append(row)
    columns = ["trade_id", "status", "reason", "entry_time", "exit_time", "fills",
               "entry_cash", "fees", "net_pnl", "roi_pct"]
    trades = pd.DataFrame(rows, columns=columns)
    for column in ("entry_cash", "fees", "net_pnl", "roi_pct"):
        trades[column] = pd.to_numeric(trades[column], errors="coerce")
    return trades


def run(book: QuoteBook, strategy: Strategy, config: EngineConfig | None = None) -> Result:
    config = config or EngineConfig()
    ledger = Ledger(config.starting_cash)
    bars = book.times
    queue: list[tuple[int, Order]] = []
    rejections: list[Rejection] = []
    skips: dict[str, str] = {}
    seen: list[str] = []
    marks = []

    def settle(index, when):
        waiting = []
        for due, order in queue:
            if due > index:
                waiting.append((due, order))
                continue
            outcome = execute(order, book, when, ledger, config.fees, config.fill_line)
            if isinstance(outcome, Rejection):
                rejections.append(outcome)
            else:
                for fill in outcome:
                    ledger.apply(fill)
        queue[:] = waiting

    for index, when in enumerate(bars):
        settle(index, when)
        pending = frozenset(order.trade_id for _, order in queue)
        for action in strategy.on_bar(MarketView(book, when), ledger, pending) or ():
            if action.trade_id not in seen:
                seen.append(action.trade_id)
            if isinstance(action, Skip):
                skips[action.trade_id] = action.reason
            else:
                queue.append((index + config.latency_bars, action))
        settle(index, when)   # with no latency, an order fills on the bar that decided it
        if index + 1 == len(bars) or bars[index + 1].date() != when.date():
            marks.append(_mark(ledger, book, when, config.fees))
    for _, order in queue:
        rejections.append(Rejection(order.trade_id, bars[-1], "no_bar_left"))
    ledger.check()

    rejected = pd.DataFrame(
        [{"trade_id": r.trade_id, "timestamp": r.timestamp, "reason": r.reason,
          "expiration": r.contract.expiration if r.contract else None,
          "strike": r.contract.strike if r.contract else None,
          "right": r.contract.right if r.contract else None} for r in rejections],
        columns=["trade_id", "timestamp", "reason", "expiration", "strike", "right"])
    nav = pd.DataFrame(marks, columns=["timestamp", "cash", "nav_mid", "nav_liquidation",
                                       "open_positions", "unmarked"])
    return Result(ledger.fills(), _trades(ledger, seen, skips, rejections), nav, rejected, ledger)
