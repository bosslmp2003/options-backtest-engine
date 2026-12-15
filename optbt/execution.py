"""Orders and fills at the NBBO.

An order is a set of legs on fixed contracts, traded together or not at all.
Each leg is filled on its own quote: bought from the ask side, sold to the bid
side. The fill line `s` sets how far from the mid the fill lands.

    buy  = mid + s x (ask - mid)
    sell = mid + s x (bid - mid)

s = 1 pays the full spread (buy at the ask, sell at the bid) and is the
default. s = 0 fills at the mid, which a backtest should only report as an
upper bound. Prices are not rounded to the exchange tick.
"""
from dataclasses import dataclass

import pandas as pd

from .fees import FeeModel
from .ledger import Fill, Ledger
from .quotes import Contract, NoQuote, QuoteBook


@dataclass(frozen=True)
class Leg:
    contract: Contract
    ratio: int   # contracts per unit, positive to buy, negative to sell


@dataclass(frozen=True)
class Order:
    trade_id: str
    legs: tuple[Leg, ...]
    quantity: int = 1

    def __post_init__(self):
        if self.quantity <= 0 or not self.legs or any(leg.ratio == 0 for leg in self.legs):
            raise ValueError("An order needs a positive quantity and legs with a nonzero ratio")
        if len({leg.contract for leg in self.legs}) != len(self.legs):
            raise ValueError("An order may name a contract once")

    @classmethod
    def buy(cls, trade_id: str, contract: Contract, quantity: int = 1) -> "Order":
        return cls(trade_id, (Leg(contract, 1),), quantity)

    @classmethod
    def sell(cls, trade_id: str, contract: Contract, quantity: int = 1) -> "Order":
        return cls(trade_id, (Leg(contract, -1),), quantity)


@dataclass(frozen=True)
class Rejection:
    trade_id: str
    timestamp: pd.Timestamp
    reason: str
    contract: Contract | None = None


def fill_price(bid: float, ask: float, buying: bool, fill_line: float) -> float:
    if not 0.0 <= fill_line <= 1.0:
        raise ValueError("The fill line must be between 0 (mid) and 1 (far side)")
    mid = (bid + ask) / 2.0
    return round(mid + fill_line * ((ask if buying else bid) - mid), 6)


def execute(order: Order, book: QuoteBook, when, ledger: Ledger,
            fees: FeeModel, fill_line: float = 1.0) -> list[Fill] | Rejection:
    """Fill every leg at `when`, or reject the whole order with the reason.

    A leg that opens or adds to a position must pass the entry screens. A leg
    that reduces a position needs only a quote with no defect.

    A zero bid is an observed market, not a missing quote. Nothing can be sold
    short into it, so an opening sale is rejected. A long position can still
    be closed against it: at the bid the price is zero, the position is
    abandoned and no fee is charged. Leaving such a trade open instead would
    drop the worst losers from the statistics.

    Nothing is applied to the ledger here.
    """
    when = pd.Timestamp(when)
    fills = []
    for leg in order.legs:
        signed = leg.ratio * order.quantity
        held = ledger.position(order.trade_id, leg.contract).quantity
        closing = held != 0 and (held > 0) != (signed > 0)
        if closing and abs(signed) > abs(held):
            return Rejection(order.trade_id, when, "exceeds_position", leg.contract)
        try:
            quote = book.quote(leg.contract, when, opening=not closing)
        except NoQuote as error:
            return Rejection(order.trade_id, when, error.reason, leg.contract)
        if signed < 0 and quote.bid <= 0 and not closing:
            return Rejection(order.trade_id, when, "zero_bid", leg.contract)
        price = fill_price(quote.bid, quote.ask, signed > 0, fill_line)
        fee = fees.fee(signed) if price > 0 else 0.0
        fills.append(Fill(order.trade_id, when, leg.contract, signed, price,
                          fee, quote.bid, quote.ask, quote.timestamp))
    return fills
