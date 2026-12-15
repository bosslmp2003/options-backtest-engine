"""A toy strategy. It exists to drive the engine and has no edge to find.

Buy one at-the-money call on a fixed day, hold it a fixed number of sessions,
sell it. On fairly priced synthetic options this must lose the spread and the
fees on average, which is what makes it useful as a test.
"""
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from .engine import MarketView, Skip
from .execution import Order
from .ledger import Ledger
from .pricing import paired_strikes
from .quotes import Contract
from .sessions import add_sessions, as_date, session_open_close


@dataclass
class HoldOneCall:
    trade_id: str
    entry_day: date
    hold_sessions: int = 5
    entry_minutes_after_open: int = 30
    exit_minutes_before_close: int = 30
    min_sessions_left: int = 2          # life the contract must still have after the exit
    contract: Contract | None = field(default=None, init=False)
    _decided: bool = field(default=False, init=False)

    def __post_init__(self):
        self.entry_day = as_date(self.entry_day)
        self.exit_day = add_sessions(self.entry_day, self.hold_sessions)
        opened = session_open_close(self.entry_day)[0]
        close = session_open_close(self.exit_day)[1]
        self.entry_time = opened + pd.Timedelta(minutes=self.entry_minutes_after_open)
        # Counted back from the close, so a half day needs no special case.
        self.exit_time = close - pd.Timedelta(minutes=self.exit_minutes_before_close)

    def on_bar(self, view: MarketView, ledger: Ledger, pending: frozenset[str]):
        when = view.when
        if not self._decided:
            if when < self.entry_time:
                return []
            self._decided = True   # one attempt: a rejected entry is not chased
            if when.date() != self.entry_day:
                return [Skip(self.trade_id, "no_bar_on_entry_day")]
            return [self._entry(view)]
        if self.contract is None or when < self.exit_time or self.trade_id in pending:
            return []
        if ledger.position(self.trade_id, self.contract).quantity > 0:
            return [Order.sell(self.trade_id, self.contract)]   # sent again on each bar until it fills
        return []

    def _entry(self, view: MarketView) -> Order | Skip:
        chain = view.chain()
        earliest = add_sessions(self.exit_day, self.min_sessions_left)
        expirations = sorted(day for day in chain["expiration"].unique() if day >= earliest)
        if not expirations:
            return Skip(self.trade_id, "no_expiration")
        pairs = paired_strikes(chain[chain["expiration"] == expirations[0]])
        if pairs.empty:
            return Skip(self.trade_id, "no_call_put_pair")
        # The strike where the call and the put cost the same is the one at the forward.
        self.contract = Contract(expirations[0], float(pairs.index[0]), "C")
        return Order.buy(self.trade_id, self.contract)
