"""Small builders shared by the tests. Every number in them is made up."""
import pandas as pd

from optbt.ledger import Fill
from optbt.quotes import REQUIRED_COLUMNS, Contract

DAY = "2024-03-05"          # an ordinary Tuesday session
EXPIRY = "2024-03-15"
CALL_100 = Contract.of(EXPIRY, 100, "C")
CALL_105 = Contract.of(EXPIRY, 105, "C")


def ts(clock: str, day: str = DAY) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {clock}", tz="America/New_York")


def row(clock, bid, ask, strike=100.0, right="C", expiration=EXPIRY, day=DAY):
    return (f"{day} {clock}", expiration, strike, right, bid, ask)


def frame(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(REQUIRED_COLUMNS))


def fill(quantity, price, fee, contract=CALL_100, trade_id="t1", clock="10:00") -> Fill:
    when = ts(clock)
    return Fill(trade_id, when, contract, quantity, price, fee, price, price, when)


class Script:
    """A strategy that sends fixed actions at fixed times."""

    def __init__(self, plan: dict):
        self.plan = {ts(clock): actions for clock, actions in plan.items()}

    def on_bar(self, view, ledger, pending):
        return self.plan.get(view.when, [])
