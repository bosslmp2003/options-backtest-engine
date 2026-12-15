"""Where quotes come from.

The engine does not read vendor files. It reads a table with the columns in
`quotes.REQUIRED_COLUMNS`, one row per contract and instant:

    timestamp    ISO text or datetime. A naive value means New York time.
    expiration   ISO date. The contract trades until that session's close.
    strike       positive number, in dollars
    right        C, P, call or put, in any case
    bid, ask     NBBO in dollars per share. A missing side is NaN, not zero.

To use real data, write a class with a `quotes` method that returns that table
for one underlying. Keep the download, the storage and any repair of the raw
files outside this package, so that a backtest only ever depends on the table.
`synthetic.SyntheticMarket` is the one source shipped here.
"""
from typing import Protocol

import pandas as pd

from .quotes import REQUIRED_COLUMNS, QuoteBook, QuotePolicy


class QuoteSource(Protocol):
    def quotes(self) -> pd.DataFrame:
        """All quote rows of one underlying, with at least REQUIRED_COLUMNS."""


def load_book(source: QuoteSource, policy: QuotePolicy | None = None) -> QuoteBook:
    frame = source.quotes()
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"The source is missing quote columns: {sorted(missing)}")
    return QuoteBook(frame, policy)
