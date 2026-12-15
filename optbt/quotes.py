"""NBBO option quotes: the schema, the validity rules and causal lookups.

A quote row is one contract at one instant: timestamp, expiration, strike,
right, bid, ask. The mid is always recomputed from bid and ask.

Two levels of validity are kept apart.

* A defect means the row is not a market at all: a nonfinite or negative
  price, an ask at or below zero, a crossed quote, a stamp outside the regular
  session, or two rows that disagree for the same contract and instant.
* A screen means the row is a market but too poor to open a position on: a mid
  below the minimum, or a spread too wide for its mid.

Opening a position needs a row with no defect and no screen. Closing or
marking a position already held needs only a row with no defect, because a
position cannot be ignored once it has become cheap or illiquid.

Rows with a defect are kept in the book. The latest row of a contract is the
only one ever read, so a newer bad row blocks an older good one.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

import numpy as np
import pandas as pd

from .sessions import NY, as_date, ny_timestamp, session_open_close

REQUIRED_COLUMNS = ("timestamp", "expiration", "strike", "right", "bid", "ask")
KEYS = ["timestamp", "expiration", "strike", "right"]
# A value exactly on a threshold passes. Quotes are decimals with a few digits,
# so a binary rounding error near 1e-16 must never decide a comparison.
EPSILON = 1e-9
RIGHTS = {"C": "C", "CALL": "C", "P": "P", "PUT": "P"}


class Contract(NamedTuple):
    expiration: date
    strike: float
    right: str

    @classmethod
    def of(cls, expiration, strike, right) -> "Contract":
        return cls(as_date(expiration), float(strike), RIGHTS[str(right).strip().upper()])


@dataclass(frozen=True)
class QuotePolicy:
    """Placeholder thresholds. Tune them to the data being used."""
    max_age_seconds: float = 120.0   # oldest quote that may still be traded
    min_mid: float = 0.05            # entry screen: smallest acceptable mid
    max_spread_ratio: float = 0.5    # entry screen: (ask - bid) / mid at most this

    def __post_init__(self):
        for name in ("max_age_seconds", "min_mid", "max_spread_ratio"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class Quote:
    contract: Contract
    timestamp: pd.Timestamp   # when the quote was observed, not when it is used
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


class NoQuote(Exception):
    """No quote can be used. `reason` says why."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _unique_map(values: pd.Series, convert) -> pd.Series:
    """Convert each distinct value once. A value that fails becomes missing."""
    table = {}
    for value in pd.unique(values):
        try:
            table[value] = convert(value)
        except (TypeError, ValueError, KeyError):
            table[value] = None
    return values.map(table)


def _timestamps(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        if values.dt.tz is None:
            return values.dt.tz_localize(NY, ambiguous="NaT", nonexistent="NaT")
        return values.dt.tz_convert(NY)
    stamps = _unique_map(values, ny_timestamp)
    return pd.to_datetime(stamps, utc=True, errors="coerce").dt.tz_convert(NY)


def _prices(values: pd.Series) -> pd.Series:
    """Numbers and numeric text are prices. A bool is not."""
    numbers = pd.to_numeric(values, errors="coerce")
    if values.dtype == bool:
        return numbers.astype(float) * np.nan
    if values.dtype == object:
        numbers = numbers.mask(values.map(lambda v: isinstance(v, (bool, np.bool_))))
    return numbers.astype(float)


def _in_session(stamps: pd.Series) -> np.ndarray:
    codes, days = pd.factorize(stamps.dt.normalize())
    opens, closes = np.zeros(len(days), dtype="int64"), np.zeros(len(days), dtype="int64")
    for i, day in enumerate(days):
        session = session_open_close(day.date())
        if session is not None:
            opens[i], closes[i] = session[0].value, session[1].value
    ns = stamps.dt.as_unit("ns").astype("int64").to_numpy()
    return (ns >= opens[codes]) & (ns < closes[codes])


def normalize_quotes(frame: pd.DataFrame, policy: QuotePolicy | None = None):
    """Return (rows, issue counts). Rows carry `mid`, `defect` and `screen`.

    A row whose contract or timestamp cannot be read is dropped and counted.
    Every other row is kept, whatever its prices, so it can block older rows.
    Identical duplicates are merged and counted. Duplicates that disagree are
    never resolved by row order: the row is kept with a defect.
    """
    policy = policy or QuotePolicy()
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing quote columns: {sorted(missing)}")
    data = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
    issues = Counter(rows=len(data))
    data["timestamp"] = _timestamps(data["timestamp"])
    data["expiration"] = _unique_map(data["expiration"], as_date)
    data["right"] = _unique_map(data["right"], lambda v: RIGHTS[str(v).strip().upper()])
    for column in ("strike", "bid", "ask"):
        data[column] = _prices(data[column])
    unreadable = (data["timestamp"].isna() | data["expiration"].isna() | data["right"].isna()
                  | ~np.isfinite(data["strike"]) | (data["strike"] <= 0))
    issues["unreadable_rows"] = int(unreadable.sum())
    data = data.loc[~unreadable].copy()

    bid, ask = data["bid"].to_numpy(), data["ask"].to_numpy()
    with np.errstate(invalid="ignore"):
        mid = (bid + ask) / 2.0
        defect = np.select(
            [~(np.isfinite(bid) & np.isfinite(ask)), bid < 0, ask <= 0, ask < bid,
             ~_in_session(data["timestamp"])],
            ["nonfinite", "negative_bid", "nonpositive_ask", "crossed", "outside_session"],
            default="")
        screen = np.select(
            [mid < policy.min_mid - EPSILON,
             (ask - bid) > policy.max_spread_ratio * mid + EPSILON],
            ["tiny_mid", "wide_spread"], default="")
    data["mid"] = mid
    data["defect"] = pd.Series(defect, index=data.index, dtype=object)
    data["screen"] = pd.Series(np.where(defect == "", screen, ""), index=data.index, dtype=object)

    repeated = data.duplicated(KEYS, keep=False)
    issues["duplicate_rows"] = int(data.duplicated(KEYS).sum())
    if repeated.any():
        differs = (data.loc[repeated].groupby(KEYS)[["bid", "ask"]]
                   .transform("nunique", dropna=False).max(axis=1) > 1)
        data.loc[differs.index[differs.to_numpy()], ["defect", "screen"]] = ["conflicting_duplicate", ""]
    data = data.drop_duplicates(KEYS).sort_values(KEYS, kind="stable").reset_index(drop=True)

    for column in ("defect", "screen"):
        for name, count in data.loc[data[column] != "", column].value_counts().items():
            issues[name] = int(count)
    issues["tradable_rows"] = int(((data["defect"] == "") & (data["screen"] == "")).sum())
    return data, issues


class QuoteBook:
    """Read-only quotes with one question: what could be traded at `when`?

    Every lookup is causal. It reads rows stamped at or before `when`, in the
    same session, and no older than `policy.max_age_seconds`. Nothing stamped
    later can change an answer, which the tests check directly.
    """

    def __init__(self, frame: pd.DataFrame, policy: QuotePolicy | None = None):
        self.policy = policy or QuotePolicy()
        self.data, self.issues = normalize_quotes(frame, self.policy)
        self._ns = self.data["timestamp"].dt.as_unit("ns").astype("int64").to_numpy()
        self._bid, self._ask = self.data["bid"].to_numpy(), self.data["ask"].to_numpy()
        self._defect, self._screen = self.data["defect"].to_numpy(), self.data["screen"].to_numpy()
        groups = self.data.groupby(["expiration", "strike", "right"], sort=False).indices
        self._rows = {Contract(*key): (rows, self._ns[rows]) for key, rows in groups.items()}
        self._max_age = int(round(self.policy.max_age_seconds * 1e9))
        tradable_time = self.data.loc[self.data["defect"] != "outside_session", "timestamp"]
        self.times = pd.DatetimeIndex(tradable_time.unique()).sort_values()

    def _window(self, when: pd.Timestamp) -> tuple[int, int]:
        session = session_open_close(when.date())
        if session is None or not session[0] <= when < session[1]:
            raise NoQuote("outside_session")
        return max(session[0].value, when.value - self._max_age), when.value

    def quote(self, contract: Contract, when, *, opening: bool = True) -> Quote:
        """The latest quote of one contract at `when`, or raise NoQuote."""
        when = ny_timestamp(when)
        oldest, now = self._window(when)
        if contract not in self._rows:
            raise NoQuote("unknown_contract")
        if contract.expiration < when.date():
            raise NoQuote("expired")
        rows, times = self._rows[contract]
        position = int(np.searchsorted(times, now, side="right")) - 1
        if position < 0 or times[position] < oldest:
            raise NoQuote("no_fresh_quote")
        row = rows[position]
        if self._defect[row]:
            raise NoQuote(self._defect[row])
        if opening and self._screen[row]:
            raise NoQuote(self._screen[row])
        stamp = pd.Timestamp(int(times[position]), tz="UTC").tz_convert(NY)
        return Quote(contract, stamp, float(self._bid[row]), float(self._ask[row]))

    def chain(self, when, *, expiration=None, opening: bool = True) -> pd.DataFrame:
        """Every contract that could be traded at `when`, one row each."""
        when = ny_timestamp(when)
        try:
            oldest, now = self._window(when)
        except NoQuote:
            return self.data.iloc[:0].copy()
        left = np.searchsorted(self._ns, oldest, side="left")
        right = np.searchsorted(self._ns, now, side="right")
        latest = self.data.iloc[left:right].drop_duplicates(["expiration", "strike", "right"], keep="last")
        keep = (latest["defect"] == "") & (latest["expiration"] >= when.date())
        if opening:
            keep &= latest["screen"] == ""
        if expiration is not None:
            keep &= latest["expiration"] == as_date(expiration)
        return latest.loc[keep].drop(columns=["defect", "screen"]).reset_index(drop=True)
