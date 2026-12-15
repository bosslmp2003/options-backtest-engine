"""A seeded, made-up option market, so everything runs with no data file.

The underlying follows a geometric Brownian motion. Each option is quoted
around its Black-Scholes value at the same volatility, with a spread rounded
out to the tick. Time runs on one clock for both, trading minutes only, so the
world is consistent with itself: there is no overnight move and no overnight
decay, and the options are fairly priced by construction.

That gives a known answer to test the engine against. Buying a fairly priced
option and selling it later must earn nothing on average at the mid, beyond
interest on the premium, and must lose the spread and the fees at the bid and
ask. If the engine reports anything else, the engine is wrong.

None of this resembles a real market. It has no skew, no jumps, no dividends
and a spread that never reacts to anything.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pricing import bs_price
from .quotes import REQUIRED_COLUMNS
from .sessions import as_date, ny_timestamp, session_days, session_open_close

YEAR_MINUTES = 252 * 390


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 1
    start: str = "2024-03-04"
    sessions: int = 10                         # sessions with quotes
    bar_minutes: int = 5
    spot: float = 100.0
    volatility: float = 0.30
    rate: float = 0.03
    strike_step: float = 2.5
    strikes_each_side: int = 6
    expiry_sessions: tuple[int, ...] = (4, 9, 19)   # session index whose close expires a series
    tick: float = 0.01
    half_spread: float = 0.02                  # dollars, added to a share of the value
    half_spread_pct: float = 0.02
    bad_quote_rate: float = 0.0                # share of rows damaged on purpose


class SyntheticMarket:
    def __init__(self, config: SyntheticConfig | None = None):
        self.config = config = config or SyntheticConfig()
        count = max(config.sessions, max(config.expiry_sessions) + 1)
        self.days = session_days(config.start, count)
        minutes = [int((close - opened).total_seconds() // 60)
                   for opened, close in map(session_open_close, self.days)]
        day_start = np.concatenate([[0], np.cumsum(minutes)])
        stamps, elapsed, day_index = [], [], []
        for i, day in enumerate(self.days[:config.sessions]):
            opened = session_open_close(day)[0]
            for offset in range(0, minutes[i], config.bar_minutes):   # the close itself is never quoted
                stamps.append(opened + pd.Timedelta(minutes=offset))
                elapsed.append(day_start[i] + offset)
                day_index.append(i)
        self.bars = pd.DatetimeIndex(stamps)
        self._elapsed = np.asarray(elapsed, dtype=float)
        self._day_index = np.asarray(day_index)
        self._expiry_minute = {self.days[i]: float(day_start[i] + minutes[i]) for i in config.expiry_sessions}

        rng = np.random.default_rng([config.seed, 0])
        step = np.diff(self._elapsed, prepend=0.0) / YEAR_MINUTES
        shocks = rng.standard_normal(len(step))
        drift = (config.rate - config.volatility ** 2 / 2.0) * step
        self.spots = config.spot * np.exp(np.cumsum(drift + config.volatility * np.sqrt(step) * shocks))
        self.strikes = config.spot + config.strike_step * np.arange(-config.strikes_each_side,
                                                                    config.strikes_each_side + 1)

    def years(self, when, expiration) -> float:
        """Time to expiry on the market's own clock, in years."""
        position = self.bars.get_loc(ny_timestamp(when))
        return (self._expiry_minute[as_date(expiration)] - self._elapsed[position]) / YEAR_MINUTES

    def spot(self, when) -> float:
        return float(self.spots[self.bars.get_loc(ny_timestamp(when))])

    def quotes(self) -> pd.DataFrame:
        config, parts = self.config, []
        for i in config.expiry_sessions:
            expiration = self.days[i]
            live = self._day_index <= i
            bars, spots = self.bars[live], self.spots[live]
            years = (self._expiry_minute[expiration] - self._elapsed[live]) / YEAR_MINUTES
            for right in ("C", "P"):
                value = bs_price(spots[:, None], self.strikes[None, :], years[:, None],
                                 config.rate, config.volatility, right)
                half = config.half_spread + config.half_spread_pct * value
                bid = np.maximum(np.floor((value - half) / config.tick + 1e-9), 0.0) * config.tick
                ask = np.ceil((value + half) / config.tick - 1e-9) * config.tick
                ask = np.maximum(ask, bid + config.tick)
                parts.append(pd.DataFrame({
                    "timestamp": bars.repeat(len(self.strikes)), "expiration": expiration,
                    "strike": np.tile(self.strikes, len(bars)), "right": right,
                    "bid": np.round(bid.ravel(), 6), "ask": np.round(ask.ravel(), 6)}))
        frame = pd.concat(parts, ignore_index=True)
        if config.bad_quote_rate > 0:
            frame = self._damage(frame)
        return frame.loc[:, list(REQUIRED_COLUMNS)]

    def _damage(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Cross, hollow out, blank or drop a random share of the rows.

        The damage uses its own random stream, so the price path of a seed is
        the same with and without it.
        """
        rng = np.random.default_rng([self.config.seed, 1])
        hit = rng.random(len(frame)) < self.config.bad_quote_rate
        kind = rng.integers(0, 4, len(frame))
        bid, ask = frame["bid"].to_numpy().copy(), frame["ask"].to_numpy().copy()
        crossed, hollow, blank, dropped = (hit & (kind == k) for k in range(4))
        bid[crossed], ask[crossed] = ask[crossed] + 0.05, bid[crossed]
        bid[hollow] = 0.0
        bid[blank] = np.nan
        frame = frame.assign(bid=bid, ask=ask)
        return frame.loc[~dropped].reset_index(drop=True)
