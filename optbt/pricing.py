"""European Black-Scholes prices, implied volatility and the parity forward.

These are model values for diagnostics and for the synthetic data. They are
never used as fills: the engine only fills on quotes. There is no dividend and
no early-exercise model here. Time is in years and the caller chooses the
clock, as long as the rate and the volatility are quoted on the same one.
"""
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

MAX_VOLATILITY = 10.0
VOLATILITY_TOLERANCE = 1e-8


def _is_call(right) -> bool:
    value = str(right).strip().upper()
    if value in ("C", "CALL"):
        return True
    if value in ("P", "PUT"):
        return False
    raise ValueError("right must be a call or a put")


def bs_price(spot, strike, years, rate, volatility, right):
    """Black-Scholes price. Accepts numbers or numpy arrays that broadcast."""
    call = _is_call(right)
    spot, strike, years, volatility = (np.asarray(x, dtype=float) for x in (spot, strike, years, volatility))
    if (np.any(~np.isfinite(spot)) or np.any(spot <= 0) or np.any(strike <= 0)
            or np.any(years < 0) or np.any(volatility < 0) or not math.isfinite(rate)):
        raise ValueError("Spot and strike must be positive, time and volatility nonnegative")
    discounted = strike * np.exp(-rate * years)
    spread = volatility * np.sqrt(years)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(spot / discounted)) / spread + spread / 2.0
        value = (spot * ndtr(d1) - discounted * ndtr(d1 - spread) if call
                 else discounted * ndtr(spread - d1) - spot * ndtr(-d1))
    intrinsic = np.maximum(spot - discounted if call else discounted - spot, 0.0)
    value = np.where(spread > 0, np.maximum(value, 0.0), intrinsic)
    return float(value) if value.ndim == 0 else value


def implied_volatility(price, spot, strike, years, rate, right) -> float | None:
    """The volatility that reprices `price`, or None when there is none.

    A price below discounted intrinsic value, at or above the no-arbitrage
    ceiling, or with no time left has no implied volatility.
    """
    try:
        call = _is_call(right)
        if not all(math.isfinite(x) for x in (price, spot, strike, years, rate)) or years <= 0:
            return None
        discounted = strike * math.exp(-rate * years)
        lower = max(spot - discounted if call else discounted - spot, 0.0)
        upper = spot if call else discounted
        tolerance = 1e-12 * max(spot, discounted, 1.0)
        if price < lower - tolerance or price >= upper:
            return None
        if price - lower <= tolerance:
            return 0.0

        def error(volatility):
            return bs_price(spot, strike, years, rate, volatility, right) - price

        if error(MAX_VOLATILITY) < 0:
            return None
        return float(brentq(error, 0.0, MAX_VOLATILITY, xtol=VOLATILITY_TOLERANCE, maxiter=200))
    except (ValueError, TypeError, OverflowError, RuntimeError):
        return None


def paired_strikes(chain: pd.DataFrame) -> pd.DataFrame:
    """Strikes of one expiration that have both a call and a put mid.

    Indexed by strike, with columns C and P, sorted by |C - P|. The first row
    is the strike closest to the forward, with no model, rate or clock needed.
    """
    if chain["expiration"].nunique() > 1:
        raise ValueError("Pass the rows of one expiration")
    mids = chain.pivot(index="strike", columns="right", values="mid").reindex(columns=["C", "P"]).dropna()
    order = (mids["C"] - mids["P"]).abs().sort_values(kind="stable").index
    return mids.loc[order]


def implied_forward(chain: pd.DataFrame, years: float, rate: float, pairs: int = 3) -> float:
    """Forward price from put-call parity: F = K + exp(rT) (C - P).

    Option quote files carry no stock price. Parity gives one from the options
    themselves. The median over the few strikes nearest the money keeps one
    stale quote from moving the answer.
    """
    mids = paired_strikes(chain).head(pairs)
    if mids.empty:
        raise ValueError("No strike has both a call and a put quote")
    forwards = mids.index.to_numpy() + math.exp(rate * years) * (mids["C"] - mids["P"]).to_numpy()
    return float(np.median(forwards))
