import math

import numpy as np
import pytest

from optbt.loader import load_book
from optbt.pricing import bs_price, implied_forward, implied_volatility, paired_strikes
from optbt.synthetic import SyntheticMarket


def test_textbook_values():
    # Spot 100, strike 100, one year, 5% rate, 20% volatility.
    assert bs_price(100, 100, 1.0, 0.05, 0.20, "C") == pytest.approx(10.450584, abs=1e-6)
    assert bs_price(100, 100, 1.0, 0.05, 0.20, "put") == pytest.approx(5.573526, abs=1e-6)


def test_put_call_parity_holds_on_arrays():
    strikes = np.array([80.0, 95.0, 100.0, 105.0, 130.0])
    call = bs_price(100, strikes, 0.5, 0.03, 0.35, "C")
    put = bs_price(100, strikes, 0.5, 0.03, 0.35, "P")
    assert call - put == pytest.approx(100 - strikes * math.exp(-0.03 * 0.5), abs=1e-10)


def test_no_time_or_no_volatility_gives_discounted_intrinsic_value():
    assert bs_price(110, 100, 0.0, 0.05, 0.20, "C") == 10.0
    assert bs_price(90, 100, 0.0, 0.05, 0.20, "P") == 10.0
    assert bs_price(110, 100, 1.0, 0.05, 0.0, "C") == pytest.approx(110 - 100 * math.exp(-0.05))
    assert bs_price(110, 100, 1.0, 0.05, 0.0, "P") == 0.0


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        bs_price(-1, 100, 1.0, 0.05, 0.2, "C")
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2, "straddle")


@pytest.mark.parametrize("right", ["C", "P"])
@pytest.mark.parametrize("volatility", [0.08, 0.37, 1.50])
def test_implied_volatility_inverts_the_price(right, volatility):
    price = bs_price(100, 105, 0.25, 0.03, volatility, right)
    assert implied_volatility(price, 100, 105, 0.25, 0.03, right) == pytest.approx(volatility, abs=1e-6)


def test_a_price_outside_the_no_arbitrage_bounds_has_no_implied_volatility():
    assert implied_volatility(4.0, 110, 100, 0.25, 0.03, "C") is None      # below intrinsic value
    assert implied_volatility(110.0, 110, 100, 0.25, 0.03, "C") is None    # at the ceiling
    assert implied_volatility(5.0, 100, 100, 0.0, 0.03, "C") is None       # no time left
    assert implied_volatility(float("nan"), 100, 100, 0.25, 0.03, "C") is None


def test_parity_recovers_the_hidden_spot_from_option_quotes_alone():
    market = SyntheticMarket()
    book = load_book(market)
    expiration = market.days[9]
    for when in (market.bars[0], market.bars[200], market.bars[555]):
        chain = book.chain(when, expiration=expiration)
        years = market.years(when, expiration)
        forward = market.spot(when) * math.exp(market.config.rate * years)
        assert implied_forward(chain, years, market.config.rate) == pytest.approx(forward, abs=0.03)
        nearest = paired_strikes(chain).index[0]
        assert abs(nearest - forward) <= market.config.strike_step / 2 + 0.03


def test_parity_needs_one_expiration_and_at_least_one_pair():
    market = SyntheticMarket()
    chain = load_book(market).chain(market.bars[0])
    with pytest.raises(ValueError):
        paired_strikes(chain)
    calls_only = chain[(chain["expiration"] == market.days[9]) & (chain["right"] == "C")]
    with pytest.raises(ValueError):
        implied_forward(calls_only, 0.03, 0.03)
