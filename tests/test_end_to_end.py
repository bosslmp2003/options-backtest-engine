"""The whole chain on synthetic markets: offline, repeatable, causal, reconciled."""
import json
import socket

import numpy as np
import pandas as pd
import pytest

from optbt.demo import run_demo, write_demo
from optbt.engine import EngineConfig, run
from optbt.fees import FeeModel
from optbt.loader import load_book
from optbt.manifest import build_manifest
from optbt.quotes import QuoteBook
from optbt.report import summarise
from optbt.synthetic import SyntheticConfig, SyntheticMarket
from optbt.toy_strategy import HoldOneCall


def toy(market, **settings):
    book = load_book(market)
    return run(book, HoldOneCall("toy", market.days[1]), EngineConfig(**settings))


def raw_quote(quotes, when, contract):
    match = quotes[(quotes["timestamp"] == when) & (quotes["expiration"] == contract["expiration"])
                   & (quotes["strike"] == contract["strike"]) & (quotes["right"] == contract["right"])]
    assert len(match) == 1
    return match.iloc[0]


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("The run tried to open a network socket")
    monkeypatch.setattr(socket, "socket", refuse)


def test_the_demo_runs_offline_and_twice_the_same(no_network, tmp_path):
    first, second = run_demo(seeds=4), run_demo(seeds=4)
    for line in first["trades"]:
        pd.testing.assert_frame_equal(first["trades"][line], second["trades"][line])
        pd.testing.assert_frame_equal(first["fills"][line], second["fills"][line])
    folder = write_demo(first, tmp_path, "run")
    assert sorted(path.name for path in folder.iterdir()) == [
        "fills_bid_ask.csv", "fills_halfway.csv", "fills_mid.csv", "manifest.json", "summary.json",
        "trades_bid_ask.csv", "trades_halfway.csv", "trades_mid.csv"]
    with pytest.raises(FileExistsError):
        write_demo(first, tmp_path, "run")            # a run folder is never overwritten
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest == json.loads(json.dumps(build_manifest(first["settings"])))
    assert str(tmp_path) not in json.dumps(manifest)  # no machine path in the manifest


def test_the_toy_trade_matches_the_raw_quotes_it_was_filled_on():
    market = SyntheticMarket(SyntheticConfig(seed=3))
    quotes = market.quotes()
    result = toy(market)
    entry, exit_ = result.fills.iloc[0], result.fills.iloc[1]
    opened, close = market.bars[78], market.bars[7 * 78 - 1] + pd.Timedelta(minutes=5)
    # Decided 30 minutes after the open of the second session, filled on the next 5-minute bar.
    assert entry["timestamp"] == opened + pd.Timedelta(minutes=35)
    # Decided 30 minutes before the close, five sessions later, filled on the next bar.
    assert exit_["timestamp"] == close - pd.Timedelta(minutes=25)
    assert entry["expiration"] == market.days[9]      # the first series with two sessions left after the exit
    ask = raw_quote(quotes, entry["timestamp"], entry)["ask"]
    bid = raw_quote(quotes, exit_["timestamp"], exit_)["bid"]
    assert (entry["price"], exit_["price"]) == (ask, bid)
    trade = result.trades.iloc[0]
    assert trade["net_pnl"] == pytest.approx(100 * (bid - ask) - 2.00)
    assert trade["roi_pct"] == pytest.approx(100 * trade["net_pnl"] / (100 * ask + 1.00))


def test_fill_lines_differ_by_exactly_the_half_spreads():
    market = SyntheticMarket(SyntheticConfig(seed=3))
    at_mid, at_far_side = toy(market, fill_line=0.0), toy(market, fill_line=1.0)
    fills = at_far_side.fills
    assert (fills["bid"] > 0).all()
    half_spreads = ((fills["ask"] - fills["bid"]) / 2).sum()
    gap = at_mid.trades.iloc[0]["net_pnl"] - at_far_side.trades.iloc[0]["net_pnl"]
    assert gap == pytest.approx(100 * half_spreads)
    assert gap > 0


def test_quotes_after_a_fill_cannot_change_it():
    market = SyntheticMarket(SyntheticConfig(seed=3))
    quotes = market.quotes()
    cut = market.bars[3 * 78]                          # start of the fourth session, mid-trade
    later = quotes["timestamp"] >= cut
    spoiled = quotes.copy()
    spoiled.loc[later, "bid"] = quotes.loc[later, "ask"] * 3      # crossed and far away
    strategy = lambda: HoldOneCall("toy", market.days[1])
    clean = run(QuoteBook(quotes), strategy())
    dirty = run(QuoteBook(spoiled), strategy())
    pd.testing.assert_frame_equal(clean.fills.iloc[:1], dirty.fills.iloc[:1])
    before = lambda nav: nav[nav["timestamp"] < cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(before(clean.nav), before(dirty.nav))
    assert len(clean.fills) == 2 and len(dirty.fills) == 1
    assert dirty.trades.iloc[0]["status"] == "incomplete"


def test_nav_reconciles_to_cash_positions_and_trade_pnl():
    market = SyntheticMarket(SyntheticConfig(seed=5))
    quotes = market.quotes()
    result = toy(market, starting_cash=10_000.0)
    entry = result.fills.iloc[0]
    assert len(result.nav) == 10                       # one mark per session
    for _, mark in result.nav.iterrows():
        if mark["open_positions"] == 0:
            assert mark["nav_mid"] == pytest.approx(mark["cash"])
            continue
        quote = raw_quote(quotes, mark["timestamp"], entry)
        assert mark["cash"] == pytest.approx(10_000.0 + entry["cashflow"])
        assert mark["nav_mid"] == pytest.approx(mark["cash"] + 100 * (quote["bid"] + quote["ask"]) / 2)
        assert mark["nav_liquidation"] == pytest.approx(mark["cash"] + 100 * quote["bid"] - 1.00)
    assert list(result.nav["open_positions"]) == [0, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    net = result.trades["net_pnl"].sum()
    assert result.nav.iloc[-1]["nav_mid"] == pytest.approx(10_000.0 + net)
    assert result.fills["cashflow"].sum() == pytest.approx(net)
    assert result.ledger.realized == pytest.approx(net)


def test_a_market_that_stops_early_leaves_the_trade_incomplete():
    market = SyntheticMarket(SyntheticConfig(seed=3, sessions=6))
    result = toy(market)
    trade = result.trades.iloc[0]
    assert (trade["status"], trade["reason"]) == ("incomplete", "open_at_end_of_data")
    assert np.isnan(trade["net_pnl"]) and trade["entry_cash"] > 0
    assert summarise(result.trades)["coverage_pct"] == 0.0


def test_damaged_quotes_never_reach_a_fill():
    market = SyntheticMarket(SyntheticConfig(seed=3, bad_quote_rate=0.05))
    book = load_book(market)
    assert book.issues["crossed"] > 0 and book.issues["nonfinite"] > 0
    clean = SyntheticMarket(SyntheticConfig(seed=3))
    assert np.array_equal(market.spots, clean.spots)   # the damage does not move the price path
    result = run(book, HoldOneCall("toy", market.days[1]))
    fills = result.fills
    assert (fills["ask"] >= fills["bid"]).all() and fills[["bid", "ask"]].notna().all().all()
    assert ((fills["timestamp"] - fills["quote_time"]) <= pd.Timedelta(seconds=120)).all()


def test_fairly_priced_options_earn_nothing_at_the_mid_without_fees():
    """The known answer. A wrong sign, a look-ahead or a pricing slip would show here."""
    pnl, premium = [], []
    for seed in range(1, 61):
        result = toy(SyntheticMarket(SyntheticConfig(seed=seed)), fill_line=0.0, fees=FeeModel(0.0, 0.0))
        trade = result.trades.iloc[0]
        assert trade["status"] == "completed"
        pnl.append(trade["net_pnl"])
        premium.append(trade["entry_cash"])
    pnl = np.array(pnl)
    stderr = pnl.std(ddof=1) / np.sqrt(len(pnl))
    assert 150 < np.mean(premium) < 400                # an at-the-money call, about 2 to 3 dollars
    assert abs(pnl.mean()) < 3 * stderr
    assert stderr < 0.15 * np.mean(premium)            # the test has some power
