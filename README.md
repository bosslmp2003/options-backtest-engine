# options-backtest-engine

I backtest options strategies on NBBO quotes for my own trading. This repo is a small version of the engine I use. It shows how I handle quotes, fills, fees and reconciliation. The strategy and the market data are private, so neither is here.

Everything runs offline on a made-up market. There is no data file in the repo.

## What is in it

- `optbt/quotes.py` reads a table of NBBO quotes and decides which rows can be traded.
- `optbt/execution.py` fills orders at the bid and the ask.
- `optbt/ledger.py` keeps every fill as a cashflow and reconciles them to NAV.
- `optbt/engine.py` is the event loop.
- `optbt/report.py` prints coverage and returns.
- `optbt/sessions.py` knows the US option sessions from 2019 to 2026, half days included.
- `optbt/synthetic.py` generates a seeded option market.
- `optbt/toy_strategy.py` buys one at-the-money call and sells it five sessions later. It only drives the engine and has nothing to do with what I trade.

About 1,350 lines of code and 830 lines of tests.

## Quotes

A quote is used only if it is the latest row of that contract at that moment, in the same session, and at most two minutes old. The engine never reads a later row. A strategy gets a view pinned to the current bar, so it has no way to ask for the future.

Bad rows stay in the book and they count. If the latest row of a contract is crossed or has no price, the contract cannot be traded, even when the row before it was fine. Two rows that disagree for the same contract and time are never settled by row order.

I keep two levels apart. A defect means the row is no market at all, for example a crossed quote or a negative price. A screen means the row is a market I would not open a position on, with a mid under 5 cents or a spread above half the mid. Screens apply to entries only. A position I already hold is closed or marked on any row without a defect, because I cannot ignore a position once it became cheap.

## Fills and fees

Orders are on fixed contracts. A multi-leg order fills whole or not at all, each leg on its own quote. By default I buy at the ask and sell at the bid, one bar after the decision.

The fill line `s` moves the price between the mid (0) and the far side of the quote (1). The same run can be replayed at several values of `s`. I read the mid as an upper bound.

Fees are an amount per contract with a minimum per leg. The numbers in the repo are placeholders.

A long option with a zero bid is closed at zero with no fee. Leaving it open would remove the worst losers from the statistics.

## Ledger and reconciliation

Every fill is a cashflow. A position carries its cost at average cost, fees included, long or short. After each run the ledger checks that the cash moved equals the sum of the fill cashflows, and that it equals realized P&L minus the cost still open. NAV is cash plus open positions, once per session, at the mid and at liquidation.

A trade ends as completed, skipped, rejected or incomplete. An incomplete trade was opened and could not be closed before the data ended. It has no P&L. It is never closed at an invented price and never valued at zero. The report shows coverage next to every average.

## A check with a known answer

The synthetic options are priced at the same volatility the underlying moves with, on the same clock, so they are fair by construction. Buying one and selling it later should earn about nothing at the mid, and lose the spread and the fees at the bid and ask. If the engine said anything else, the engine would be wrong.

`python -m optbt demo` runs that check. It replays the toy strategy on independent markets at three fill lines, the mid, halfway and the bid and ask. The markets are the same in the three runs, so the columns differ by execution only.

Some markets are cut short on purpose and a share of the rows is damaged on purpose. The report then shows incomplete and rejected trades next to the completed ones.

I publish no result here, on real or synthetic data. The repo is about the method.

## What is tested

85 tests, all offline, in about 15 seconds.

- Hand-checked accounting with the arithmetic written in the comments, long and short, including a partial sale at average cost and a debit spread.
- Each quote rule, with a value exactly on each threshold.
- Later quotes cannot change an earlier fill. I spoil every row after a cut-off and compare the fills before it.
- NAV recomputed from the raw quotes for each session, and reconciled to the trade P&L.
- The known-answer check above, on 60 markets with no fees. The mean P&L at the mid has to be within three standard errors of zero.
- The demo test blocks network sockets and runs twice to check that both runs are identical.

## Limits

- No early exercise, assignment, dividends or expiry settlement. A position has to be closed before it expires.
- A fill assumes my size trades at the quote, with no queue and no market impact. Prices are not rounded to the tick.
- One underlying at a time, with no margin or buying power.
- In my full engine a held leg with a bad quote can be valued from the neighbouring strikes. Here the trade is incomplete.
- The synthetic market has no skew and no jumps. Its spread never reacts.

## Run it

Python 3.11.

```
pip install -r requirements.txt
python -m pytest
python -m optbt demo
python -m optbt demo --seeds 50 --out runs --name first
```

The full demo takes about a minute. With `--out` it writes the trades and the fills as CSV, plus a manifest with the code hashes. A run folder is never overwritten.

To use real quotes, write a loader that returns the table described in `optbt/loader.py`.

## How it was built

I built the engine with Duo, my own framework. Two models from different labs work on the same problem, one writes the code and the other reviews it, and I'm the one solving the conflicts.

https://github.com/bosslmp2003/Duo

## License

MIT
