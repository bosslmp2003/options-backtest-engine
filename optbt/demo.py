"""The demo: the toy strategy over many independent synthetic markets.

Each seed is its own market with one trade. The same markets are replayed at
three fill lines, so the columns of the report differ only by execution.
Every twenty-fifth market stops early on purpose, to show a trade that cannot
be closed and how the report counts it.
"""
import pandas as pd

from .engine import EngineConfig, run
from .loader import load_book
from .manifest import build_manifest, new_run_dir
from .report import summarise, table, write_json
from .synthetic import SyntheticConfig, SyntheticMarket
from .toy_strategy import HoldOneCall

FILL_LINES = (0.0, 0.5, 1.0)
LABELS = {0.0: "mid", 0.5: "halfway", 1.0: "bid/ask"}


def run_demo(seeds: int = 300, bad_quote_rate: float = 0.01) -> dict:
    trades = {line: [] for line in FILL_LINES}
    fills = {line: [] for line in FILL_LINES}
    for seed in range(1, seeds + 1):
        sessions = 6 if seed % 25 == 0 else 10
        market = SyntheticMarket(SyntheticConfig(seed=seed, sessions=sessions, bad_quote_rate=bad_quote_rate))
        book = load_book(market)
        for line in FILL_LINES:
            strategy = HoldOneCall(trade_id=f"seed-{seed:04d}", entry_day=market.days[1])
            result = run(book, strategy, EngineConfig(fill_line=line))
            trades[line].append(result.trades)
            fills[line].append(result.fills)
    trades = {line: pd.concat(rows, ignore_index=True) for line, rows in trades.items()}
    fills = {line: pd.concat(rows, ignore_index=True) for line, rows in fills.items()}
    summaries = {LABELS[line]: summarise(trades[line]) for line in FILL_LINES}
    settings = {"seeds": seeds, "bad_quote_rate": bad_quote_rate, "fill_lines": list(FILL_LINES)}
    return {"trades": trades, "fills": fills, "summaries": summaries, "settings": settings}


def write_demo(outcome: dict, root, name: str):
    folder = new_run_dir(root, name)
    write_json(folder / "manifest.json", build_manifest(outcome["settings"]))
    write_json(folder / "summary.json", outcome["summaries"])
    for line in FILL_LINES:
        tag = LABELS[line].replace("/", "_")
        outcome["trades"][line].to_csv(folder / f"trades_{tag}.csv", index=False, lineterminator="\n")
        outcome["fills"][line].to_csv(folder / f"fills_{tag}.csv", index=False, lineterminator="\n")
    return folder


def main(seeds: int = 300, out=None, name: str = "demo") -> str:
    outcome = run_demo(seeds)
    text = table(outcome["summaries"])
    print(f"Toy strategy on {seeds} synthetic markets, one trade each, by fill line\n")
    print(text)
    if out:
        print(f"\nWritten to {write_demo(outcome, out, name)}")
    return text
