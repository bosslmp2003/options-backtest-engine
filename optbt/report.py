"""A small report: coverage first, then returns.

Every average is shown next to the number of trades behind it and the number
left out, because a mean over the trades that happened to complete says little
when many did not. Only completed trades have a return.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

STATUSES = ("completed", "skipped", "rejected", "incomplete")


def _numbers(trades: pd.DataFrame) -> pd.DataFrame:
    required = {"trade_id", "status", "entry_cash", "net_pnl", "roi_pct"}
    if not required.issubset(trades.columns):
        raise ValueError(f"Missing trade columns: {sorted(required - set(trades.columns))}")
    trades = trades.copy()
    for column in ("entry_cash", "net_pnl", "roi_pct"):
        trades[column] = pd.to_numeric(trades[column], errors="coerce")
    return trades


def validate(trades: pd.DataFrame) -> None:
    """Raise unless the trade table is consistent with itself."""
    trades = _numbers(trades)
    if trades["trade_id"].duplicated().any():
        raise ValueError("One row per trade id is required")
    if not trades["status"].isin(STATUSES).all():
        raise ValueError("Unknown trade status")
    done = trades["status"] == "completed"
    if trades.loc[~done, ["net_pnl", "roi_pct"]].notna().any().any():
        raise ValueError("Only a completed trade may report a P&L or a return")
    if not np.isfinite(trades.loc[done, ["net_pnl", "entry_cash"]].to_numpy(dtype=float)).all():
        raise ValueError("A completed trade needs a finite P&L and entry cash")
    debit = trades[done & (trades["entry_cash"] > 0)]
    if not np.allclose(debit["roi_pct"], 100.0 * debit["net_pnl"] / debit["entry_cash"], atol=1e-7, rtol=1e-7):
        raise ValueError("A return does not reconcile to its P&L and entry cash")


def summarise(trades: pd.DataFrame) -> dict:
    validate(trades)
    trades = _numbers(trades)
    done = trades[trades["status"] == "completed"]
    roi, pnl = done["roi_pct"].dropna(), done["net_pnl"]
    capital = done["entry_cash"].sum()
    count = len(done)
    summary = {"attempted": len(trades)}
    summary.update({status: int((trades["status"] == status).sum()) for status in STATUSES})
    summary.update({
        "coverage_pct": 100.0 * count / len(trades) if len(trades) else np.nan,
        "roi_mean_pct": roi.mean(), "roi_std_pct": roi.std(ddof=1), "roi_median_pct": roi.median(),
        "roi_min_pct": roi.min(), "roi_max_pct": roi.max(),
        "win_pct": 100.0 * (pnl > 0).mean() if count else np.nan,
        "pnl_total": pnl.sum() if count else np.nan,
        "pnl_mean": pnl.mean(),
        "pnl_stderr": pnl.std(ddof=1) / np.sqrt(count) if count > 1 else np.nan,
        "entry_cash_total": capital if count else np.nan,
        "capital_weighted_roi_pct": 100.0 * pnl.sum() / capital if capital > 0 else np.nan,
        "incomplete_entry_cash": trades.loc[trades["status"] == "incomplete", "entry_cash"].sum(),
    })
    return summary


ROWS = [
    ("attempted", "attempted", "{:.0f}"), ("completed", "completed", "{:.0f}"),
    ("skipped", "skipped", "{:.0f}"), ("rejected", "rejected", "{:.0f}"),
    ("incomplete", "incomplete", "{:.0f}"), ("coverage %", "coverage_pct", "{:.1f}"),
    ("mean P&L $", "pnl_mean", "{:.2f}"), ("std error $", "pnl_stderr", "{:.2f}"),
    ("total P&L $", "pnl_total", "{:.2f}"), ("win %", "win_pct", "{:.1f}"),
    ("ROI mean %", "roi_mean_pct", "{:.2f}"), ("ROI std %", "roi_std_pct", "{:.2f}"),
    ("ROI median %", "roi_median_pct", "{:.2f}"), ("ROI min %", "roi_min_pct", "{:.2f}"),
    ("ROI max %", "roi_max_pct", "{:.2f}"),
    ("ROI on capital %", "capital_weighted_roi_pct", "{:.2f}"),
]


def table(summaries: dict[str, dict]) -> str:
    """Text table with one column per labelled summary."""
    width = max(12, *(len(label) for label in summaries)) + 2
    lines = ["".ljust(18) + "".join(label.rjust(width) for label in summaries)]
    for title, key, form in ROWS:
        cells = []
        for summary in summaries.values():
            value = summary[key]
            cells.append(("n/a" if value is None or not np.isfinite(value) else form.format(value)).rjust(width))
        lines.append(title.ljust(18) + "".join(cells))
    return "\n".join(lines)


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (str, int)):
        return value
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def write_json(path, data) -> None:
    Path(path).write_text(json.dumps(clean_json(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
