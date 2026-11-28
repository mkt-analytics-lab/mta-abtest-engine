"""Rule-based channel attribution: classic baselines and GA4-aligned rules.

Classic heuristics (not GA4 models since 2023):
- first_touch: all credit to the first touchpoint's channel.
- last_touch: all credit to the last touchpoint's channel.

GA4 rules recomputed from the raw events (ADR 0023). They mirror the last-click
models GA4 still offers; the official GA4 numbers come from the GA4 adapter:
- paid_organic_last_click: GA4 "Paid and organic last click". Direct is ignored
  unless the journey is Direct only.
- google_paid_last_click: GA4 "Google paid channels last click". Credit goes to
  the last Google Ads click (google / cpc); journeys without one fall back to
  paid_organic_last_click.
"""

from __future__ import annotations

import pandas as pd

DIRECT = "Direct"
RULES = (
    "first_touch",
    "last_touch",
    "paid_organic_last_click",
    "google_paid_last_click",
)


def is_google_paid(source: pd.Series, medium: pd.Series) -> pd.Series:
    """Google Ads click: source google and medium cpc (GA4 default for Ads)."""
    return source.fillna("").str.lower().eq("google") & medium.str.lower().eq("cpc")


def _last_non_direct(channels: list[str]) -> str:
    non_direct = [c for c in channels if c != DIRECT]
    return non_direct[-1] if non_direct else DIRECT


def _pick(channels: list[str], google_paid: list[bool] | None, rule: str) -> str:
    if rule == "first_touch":
        return channels[0]
    if rule == "last_touch":
        return channels[-1]
    if rule == "google_paid_last_click":
        if google_paid is None:
            raise ValueError("google_paid_last_click needs a 'google_paid' column")
        paid = [c for c, g in zip(channels, google_paid, strict=True) if g]
        if paid:
            return paid[-1]
    return _last_non_direct(channels)


def heuristic_credits(journeys: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Channel credit for converted journeys.

    Columns: channels (list), converted, revenue_usd and, for
    google_paid_last_click, google_paid (list of bool aligned with channels).
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    converted = journeys[journeys["converted"]]
    flags = (
        converted["google_paid"]
        if "google_paid" in converted
        else pd.Series([None] * len(converted), index=converted.index)
    )
    winners = [
        _pick(c, g, rule) for c, g in zip(converted["channels"], flags, strict=True)
    ]
    return (
        pd.DataFrame(
            {"channel": winners, "revenue_usd": converted["revenue_usd"].to_numpy()}
        )
        .groupby("channel", as_index=False)
        .agg(
            conversions_credit=("revenue_usd", "size"),
            revenue_credit=("revenue_usd", "sum"),
        )
        .assign(model=rule)
    )
