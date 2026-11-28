"""Classic heuristics and the GA4 last-click rules recomputed from events."""

import pandas as pd
import pytest

from mta_abtest_engine.attribution.heuristics import heuristic_credits, is_google_paid

JOURNEYS = pd.DataFrame(
    {
        "channels": [
            ["Paid Search", "Referral", "Direct"],
            ["Direct"],
            ["Email", "Organic Search"],
            ["Referral"],
            ["Paid Search", "Organic Search"],
        ],
        "google_paid": [
            [True, False, False],
            [False],
            [False, False],
            [False],
            [False, False],  # Paid Search from another engine (e.g. bing / cpc)
        ],
        "converted": [True, True, True, False, True],
        "revenue_usd": [100.0, 20.0, 50.0, 0.0, 10.0],
    }
)


def _credit(rule: str) -> dict[str, float]:
    table = heuristic_credits(JOURNEYS, rule)
    return dict(zip(table["channel"], table["conversions_credit"], strict=True))


def test_first_touch():
    assert _credit("first_touch") == {"Paid Search": 2, "Direct": 1, "Email": 1}


def test_last_touch():
    assert _credit("last_touch") == {"Direct": 2, "Organic Search": 2}


def test_paid_organic_last_click_skips_direct_unless_direct_only():
    assert _credit("paid_organic_last_click") == {
        "Referral": 1,
        "Direct": 1,
        "Organic Search": 2,
    }


def test_google_paid_last_click_prefers_google_ads_then_falls_back():
    # journey 1 has a Google Ads click; the others fall back to paid and organic
    assert _credit("google_paid_last_click") == {
        "Paid Search": 1,
        "Direct": 1,
        "Organic Search": 2,
    }


def test_google_paid_rule_needs_the_flags():
    with pytest.raises(ValueError, match="google_paid"):
        heuristic_credits(
            JOURNEYS.drop(columns="google_paid"), "google_paid_last_click"
        )


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError, match="unknown rule"):
        heuristic_credits(JOURNEYS, "linear")


def test_revenue_follows_the_credited_channel():
    table = heuristic_credits(JOURNEYS, "paid_organic_last_click").set_index("channel")
    assert table.loc["Referral", "revenue_credit"] == 100.0


def test_google_paid_needs_google_source_and_cpc_medium():
    source = pd.Series(["google", "Google", "bing", None, "google"])
    medium = pd.Series(["cpc", "CPC", "cpc", "cpc", "organic"])
    assert is_google_paid(source, medium).tolist() == [True, True, False, False, False]
