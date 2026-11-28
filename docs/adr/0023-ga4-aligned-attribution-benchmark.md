# 0023. GA4-aligned attribution benchmark

- **Status:** Accepted
- **Date:** 2026-11-28
- **Updates:** 0002 (pluggable GA4 benchmark), 0016 (baselines)

## Context
The value of the attribution page is comparing our journey model with what the
marketing team already uses: GA4. Since 2023 GA4 offers only three models:
**Data-driven** (default), **Paid and organic last click** and **Google paid
channels last click**; first click, linear, time decay and position-based were
removed. Our baselines (first / last touch, `ga4_last_click_proxy`) did not match
those names, and the dataset (public GA4 sample) has no GA4 property behind it.

## Options considered
1. Keep the classic heuristics as the comparison.
2. Recompute the GA4 rules that are reproducible from the BigQuery export and load
   the official GA4 numbers through an adapter when a property is available.
3. Try to replicate GA4 Data-driven ourselves.

## Decision
Option 2.
- **Recomputed from events** (`attribution/heuristics.py`):
  `paid_organic_last_click` (Direct ignored unless Direct only; was
  `ga4_last_click_proxy`) and `google_paid_last_click` (last google / cpc click,
  fallback to paid and organic last click).
- **Official GA4** rows will use the `ga4_` prefix (`ga4_dda`,
  `ga4_paid_organic_last_click`, `ga4_google_paid_last_click`) and are loaded by a
  GA4 Data API adapter (backlog; v1alpha conversion reports with
  `conversionSpec.attributionModel` = `DATA_DRIVEN` / `LAST_CLICK`). Same contract
  (`ChannelCreditSchema`), same table, no dashboard change.
- Data-driven is **not replicated**: it is proprietary and uses data absent from the
  export. Markov is presented as its transparent counterpart.
- `rpt_channel_credit` adds `model_label`, `model_source` (ours / ga4_official /
  ga4_recomputed / heuristic) and the difference vs last click, using the official
  GA4 row when present, else the recomputed one. First / last touch stay in the
  table as classic heuristics, not in the GA4 comparison.
- The dashboard compares **shares** of credit, not absolute conversions.

## Consequences
- Recomputed and official numbers will differ: consent-mode modelling, Google
  signals (cross-device), lookback windows (30 / 90 days vs our 14-day journey),
  channel grouping and key-event definition. With both available, official vs
  recomputed last click becomes a **reconciliation check** of our data.
- The GA4 BigQuery export is not retroactive: a new client needs weeks of export
  history for Markov, while the API returns past data immediately.
- "Google Ads" is detected as source `google` + medium `cpc` (GA4 default for
  auto-tagged Ads); other engines' cpc stay Paid Search but are not "Google paid".
- Old BigQuery rows with `ga4_last_click_proxy` disappear on the next
  `poe publish-attribution` (tables are replaced as a whole).
