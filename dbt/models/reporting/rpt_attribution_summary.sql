-- Scale and period of the attribution analysis (attribution page scorecards and
-- header): one row, replaced on every `poe attribution` + `poe publish-attribution`.
select
    journeys,
    conversions,
    revenue_usd,
    markov_conversion_probability,
    horizon_days,
    cast(first_journey_start as date) as first_journey_start,
    cast(last_journey_start as date) as last_journey_start,
    computed_at
from {{ source('results', 'attribution_summary') }}
