-- Channel credit per attribution model with its share of the model total, a
-- readable label and source, plus the difference vs last click (attribution page).
-- Last-click baseline: the official GA4 "Paid and organic last click" when the GA4
-- adapter has loaded it, else our recomputed version of the same rule (ADR 0023).
with credit as (
    select
        model,
        channel,
        conversions_credit,
        revenue_credit,
        safe_divide(
            conversions_credit, sum(conversions_credit) over (partition by model)
        ) as conversions_share
    from {{ source('results', 'attribution_channels') }}
),

baseline_model as (
    select
        if(
            countif(model = 'ga4_paid_organic_last_click') > 0,
            'ga4_paid_organic_last_click',
            'paid_organic_last_click'
        ) as model
    from credit
),

baseline as (
    select
        credit.channel,
        credit.conversions_credit as baseline_conversions_credit,
        credit.conversions_share as baseline_conversions_share
    from credit
    inner join baseline_model using (model)
)

select
    credit.*,
    case credit.model
        when 'markov' then 'Journey model (Markov)'
        when 'ga4_dda' then 'GA4 Data-driven'
        when 'ga4_paid_organic_last_click' then 'GA4 Paid and organic last click'
        when 'ga4_google_paid_last_click' then 'GA4 Google paid channels last click'
        when 'paid_organic_last_click'
            then 'Paid and organic last click (recomputed)'
        when 'google_paid_last_click'
            then 'Google paid channels last click (recomputed)'
        when 'first_touch' then 'First touch (heuristic)'
        when 'last_touch' then 'Last touch (heuristic)'
        else credit.model
    end as model_label,
    case
        when credit.model = 'markov' then 'ours'
        when starts_with(credit.model, 'ga4_') then 'ga4_official'
        when credit.model in ('first_touch', 'last_touch') then 'heuristic'
        else 'ga4_recomputed'
    end as model_source,
    credit.conversions_credit - coalesce(baseline.baseline_conversions_credit, 0)
        as diff_vs_last_click,
    credit.conversions_share - coalesce(baseline.baseline_conversions_share, 0)
        as share_diff_vs_last_click
from credit
left join baseline on credit.channel = baseline.channel
