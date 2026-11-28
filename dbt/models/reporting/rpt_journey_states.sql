-- Markov states split into channel and stage, with their role (attribution page):
-- closing = the converting session, assist = earlier steps of the journey.
-- role_share = state credit / channel credit, so summing it by role gives the
-- share of each channel's credit earned assisting vs closing (labels in Looker).
-- State credits are not comparable with channel credits in rpt_channel_credit
-- (removal effects are not additive), hence shares, not absolute values.
with states as (
    select
        state,
        split(state, ':')[safe_offset(0)] as channel,
        split(state, ':')[safe_offset(1)] as stage,
        role,
        visits,
        removal_effect,
        conversions_credit
    from {{ source('results', 'attribution_states') }}
)

select
    *,
    safe_divide(
        conversions_credit, sum(conversions_credit) over (partition by channel)
    ) as role_share
from states
