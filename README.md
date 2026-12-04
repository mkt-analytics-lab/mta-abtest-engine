# Customer Journey & Multi-Touch Attribution Engine

[![CI](https://github.com/mkt-analytics-lab/mta-abtest-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mkt-analytics-lab/mta-abtest-engine/actions/workflows/ci.yml)

**Where do we lose customers? Which channels really drive purchases, beyond last click? Who should we re-engage tomorrow?**

This project answers those three questions for an online store, starting from raw
Google Analytics 4 (GA4) data and ending in a Looker Studio dashboard that a marketing
team can use every day. Behind the dashboard runs a complete data and machine-learning
system that extracts, cleans and prepares the data, trains and checks the models, and
keeps them healthy over time.

> Built on the public GA4 e-commerce sample (Google Merchandise Store, Nov 2020 – Jan 2021):
> about 4 million events, 360K sessions, 4,848 purchases and $362K in revenue.

## The dashboard

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/MTA_-_Journey_%26_propensity_%28GA4_sample%2C_Nov_2020_-_Jan_2021_page-0001.jpg">
        <img src="docs/MTA_-_Journey_%26_propensity_%28GA4_sample%2C_Nov_2020_-_Jan_2021_page-0001.jpg" alt="Journey page: KPIs, conversion funnel, funnel by entry channel and weekly conversion rate">
      </a>
      <p align="center"><b>Journey</b><br>Where do we lose people, and from which channel?</p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/MTA_-_Journey_%26_propensity_%28GA4_sample%2C_Nov_2020_-_Jan_2021_page-0002.jpg">
        <img src="docs/MTA_-_Journey_%26_propensity_%28GA4_sample%2C_Nov_2020_-_Jan_2021_page-0002.jpg" alt="Attribution page: channel credit from the journey model compared with GA4 last-click models">
      </a>
      <p align="center"><b>Attribution</b><br>Which channels really drive purchases, beyond last click?</p>
    </td>
  </tr>
</table>

<sub>Click an image to open it at full size.</sub>

What makes it a decision tool rather than a data dump:

- **One question per page.** Each page opens with the business question it answers and a
  short "how to read this" guide.
- **Built-in caution.** Channels with fewer than 1,000 sessions are flagged as unreliable,
  and known tracking problems are noted on the charts, so nobody draws conclusions from noise.
- **Side by side with GA4.** A *Compare with* switch puts the journey model next to the GA4
  attribution model the team already knows.
- **Numbers you can trust.** Every chart reads a tested, version-controlled table. There are
  no hidden formulas typed into Looker Studio.

## What the data says

Findings from the GA4 sample, taken from the dashboard and the models:

1. **The biggest leak is right at the start.** Nearly 4 in 5 sessions leave without viewing
   a single product. Of those who do view one, only about 1 in 4 add something to the cart.
2. **Checkout has friction.** 56% of sessions that start checkout don't finish. Shoppers who
   left at checkout were also *less* likely to come back and buy within 14 days than those who
   left at the cart (4.4% vs 6.2%, a statistically significant gap). That points to surprises
   at the last step: final price, shipping costs or payment options.
3. **Referral brings buyers, not just visitors.** It converts at 2.97% and earns $2.32 per
   session, about twice as much as Organic Search ($1.14).
4. **Last click hides more than a third of the story.** 36.7% of the credit for purchases
   belongs to visits that happened *before* the buying session, and a last-click report gives
   them nothing. Channels also play different roles: Affiliates mostly open journeys (71% of
   their credit comes from assisting), while Email mostly closes them (81% from the final
   session). Both are small channels in this sample, but this is exactly the pattern last
   click can't show.
5. **Direct is undervalued by GA4's last-click model.** The journey model gives Direct 8.6% of
   the credit, more than double GA4's *Paid and organic last click* (4.0%), which skips Direct
   visits whenever another channel is present. Referral moves the other way (40.2% vs 47.6%).
6. **Seasonality is strong.** Weekly conversion peaked near 2% in early December and fell to
   0.56% in the first week of January. The models are deliberately tested on that harder
   post-holiday month.
7. **Tracking quality matters.** About a quarter of sessions arrive without any traffic source
   ("Unknown") and almost never convert: a tracking gap, not a real channel. The monitoring
   also caught a tracking change on January 21–22, when Direct traffic fell 15x overnight.

> **A note on honesty.** Attribution shows which steps are *associated* with purchases; it is
> not proof of cause and effect. Big budget moves should be validated with experiments, which
> is what the A/B testing module on the [roadmap](#roadmap) is for.

## How it works, in plain language

The project uses two models with different jobs: one **explains the past** (which steps of
the journey lead to a purchase), the other **acts on the future** (which visitors are worth
contacting again).

### 1. Journey model: who deserves credit for a purchase?

Every customer journey becomes a path of steps. Each step combines the **channel** of a visit
with **how far into the funnel** that visit went: browsing, product page, cart or checkout.
For example: *Organic Search, product page* → *Referral, cart* → *Email, purchase*.

The model, a *Markov chain* (a standard, transparent method for journey attribution), learns
how likely people are to move from each step to the next. Then, for every channel, it asks one
simple question:

> **"How many purchases would we lose if this channel disappeared from the journeys?"**

Credit is shared in proportion to the answer (the *removal effect*). It is calculated on
193,490 customer journeys and also tells, for each channel, how much of its value comes from
**opening** journeys versus **closing** them.

**Why not just use GA4?** GA4's default *Data-driven* model is proprietary: you can't see how
it works or reproduce it. This model is transparent and reproducible, and it sits right next to
GA4's models in the dashboard, so the team can see where they agree and where they don't.
GA4's last-click models are recalculated from the raw events, because the public sample has no
GA4 property behind it. Official GA4 figures, including Data-driven, can be plugged into the
same table later.

### 2. Purchase propensity model: who should we re-engage?

Every day, each session that ended **without** a purchase gets a score: how likely that person
is to buy within the next 14 days. Sessions are ranked into ten groups, and the top 10% becomes
a ready-made audience for retargeting, email or a well-timed offer.

The model (*gradient boosting*, a machine-learning method well suited to this kind of data)
looks at behaviour so far: how many visits, through which channels, how deep into the funnel
and how recently. A new version only goes live if it beats a simple rule of thumb ("people who
reached the cart are more likely to buy") by a margin that holds up statistically.

The same model is also available through an API, for real-time uses such as a website deciding
whether to show an incentive to a visitor.

## More than a dashboard: the system behind it

Most marketing dashboards connect a BI tool straight to a data source. Here, the dashboard is
only the visible end of a full system, built the way it would be in a real company:

```mermaid
flowchart TD
    GA4["GA4 raw events<br/>(BigQuery export)"] --> PREP["Clean & prepare<br/>sessions and journeys (dbt)"]
    PREP --> ATTR["Journey model<br/>who gets the credit"]
    PREP --> PROP["Propensity model<br/>quality gate + human approval"]
    PROP --> SCORE["Daily scoring<br/>re-engagement audience"]
    PROP --> API["Real-time API<br/>(Docker)"]
    SCORE --> MON["Daily health check<br/>data, scores, accuracy"]
    MON -. "retrain or check tracking" .-> PROP
    PREP --> VIEWS["Report-ready tables (BigQuery)"]
    ATTR --> VIEWS
    SCORE --> VIEWS
    MON --> VIEWS
    VIEWS --> DASH["Looker Studio dashboard"]
```

- **Automated data pipeline.** Raw GA4 events (nested, one table per day) are extracted,
  cleaned and reshaped into sessions, customer journeys and report-ready tables inside
  BigQuery. Business rules, such as how traffic sources map to channels, live in one editable
  file, so a single change updates every chart and model consistently.
- **One source, many consumers.** The same prepared data feeds the dashboard, model training,
  the daily scoring, the real-time API and the monitoring. Everyone works from the same numbers.
- **Checked at every step.** Data is validated before it reaches a model; for example, nothing
  that happened after a purchase can leak into the journey that led to it. 130 automated tests
  run on every change.
- **Models with a lifecycle, not a one-off notebook.** Every training run is recorded. A new
  version must beat the current one *and* pass common-sense checks (a shopper who reached the
  cart can't score lower than one who only browsed). A person approves each release with a
  written reason, and any previous version can be restored with one command.
- **Maintained over time.** A daily health check watches for changes in the incoming data, in
  the scores and, once real outcomes are known 14 days later, in the model's accuracy. It then
  recommends an action: nothing, **retrain**, or **check tracking**.
- **Smart enough not to learn from broken data.** The health check caught the tracking change
  of January 21–22 in this data. It now tells a tracking problem apart from a stale model: in
  a case like that it advises checking the tracking, *not* retraining, so the model never
  learns the error.
- **Runs on a schedule.** Scoring runs every morning and retraining every Monday, with
  automatic retries for temporary errors.
- **Cost under control.** Three independent spending guards on BigQuery cap the cost, and the
  whole pipeline runs within Google Cloud's free tier.
- **Every decision documented.** 23 short [decision records](docs/adr/) explain why each choice
  was made, which options were considered and what the trade-offs were.

### Who uses what

| Who | What they get | Where |
|---|---|---|
| Marketing team | Funnel, attribution vs GA4, re-engagement audience | Looker Studio dashboard |
| Website / CRM | A purchase-likelihood score for a visitor, on demand | REST API |
| Data / MLOps team | Model versions, evaluation and drift reports, health alerts | MLflow, Evidently, BigQuery |

## Tech stack

| Area | Tools |
|---|---|
| Data source and warehouse | GA4 BigQuery export, Google BigQuery |
| Data transformation | dbt (tested, version-controlled SQL) |
| Dashboard | Looker Studio |
| Machine learning | Python, scikit-learn, Optuna |
| Model tracking and registry | MLflow |
| Orchestration | Prefect |
| Monitoring | Evidently + custom checks |
| Serving | FastAPI, Docker |
| Quality | pytest, pandera, Ruff, GitHub Actions, Dependabot |

## Roadmap

- **Official GA4 figures**, including Data-driven attribution, loaded through the GA4 Data
  API and compared with the recalculated models as a reconciliation check.
- **A/B testing module:** *Target CPA* vs *Target ROAS* bidding, to validate attribution
  insights with experiments (the "A/B test" in the repository name).
- **Marketing Mix Model**, the next project in this portfolio: budget allocation across
  channels, cross-checked against this attribution model.

## For technical readers

- [Architecture decision records](docs/adr/): the why behind every design choice
- [Looker Studio build guide](docs/looker_dashboard.md): each chart and the table behind it
- [Learning log](docs/learning_log.md): concepts per increment and how to verify them
- [MLOps blueprint](docs/mlops_blueprint.md): the engineering standard this project follows

<details>
<summary><b>Run it yourself</b>: quickstart, pipeline commands, API and project structure</summary>

### Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), git, a Google Cloud project with
BigQuery (see `docs/adr/0003` and `0004`) and Docker (optional).

```bash
uv sync                          # create .venv with all dependency groups
uv run pre-commit install        # quality checks on every commit
cp .env.example .env             # set APP_GCP_PROJECT_ID
gcloud auth application-default login
uv run poe check                 # lint + tests + dbt parse (same as CI)
```

Run `uv run poe` to list every task.

### Pipeline

| Step | Command | Output |
|---|---|---|
| ELT on BigQuery | `uv run poe dbt-build` | `mta_staging`, `mta_intermediate`, `mta_marts`, `mta_reporting` |
| Extract marts | `uv run poe extract` | `data/raw/*.parquet` (validated) |
| Propensity models | `uv run poe propensity` | MLflow runs, gate, `challenger` in the registry |
| Tuning (optional) | `uv run poe tune` | Optuna study, `gbm_tuned` gated vs `gbm` |
| Promote | `uv run poe promote --reason "..."` | `champion` alias with audit tags |
| Attribution | `uv run poe attribution` | Markov + baselines, `reports/attribution_*.csv` |
| Batch scoring | `uv run poe score --start D1 --end D2` | `mta_results.propensity_scores` |
| Publish attribution | `uv run poe publish-attribution` | `mta_results.attribution_*` |
| Monitoring | `uv run poe monitor --start D1 --end D2` | `mta_results.monitoring_daily`, `reports/monitoring/*.html` |
| Orchestration | `uv run poe flow daily --date D` / `poe flow-serve` | Prefect runs (daily + weekly) |

Inspect experiments and the registry: `uv run poe mlflow-ui` -> http://localhost:5000.

### Serving

```bash
uv run poe export-champion   # registry champion -> models/
uv run poe docker-build      # image mta-abtest-engine:model-v<N>
uv run poe docker-run        # http://localhost:8000/docs
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
  -d '{"sessions": [{"session_start_ts": "2021-01-10T18:30:00Z",
                     "channel_group": "Referral", "funnel_stage": "cart"}]}'
```

### Project structure

```
├── configs/              # versioned pipeline parameters (validated with Pydantic)
├── data/                 # raw / interim / processed (git-ignored)
├── dbt/                  # ELT on BigQuery: staging -> intermediate -> marts -> reporting
├── docs/
│   ├── adr/              # Architecture Decision Records
│   ├── learning_log.md   # concepts per increment and how to verify them
│   ├── looker_dashboard.md
│   └── mlops_blueprint.md
├── models/               # exported serving model (git-ignored, baked into the image)
├── notebooks/            # exploration only; reusable logic goes to src/
├── reports/              # metrics and reports (git-ignored)
├── src/mta_abtest_engine/
│   ├── config.py         # settings (env) + project config (YAML)
│   ├── data/             # mart extraction + data contracts
│   ├── features/         # journeys, labels, split, scoring features (train = serve)
│   ├── training/         # baselines, models, tuning, registry
│   ├── evaluation/       # metrics, bootstrap, gate, behavioural checks
│   ├── attribution/      # Markov journey model + heuristic baselines
│   ├── serving/          # batch scoring, BigQuery publishing, FastAPI app
│   ├── monitoring/       # Evidently drift, PSI, calibration checks
│   └── pipelines/        # propensity, attribution and Prefect flows
└── tests/
    ├── unit/             # pure functions, config, parity
    ├── data/             # data contracts of the journey marts
    ├── model/            # behavioural tests (MFT / INV / DIR)
    └── integration/      # pipelines, registry, API, flows
```

### Maintenance

Dependabot opens monthly PRs for Python packages, GitHub Actions and Docker base images;
CI validates them before merging. Update pre-commit hooks with `uv run pre-commit autoupdate`.
The project was scaffolded from
[mlops-project-template](https://github.com/damfello/mlops-project-template); pull template
updates with `uvx copier update --trust`, review the diff and run `uv run poe check`.

</details>

## About

Built by Duvan Fruto as part of a marketing analytics portfolio. Released under the
[MIT License](LICENSE).
