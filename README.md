# AR Scout

A personal project that applies Kalman filtering to music streaming and social-media data. It tracks
small artists' Spotify listeners and TikTok/Instagram activity each week, separates trend from noise,
ranks artists with a transparent score, and tests whether social activity leads streaming growth.

## How it works

1. **Discover** small, early-career artists through the Chartmetric API.
2. **Ingest** weekly Spotify, TikTok and Instagram stats, plus release and editorial-playlist weeks.
3. **Filter** each artist with Kalman filters on log values, so growth reads as a percentage:
   one for social growth, one for listeners (damped growth, with launch jumps handled separately).
4. **Score** momentum, social effort, engagement consistency and genre fit, then tag artists by rank
   and flag weeks that surprise the filter (e.g. organic breakouts).

## Results

Each artist's weeks were split in time order: 70% to tune, 20% to choose the model, 10% to test once.
Median one-week-ahead prediction miss (lower is better):

| Model | Train | Validation | Test |
|---|---|---|---|
| Repeat last week | 4.83% | 4.45% | 4.05% |
| Last week + last change | 5.28% | 4.19% | 4.28% |
| Kalman, growth + acceleration | 6.88% | 5.87% | – |
| Kalman, constant growth | 5.23% | 4.30% | – |
| **Kalman, damped growth (used)** | **4.37%** | **3.66%** | **3.07%** |

- The damped model beats both simple baselines on every slice and raised no false "suspicious" flags.
- Social activity did not measurably predict listener growth in this data: adding it does not improve
  the fit (log-likelihood 1316.8 with it, 1318.9 without). The likely reasons are about a year of social
  history and follower/like counts being weak stand-ins for effort.
- Caveats: the test slice is small (187 weeks), and the jump rule was designed with all data visible.

Reproduce (no API calls; needs a database with history): `python -m kalman.benchmark --final`

## Limitations. 

The listener filter's noise settings were tuned to minimize one-week-ahead prediction error, so it puts most of its weight on each new reading and the estimated level closely follows observed listeners. Growth carries little from week to week (φ ≈ 0.5, the edge of its search range), which means V reflects recent change rather than a lasting trend, and the model detects breakouts as they happen rather than predicting them. This is partly due to insufficient social media data available through the Chartmetric API.

Editorial and release weeks are discounted only by making those readings less trusted, which isn't enough to separate playlist-driven listeners from organic growth, especially since Chartmetric's monthly listeners are a rolling 28-day count that already smooths and prolongs playlist effects. Next steps are to model the playlist boost as its own state, fix growth persistence instead of tuning it purely for short-term prediction, and backtest whether higher scores lead to more growth in the following months.

## Setup

The data comes from the paid Chartmetric API; you need your own key. The database is not included.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add your CHARTMETRIC_REFRESH_KEY
alembic upgrade head
```

## Usage

```bash
python -m ingestion.seed_artists                    # discover artists
python -m ingestion.chartmetric_pull --backfill-since 2025-12-01 --dry-run   # estimate API cost
python -m ingestion.chartmetric_pull --backfill-since 2025-12-01             # load history
python -m kalman.filter --backfill                  # run the filters
python -m features.scores                           # score and tag artists
python -m scheduler.cron                            # run the weekly pipeline on a schedule
uvicorn api.main:app --reload                       # watchlist API
```

## Project structure

```
config.py    all settings
ingestion/   Chartmetric client, discovery, weekly pull and backfill
kalman/      Kalman filters, tuning and benchmark
features/    scoring, tags and anomaly flags
db/          database models (migrations in alembic/)
api/         FastAPI endpoints
scheduler/   weekly jobs
reports/     local HTML report
```

## Roadmap

- Model the playlist boost as its own state
- Backtest the score: did higher-scored artists grow more in the following months?
- Post-level social data (views per post, posting frequency) to test social → streams properly.
