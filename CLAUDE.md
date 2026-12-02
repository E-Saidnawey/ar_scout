# CLAUDE.md — AR Scout

Read this file at the start of every session. Do not delete or rename it.

---

## Project Goal

Personal project: apply Kalman filtering to music streaming and social-media data to estimate
artist momentum, and test whether social activity leads streaming growth.

**The question:**
> Is this artist's growth a real trend or noise, and does their social activity come before it?

The repo is public. Never commit artist-level data (names, numbers, charts), the database, API
responses or secrets. Results about individual artists belong only in `reports/output/` (gitignored).

---

## Hypothesis

Growth in an artist's social following and engagement leads growth in their streaming audience.
Two patterns would support it:
- **Social-first:** social growth before a meaningful streaming footprint exists.
- **Converting:** streaming growth that follows social growth by a few weeks (β > 0).

Current result: not detectable in this data (README → Findings).

---

## Genre Priorities

**Target:** folk, indie folk, indie pop, alternative, singer/songwriter, left-of-center country, americana, rock
(`TARGET_GENRE_IDS` = tags the sweep searches; `TARGET_GENRES` = names used for `genre_match_score`).

**Editorial playlists to watch:** `EDITORIAL_WATCH_PLAYLISTS` in `config.py`.

**Pop Rising = likely signed/managed → `signed_flag=True`, `status="signed"`.**
Fresh Finds / Lorem = unsigned target pool. Treat as signal, not proof.

---

## Discovery — Stage Gate

All thresholds live in `config.py`. Applied when an artist is seeded.

- Monthly listeners must be inside `DISCOVERY_SPOTIFY_MONTHLY_LISTENERS` (`[1_000, 100_000]`):
  below → `too_small`, above → `graduated`. A count of 0 means unknown and is not rejected.
- First release no older than `DISCOVERY_FIRST_RELEASE_DATE` (sent to the API filter).
- Major-label artists → `signed`.
- Candidates with no social activity (TikTok followers/posts, IG engagement) are skipped.
- **Weekly re-check** (`recheck_watchlist()`, end of every weekly pull, no API calls; pinned
  artists exempt): latest listeners above the ceiling → `graduated`; listeners no higher than
  `STALE_WEEKS` ago and no release since → `stale`.
- **Genre never removes an artist.** `genre_match_score` = share of the first 5 tags that equal a
  target genre or end with " <target>"; it only feeds the score (`W_GENRE`).
- At most `MAX_INSERTS_PER_GENRE` new artists per genre per sweep (API cost control).
- Manual adds: `python -m ingestion.seed_artists --add "<name or id>"`.

---

## Data Sources

**Chartmetric only.** No Spotify API. No Last.fm. No Kworb.

Discovery: `GET /artist/list/filter` (sweep), `GET /search` + `GET /artist/{id}` (manual add / label check).

A `weekly_metrics` row = the values of the last available day of that Monday–Sunday week (UTC). Only
completed weeks are written. The weekly pull backfills the last `WEEKLY_PULL_WEEKS` completed weeks; the
dry run is the same backfill with API calls counted instead of made, then rolled back.

Weekly data per artist (`ingestion/chartmetric_pull.py`):
- `/artist/{id}/stat/spotify` → sp_monthly_listeners, sp_followers, sp_popularity (primary Kalman observation)
- `/artist/{id}/social-audience-stats` (domain=tiktok|instagram, 42-day windows) → tt_*, ig_*
- `/artist/{id}/spotify/current/playlists` + `/spotify/past/playlists` → editorial_flag, Pop Rising,
  `artists.editorial_playlist_count` (current), `artists.editorial_first_date` (earliest placement)
- `/artist/{id}/albums` → release_flag

Flag rules (shared by weekly pull and backfill): an editorial playlist counts if it has
≥ `EDITORIAL_MIN_FOLLOWERS` followers or matches `EDITORIAL_WATCH_PLAYLISTS`; weeks follow
`EDITORIAL_FLAG_MODE` + `EDITORIAL_FLAG_WEEKS_AFTER`. Releases count only for the primary artist
and flag the release week + `RELEASE_FLAG_WEEKS_AFTER`.

---

## Architecture

### Kalman Filters (`kalman/filter.py`)

Everything is in log space, so growth is a percentage and big and small artists are comparable.
Both filters step through every Monday; a week without a reading is predict-only.

- **Social filters:** one `[level, growth]` filter per signal in `SOCIAL_SIGNALS` (TikTok and IG
  followers and likes per post). Follower signals share one `(q, R)`, likes another (`SOCIAL_NOISE`).
  Their growth estimates are averaged, weighted by certainty (1 / variance) → **G**, social growth
  per week. Signals an artist never had, or without a
  reading for `SOCIAL_STALE_WEEKS`, are left out; none left → G is None.
- **Listener filter:** state `[L, V, β]` = log listeners, growth, conversion. Growth is
  damped: each week V fades to `LISTENER_PHI × V` (chosen by benchmark, see README → Findings).
  Each week `β × G` (from `SOCIAL_LAG_WEEKS` ago, a fixed design assumption) is added to that week's
  level, so **β = the extra % listeners per 1% social growth**. No social data → β is None (unknown).
- In release or editorial weeks R is multiplied by `FLAG_R_MULTIPLIER`, so spikes are discounted.
- **Launch jumps:** a week that a rare jump (`JUMP_PROB`, `JUMP_SD`) explains better than normal noise
  restarts the filter at the new level with V = 0; β doesn't learn from it.
- `kalman_state` stores V, V_sd, G as % per week, plus β, beta_sd, `z = y/√S` (how surprising the
  week was for this artist) and both filters as JSON (`filter_state`) so the weekly update resumes.
- After changing a setting or backfilling old weeks: `python -m kalman.filter --backfill`.
  `--tune` fits the listener settings on the first `TRAIN_SHARE` of each artist's weeks (social noise
  uses all weeks); `python -m kalman.benchmark` compares models (README → Findings).
- Scores read `kalman_state`, never raw listener counts.

### Scoring

Scout score is a transparent weighted formula — no ML, no black box.

Each component is `value / cap`, clipped to 0–1; caps and weights (sum 1.0) are in `config.py`.
Missing social data counts as 0.
Artists need `MIN_SCORE_WEEKS` of listener history to be scored.

- **Momentum:** `V_hat / V_sd` (cap `MOMENTUM_CAP_Z`) — growth relative to its uncertainty.
- **Effort:** `G_hat` (cap `EFFORT_CAP_PCT`) — social growth, even if listeners are flat (social-first).
- **Conversion (experimental, `W_CONVERSION = 0`: shown, not scored):** `beta − beta_sd` (cap `CONVERSION_CAP`) — a cautious lower bound. Needs
  `BETA_MIN_SOCIAL_WEEKS` of social data, otherwise None (no data).
- **ECS (Engagement Consistency Score):** `mean(ig_engagement_rate) × (1 − cv)` over the last
  `ECS_WINDOW_WEEKS` (cap `ECS_CAP`). Post counts aren't available at scale.
- **Genre:** `genre_match_score`.
- **Action tags:** by rank among scored artists (`ESCALATE_SHARE`, then `MONITOR_SHARE`; FOLLOW_UP
  instead of MONITOR if the score fell); ORGANIC_BREAKOUT → ESCALATE, SUSPICIOUS → INVESTIGATE.
- **VPS:** share of the last `VPS_WINDOW_WEEKS` weeks with V_hat > 0.
- **Anomaly detection:** Rule-based from each artist's own z scores. Flags: ORGANIC_BREAKOUT, PLAYLIST_SPIKE, SUSPICIOUS, STRUCTURAL_SHIFT. No Isolation Forest.

---

## Repository Structure

```
ar_scout/
├── config.py                    ← every setting; secrets from .env
├── ingestion/
│   ├── _chartmetric_client.py   ← cm_get() (cached), token auth, parse_cm_id()
│   ├── seed_artists.py          ← seed_from_list_filter() sweep, seed_from_chartmetric_search() (--add)
│   └── chartmetric_pull.py      ← backfill_artist_history(): weekly pull, --backfill-since, --dry-run
├── kalman/benchmark.py          ← train/validation/test comparison of listener models
├── kalman/filter.py             ← ArtistFilter, run_kalman_backfill(), run_kalman_update(), tune_kalman()
├── features/
│   ├── social.py                ← compute_engagement_consistency() (ECS)
│   └── scores.py                ← run_score_pipeline(), build_feature_vector(), compute_scout_score(), VPS, anomaly flags
├── db/models.py                 ← SQLAlchemy models (the schema source of truth)
├── alembic/versions/            ← migrations matching models.py
├── api/                         ← FastAPI app (main.py) + endpoints (routes.py)
├── scheduler/cron.py            ← APScheduler weekly jobs
├── reports/charts.py            ← charts shared by the report and the playground
└── reports/build_report.py      ← private HTML report, written to reports/output/ (gitignored)
```

---

## Database Schema

Defined in `db/models.py` (created by `alembic upgrade head`).

- **artists** — artist_id (`cm:<id>`), name, chartmetric_id, genre_tags (JSON), record_label,
  signed_flag, genre_match_score, ig_handle, tiktok_handle,
  editorial_playlist_count, editorial_first_date, pinned, status (active|graduated|stale|signed),
  seed_source (list_filter|manual), created_at, last_updated
- **weekly_metrics** — (artist_id, week_date) unique; sp_monthly_listeners, sp_followers,
  sp_popularity, tt_followers, tt_avg_views_per_post, tt_avg_likes_per_post, ig_followers,
  ig_engagement_rate, ig_avg_views_per_post, ig_avg_likes_per_post, editorial_flag, release_flag
- **kalman_state** — (artist_id, week_date) unique; L_hat, V_hat, V_sd, G_hat, beta, beta_sd,
  residual, z, loglik, filter_state (JSON)
- **predictions** — (artist_id, run_date) unique; scout_score, score_delta_1w, momentum_score, effort_score,
  conversion_score, ecs_score, vps,
  anomaly_flag (ORGANIC_BREAKOUT|PLAYLIST_SPIKE|SUSPICIOUS|STRUCTURAL_SHIFT|NONE),
  action_tag (ESCALATE|MONITOR|FOLLOW_UP|PASS|INVESTIGATE)
- **analyst_notes** — artist_id, note_date, note_text, action_tag, author
- **api_response_cache** — cache_key, response_json, fetched_at, expires_at (also holds the access token)

---

## config.py

See `config.py` — every threshold, weight and API setting is defined there, once.
Secrets (`CHARTMETRIC_REFRESH_KEY`, optional `DATABASE_URL`) come from `.env`; see `.env.example`.

---

## Weekly Pipeline Execution Order

Every Monday via APScheduler:

```
05:30 UTC  run_discovery_sweep()    → seed newly qualifying artists
06:00 UTC  run_ingestion_pipeline() → stats + editorial/release flags for all active artists
07:00 UTC  run_kalman_update()      → update Kalman state from new observations
08:00 UTC  run_score_pipeline()     → score components, VPS, anomaly flag, scout_score, action_tag
08:15 UTC  job_notify_anomalies()   → log ORGANIC_BREAKOUT artists (email not built yet)
```

---

## Build Order

Build in this order. Do not skip ahead.

1. `config.py` — API keys, all thresholds, all weights
2. `db/models.py` — schema (see above)
3. Single Alembic initial migration (squash all old versions)
4. `ingestion/_chartmetric_client.py` — `cm_get()` + token auth
5. Look up `TARGET_GENRE_IDS` via `GET /genre`, store in `config.py`
6. `ingestion/seed_artists.py` — `seed_from_list_filter()` as primary; `seed_from_chartmetric_search()` for manual adds
7. Run `seed_from_list_filter(test_mode=True)` — verify ≤5 artists inserted correctly
8. `ingestion/chartmetric_pull.py` — `backfill_artist_history()` for a few test artists
9. `kalman/filter.py` — `ArtistFilter`, `run_kalman_backfill()`, `run_kalman_update()`
10. `features/social.py` — ECS
11. `features/scores.py` — VPS, `build_feature_vector()`, `compute_scout_score()`, `run_score_pipeline()`
12. Run 3 weeks manually on test artists; verify `kalman_state` rows look reasonable
13. `api/routes.py` + `api/main.py`
14. Frontend: Watchlist table → ArtistCard → MomentumChart
15. `scheduler/cron.py` — full weekly pipeline
16. `tune_kalman()` once 6+ weeks of real data exist

---

## Chartmetric API Rules — Non-Negotiable

1. All requests go through `cm_get()` — never call `requests`/`httpx` directly.
2. Sleep `CHARTMETRIC_RATE_LIMIT_SECS` between every request. Exponential backoff on 429 (`CM_MAX_RETRIES`).
3. Always check DB for existing `(artist_id, week_date)` before calling API.
4. One pass per artist covers all fields — never separate calls for streaming, social, editorial.
5. `test_mode=True` caps all loops at `INGESTION_TEST_MODE_LIMIT`. Use during dev.
6. `run_ingestion_pipeline()` must return `api_calls_made` for spend tracking.
7. **Never call `/playlist/{id}/tracks`** — subscription-gated. Use the artist-centric
   `/artist/{id}/spotify/current|past/playlists` endpoints only.
9. Check cost first: `--backfill-since … --dry-run` makes zero API calls and prints the estimate.
10. Never make real API calls in tests — mock `cm_get` / the HTTP layer and use a copy of the DB.
8. `seed_from_list_filter()` is idempotent — skip `chartmetric_id` already in DB.

---

## Agent Behavior Notes

- All growth comparisons are self-relative — artist vs. their own history, never cross-artist
- Never feed raw `weekly_metrics` to any model — always use Kalman-smoothed values
- `kalman_state.filter_state` is what the weekly update resumes from; `--backfill` rebuilds it
- β is the experimental measure of the social→stream conversion pattern
- ECS rewards steady engagement over occasional spikes
- With too little social data, conversion is None
- Anomaly detection is purely rule-based from Kalman z scores — no ML required
- Pop Rising detection must immediately set `signed_flag=True` and `status="signed"`
