"""All settings for AR Scout. Secrets come from .env (see .env.example)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# ── Secrets / environment ─────────────────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL", f"sqlite:///{Path(__file__).resolve().parent / 'ar_scout.db'}"
)
CHARTMETRIC_REFRESH_KEY = os.getenv("CHARTMETRIC_REFRESH_KEY")  # required; checked at first API call

# ── Chartmetric API ───────────────────────────────────────────────────────────
CHARTMETRIC_TOKEN_URL = "https://api.chartmetric.com/api/token"
CHARTMETRIC_API_BASE = "https://api.chartmetric.com/api"
CHARTMETRIC_RATE_LIMIT_SECS = 1.0   # Chartmetric allows 1 request/second
CM_MAX_RETRIES = 6                  # attempts per request when rate-limited (HTTP 429)
HISTORICAL_CACHE_TTL_DAYS = 365     # cache life for responses covering only settled (>14 days old) dates
WEEKLY_PULL_WEEKS = 4               # completed weeks the weekly pull (re)checks
INGESTION_TEST_MODE_LIMIT = 5       # --test-mode caps every loop at this many artists

# ── Storage ───────────────────────────────────────────────────────────────────
DB_FLOAT_DECIMALS = 4   # decimal places kept for every stored decimal number (trend > precision)

# ── Discovery sweep (GET /artist/list/filter) ─────────────────────────────────
DISCOVERY_SPOTIFY_MONTHLY_LISTENERS = [1_000, 100_000]  # [min, max]; also the stage gate
DISCOVERY_SPOTIFY_FOLLOWERS = [0, 1_000_000]            # [min, max]
DISCOVERY_FIRST_RELEASE_DATE = "1/1/2023"               # skip artists whose first release is older
DISCOVERY_SWEEP_LIMIT = 100                             # rows per page
DISCOVERY_SWEEP_MAX_OFFSET = 2000                       # stop paging after this offset
# Keeps each weekly sweep small so I don't explode my API usage fees:
# every inserted artist adds a full set of weekly Chartmetric calls.
MAX_INSERTS_PER_GENRE = 5

# Weekly watchlist re-check (after each weekly pull; pinned artists are exempt)
#   graduated: latest monthly listeners above DISCOVERY_SPOTIFY_MONTHLY_LISTENERS[1]
#   stale:     listeners no higher than STALE_WEEKS ago, and no release in that time
STALE_WEEKS = 12

# Genres searched by the sweep (Chartmetric tag IDs, from GET /genre)
TARGET_GENRE_IDS = [
    501130,  # folk
    501543,  # indie folk
    501160,  # indie pop
    501132,  # alternative
    507808,  # singer/songwriter
    504407,  # americana
    501122,  # rock
]
# Genre names used for genre_match_score (Chartmetric spelling). Affects score only.
TARGET_GENRES = ["folk", "indie", "pop", "alternative",
                 "singer/songwriter", "americana", "left-of-center country", "rock"]

# ── Editorial / release flags ─────────────────────────────────────────────────
EDITORIAL_MIN_FOLLOWERS = 50_000   # smaller editorial playlists can't cause a real spike...
EDITORIAL_WATCH_PLAYLISTS = [      # ...unless the name contains one of these (lowercase)
    "fresh finds", "lorem", "fresh folk", "indie twang", "all new indie",
    "next gen singer-songwriter", "indigo", "editor's picks",
]
EDITORIAL_FLAG_MODE = "on_playlist"  # "on_playlist": added → removed (or today); "added_week": add week only
EDITORIAL_FLAG_WEEKS_AFTER = 3       # monthly listeners is a 28-day rolling number, so effects linger
RELEASE_FLAG_WEEKS_AFTER = 1         # flag the release week plus this many weeks
RELEASE_PRIMARY_ARTIST_ONLY = True   # ignore features on other artists' releases

# ── Kalman filter ─────────────────────────────────────────────────────────────
# Everything is in log space: 0.01 ≈ 1%. q = how fast the trend may change,
# R = how noisy one reading is. Re-tune with: python -m kalman.filter --tune
SOCIAL_SIGNALS = {   # weekly_metrics column → noise group
    "tt_followers": "followers",
    "ig_followers": "followers",
    "tt_avg_likes_per_post": "likes",
    "ig_avg_likes_per_post": "likes",
}
SOCIAL_NOISE = {"followers": (3.012e-4, 1.068e-3), "likes": (3.171e-2, 5.194e-2)}   # group → (q, R)
SOCIAL_P0 = [0.1 ** 2, 0.05 ** 2]                # starting variance of [level, growth]
LISTENER_Q = 5.495e-3
LISTENER_R = 6.945e-4
LISTENER_PHI = 0.5006       # share of listener growth that carries over to the next week
LISTENER_Q_BETA = 6.042e-8
LISTENER_P0 = [0.1 ** 2, 0.1 ** 2, 1.0]   # starting variance of [L, V, β]
FLAG_R_MULTIPLIER = 4.301   # trust readings this many times less in release/editorial weeks
SOCIAL_LAG_WEEKS = 2       # weeks before social growth reaches listeners (design assumption, not tuned)
SOCIAL_STALE_WEEKS = 8     # a signal without a reading for this long drops out of G
# Launch jumps (a first hit, a playlist landing): a week is a jump when that explains it better
# than normal noise. The level moves and the growth trend starts over; beta doesn't learn from it.
JUMP_PROB = 0.01           # share of weeks expected to be jumps
JUMP_SD = 1.0              # typical jump size in log units (1.0 ≈ ×2.7)
TRAIN_SHARE = 0.7          # each artist's first weeks: used to tune settings
TEST_SHARE = 0.1           # last weeks: scored once, at the end; those between choose the model
TUNE_SKIP_WEEKS = 8        # tuning ignores each filter's first weeks while it settles

# ── Features ──────────────────────────────────────────────────────────────────
ECS_WINDOW_WEEKS = 12   # engagement consistency uses the last N weeks
VPS_WINDOW_WEEKS = 8    # velocity persistence = share of last N weeks with V_hat > 0
ANOMALY_RESIDUAL_ZSCORE_THRESHOLD = 2.0
ANOMALY_CONSECUTIVE_WEEKS = 3

# ── Scout score ───────────────────────────────────────────────────────────────
MIN_SCORE_WEEKS = 12        # weeks of listener history needed to be scored
BETA_MIN_SOCIAL_WEEKS = 26  # weeks of social data needed before beta counts
# Each component is value / cap, clipped to 0–1
MOMENTUM_CAP_Z = 2.0        # V_hat / V_sd
EFFORT_CAP_PCT = 2.0        # G_hat, %/week
CONVERSION_CAP = 0.5        # beta − beta_sd
ECS_CAP = 0.20

# Weights (must sum to 1.0)
W_MOMENTUM = 0.35
W_EFFORT = 0.25
W_CONVERSION = 0.0   # experimental: computed and shown, but not scored (README → Findings)
W_ECS = 0.35
W_GENRE = 0.05

# Action tags by rank among scored artists; the rest are PASS
ESCALATE_SHARE = 0.10   # top share
MONITOR_SHARE = 0.20    # next share (FOLLOW_UP instead if the score fell)

# ── Report ────────────────────────────────────────────────────────────────────
REPORT_ANONYMISE = False   # True: show "Artist A", "Artist B", ... instead of names

assert abs(W_MOMENTUM + W_EFFORT + W_CONVERSION + W_ECS + W_GENRE - 1.0) < 1e-9, "score weights must sum to 1.0"
