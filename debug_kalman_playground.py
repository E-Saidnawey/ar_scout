"""
debug_kalman_playground.py — try Kalman filter settings on one artist and see what changes.

Edit the SETTINGS block, run this file (F5 in VS Code), and look at the chart.
It only reads the database. The filter itself lives in kalman/filter.py.
"""

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from config import DATABASE_URL, TUNE_SKIP_WEEKS
from db.models import Artist
from kalman.filter import ArtistFilter, KalmanParams, every_monday, load_weeks
from reports.charts import draw_artist

# ── SETTINGS ──────────────────────────────────────────────────────────────────
ARTIST_NAME = "Artist Name"
CHART_SINCE = "2024-06-01"
SAVE_TO = None            # e.g. "chart.png" to save instead of showing
PARAMS = KalmanParams(    # config.py values; add overrides here, e.g. q=1e-4, lag=2
)
# ──────────────────────────────────────────────────────────────────────────────


def run(name: str, params: KalmanParams) -> list[dict]:
    """One dict per Monday: the filters' estimates plus the observed listeners and flags."""
    with Session(create_engine(DATABASE_URL)) as session:
        artist_id = session.scalars(select(Artist.artist_id).where(Artist.name == name)).first()
        if artist_id is None:
            sys.exit(f"No artist named {name!r} in the database.")
        artist_filter = ArtistFilter(params)
        return [
            {"week": week, "row": row, **artist_filter.step(row)}
            for week, row in every_monday(load_weeks(session, artist_id))
        ]


def plot(name: str, params: KalmanParams, save_to: str | None = None) -> None:
    history = run(name, params)
    settled = history[TUNE_SKIP_WEEKS:]
    listener_ll = sum(h.get("loglik", 0.0) for h in settled)
    social_ll = sum(h["social_loglik"] for h in settled)

    fig = plt.figure(figsize=(12, 11))
    draw_artist(
        fig,
        [h for h in history if h["week"] >= date.fromisoformat(CHART_SINCE)],
        f"{name}   log-likelihood (after week {TUNE_SKIP_WEEKS}): "
        f"listeners {listener_ll:.1f}, social {social_ll:.1f}\n"
        f"q={params.q:.2g}  R={params.r:.2g}  phi={params.phi:.2g}  q_beta={params.q_beta:.2g}  "
        f"flag×{params.flag_r_multiplier:.2g}  lag={params.lag}",
    )
    if save_to:
        plt.savefig(save_to, dpi=110)
    else:
        plt.show()


if __name__ == "__main__":
    plot(ARTIST_NAME, PARAMS, SAVE_TO)
