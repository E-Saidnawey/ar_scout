"""
Build reports/output/report.html: one private, self-contained page about the
current database (no API calls). The output folder is gitignored.

Usage: python -m reports.build_report   (a few minutes: it re-runs the benchmark)
"""

import base64
import io
import json
import string
from collections import Counter
from datetime import date
from html import escape
from itertools import product
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from config import (
    BETA_MIN_SOCIAL_WEEKS,
    DATABASE_URL,
    REPORT_ANONYMISE,
    SOCIAL_LAG_WEEKS,
    SOCIAL_NOISE,
    VPS_WINDOW_WEEKS,
)
from db.models import Artist, KalmanState, Prediction, WeeklyMetrics
from features.scores import count_social_weeks
from kalman.filter import (
    KalmanParams,
    listener_predictions,
    load_histories,
    load_weeks,
    social_growth,
)
from reports.charts import draw_artist, draw_betas

OUTPUT = Path(__file__).resolve().parent / "output" / "report.html"

CSS = """
body { font: 15px/1.5 system-ui, sans-serif; color: #222; max-width: 960px; margin: 2rem auto; padding: 0 1rem; }
h1, h2 { line-height: 1.2; } h2 { margin-top: 2.5rem; border-bottom: 1px solid #ddd; padding-bottom: .3rem; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 14px; }
th, td { text-align: right; padding: .3rem .5rem; border-bottom: 1px solid #eee; }
th:first-child, td:first-child { text-align: left; } thead { border-bottom: 2px solid #999; }
img { max-width: 100%; } .note { color: #666; }
.flow { display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; }
.flow span { border: 1px solid #888; border-radius: 6px; padding: .4rem .6rem; background: #f6f6f6; }
figure { margin: 1.5rem 0; break-inside: avoid; } tr { break-inside: avoid; } h2, h3 { break-after: avoid; }
@media print { body { margin: 0; max-width: none; } }
"""


# ── HTML helpers ──────────────────────────────────────────────────────────────

def table(header: list, rows: list) -> str:
    def cells(tag, values):
        return "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    return f"<table><thead><tr>{cells('th', header)}</tr></thead><tbody>{body}</tbody></table>"


def image(fig: Figure, caption: str) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=90, metadata={"Software": None})
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<figure><img alt="" src="data:image/png;base64,{data}"><figcaption class="note">{escape(caption)}</figcaption></figure>'


def number(value, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def share(count: int, total: int) -> str:
    return f"{count / total:.1%}" if total else "–"


# ── Data ──────────────────────────────────────────────────────────────────────

class Data:
    """Everything the report reads, loaded once."""

    def __init__(self, session: Session):
        self.artists = {a.artist_id: a for a in session.scalars(select(Artist).order_by(Artist.artist_id))}
        self.names = {i: a.name for i, a in self.artists.items()}
        if REPORT_ANONYMISE:
            letters = ("".join(p) for n in (1, 2, 3) for p in product(string.ascii_uppercase, repeat=n))
            self.names = {i: f"Artist {letter}" for i, letter in zip(self.artists, letters)}
        self.weeks = {i: load_weeks(session, i) for i in self.artists}
        self.states = {i: [] for i in self.artists}
        for k in session.scalars(select(KalmanState).order_by(KalmanState.artist_id, KalmanState.week_date)):
            self.states[k.artist_id].append(k)
        run_date = session.scalar(select(func.max(Prediction.run_date)))
        self.predictions = session.scalars(
            select(Prediction).where(Prediction.run_date == run_date)
            .order_by(Prediction.scout_score.desc(), Prediction.artist_id)
        ).all()
        if not self.predictions or not any(self.states.values()):
            raise SystemExit("No Kalman states or scores yet. Run: python -m kalman.filter --backfill, "
                             'then: python -c "from api.routes import run_score_pipeline; run_score_pipeline()"')

    def rows(self) -> list[WeeklyMetrics]:
        return [row for weeks in self.weeks.values() for row in weeks.values()]


def is_jump(state: KalmanState) -> bool:
    """The jump rule restarts the trend at exactly 0."""
    return state.z is not None and json.loads(state.filter_state)["listener"][0][1] == 0.0


def pick_examples(data: Data) -> list[tuple[str, str]]:
    """[(artist_id, why it was picked)], without repeats."""
    picks: dict[str, str] = {}
    breakouts = [p for p in data.predictions if p.anomaly_flag == "ORGANIC_BREAKOUT"]
    if breakouts:
        picks[breakouts[0].artist_id] = "Breakout: highest-scoring artist flagged ORGANIC_BREAKOUT."
    else:
        top = max(data.predictions, key=lambda p: p.momentum_score)
        picks[top.artist_id] = "Top momentum: highest momentum component (no ORGANIC_BREAKOUT this week)."

    scored = sorted(p.artist_id for p in data.predictions)
    jumps = [(k.z, i, k.week_date) for i in scored if i not in picks for k in data.states[i] if k.z and k.z > 0 and is_jump(k)]
    if jumps:
        z, artist_id, week = max(jumps, key=lambda j: j[0])
        picks[artist_id] = (f"Launch jump: largest upward jump caught by the jump rule (z = {z:.0f}, week of {week}); "
                            "the level moves and the growth trend restarts at 0.")

    stale = [i for i, a in data.artists.items() if a.status == "stale" and data.states[i] and i not in picks]
    if stale:
        picks[max(stale, key=lambda i: len(data.states[i]))] = "Stale: stale-status artist with the longest history."
    else:
        flat = [i for i in scored if i not in picks]
        if flat:
            def mean_growth(i):
                return np.mean([abs(k.V_hat) for k in data.states[i][-VPS_WINDOW_WEEKS:]])
            picks[min(flat, key=mean_growth)] = (
                f"Flat: scored artist with the smallest average |V| over the last {VPS_WINDOW_WEEKS} weeks "
                "(no stale artist has filter history).")

    for artist_id, artist in data.artists.items():
        if artist.pinned and artist_id not in picks and data.states[artist_id]:
            picks[artist_id] = "Pinned in the database."
    return list(picks.items())


# ── Sections ──────────────────────────────────────────────────────────────────

def intro_section() -> str:
    items = (
        "This report is generated through the API responses of Chartmetric, and do not reflect my own music taste.",
    )
    return "<h2>Dev Notes:</h2><ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>"

def data_section(data: Data) -> str:
    rows = data.rows()
    listeners = [r for r in rows if r.sp_monthly_listeners]
    estimated = [k for states in data.states.values() for k in states if k.z is not None]
    statuses = Counter(a.status for a in data.artists.values())
    return "<h2>Data</h2>" + table(
        ["Artists", "Count"], [[s, statuses[s]] for s in ("active", "graduated", "stale", "signed")]
    ) + table(["Weekly data", "Value"], [
        ["Weeks with listeners", f"{len(listeners):,}"],
        ["Weeks with social data", f"{count_social_weeks(rows):,}"],
        ["Date range", f"{min(r.week_date for r in rows)} to {max(r.week_date for r in rows)}"],
        ["Listener weeks with a release flag", share(sum(r.release_flag for r in listeners), len(listeners))],
        ["Listener weeks with an editorial flag", share(sum(r.editorial_flag for r in listeners), len(listeners))],
        ["Predicted weeks treated as a jump", share(sum(map(is_jump, estimated)), len(estimated))],
    ])


def examples_section(data: Data) -> str:
    html = "<h2>Example artists</h2>"
    for artist_id, why in pick_examples(data):
        weeks = data.weeks[artist_id]
        fields = ("L_hat", "V_hat", "V_sd", "G_hat", "beta", "beta_sd")
        history = [{"week": k.week_date, "row": weeks.get(k.week_date)} | {f: getattr(k, f) for f in fields}
                   for k in data.states[artist_id]]
        fig = Figure(figsize=(11, 9))
        draw_artist(fig, history, "")
        html += f"<h3>{escape(data.names[artist_id])}</h3>" + image(fig, why)
    return html


def watchlist_section(data: Data) -> str:
    return "<h2>Watchlist: top 10</h2>" + table(
        ["Artist", "Score", "Momentum", "Effort", "ECS", "Genre", "Tag", "Anomaly"],
        [[data.names[p.artist_id], number(p.scout_score, 3), number(p.momentum_score), number(p.effort_score),
          number(p.ecs_score), number(data.artists[p.artist_id].genre_match_score), p.action_tag, p.anomaly_flag]
         for p in data.predictions[:10]])


def social_section(session: Session, data: Data) -> str:
    betas = sorted(
        ((data.names[i], states[-1].beta, states[-1].beta_sd) for i, states in data.states.items()
         if states and states[-1].beta is not None
         and count_social_weeks(data.weeks[i].values()) >= BETA_MIN_SOCIAL_WEEKS),
        key=lambda b: -b[1])
    fig = Figure(figsize=(9, 1.5 + 0.28 * len(betas)))
    draw_betas(fig, betas)

    histories, params = load_histories(session), KalmanParams()
    growth = social_growth(histories, SOCIAL_NOISE)
    with_social, without = (
        sum(ll for h, G in zip(histories, g) for *_, ll in listener_predictions(h, G, params, h.end))
        for g in (growth, [[None] * len(G) for G in growth]))
    clear = sum(abs(b) > 2 * sd for _, b, sd in betas)
    verdict = ("Social activity does not detectably lead streaming growth in this data"
               if with_social - without < 2 else "Social activity adds some predictive information in this data")
    return "<h2>Does social activity lead streams?</h2>" + image(
        fig, f"β for artists with at least {BETA_MIN_SOCIAL_WEEKS} weeks of social data (lag {SOCIAL_LAG_WEEKS} weeks)."
    ) + table(["Listener log-likelihood, all weeks", "Value"],
              [["With social signals", number(with_social, 1)], ["Without", number(without, 1)]]) + (
        f"<p>{verdict}: social signals change the fit by {with_social - without:+.1f} log-likelihood points, and "
        f"{clear} of {len(betas)} artists have a β more than two standard deviations from zero. "
        "β is experimental and not part of the score.</p>")


def limitations_section() -> str:
    items = (
        "This analysis is based on the available data from the Chartmetric API, and the cost of maintaining API calls.",
        "Chartmetric does not have a complete dataset for social streams. It tends to not update for smaller artists, which we are looking for",
        "φ = {LISTENER_PHI} sits at the edge of its search range (0.5 to 1), so the best value may be lower.",
        "The jump rule was designed while all the data, including the test weeks, was visible.",
        "Social-filter noise was tuned on all weeks, because the train slices hold too little social data.",
        "There is only about one year of social history.",
        "Follower and like counts are weak stand-ins for effort; there is no post-level data.",
    )
    return "<h2>Limitations</h2><ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>"


def build(session: Session) -> str:
    data = Data(session)
    last_week = max(r.week_date for r in data.rows())
    body = "".join((
        intro_section(), limitations_section(), data_section(data), examples_section(data),
        watchlist_section(data), social_section(session, data),
    ))
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>AR Scout report</title>'
            f"<style>{CSS}</style></head><body><h1>AR Scout report</h1>"
            f'<p class="note">Generated on {date.today()} from data through {last_week}.</p>{body}</body></html>')


if __name__ == "__main__":
    with Session(create_engine(DATABASE_URL)) as db:
        html = build(db)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"{OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")
