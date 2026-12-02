"""
Scout score: five components, each scaled to 0–1 by a cap in config.py, then weighted.

    momentum   — V_hat / V_sd: listener growth relative to its uncertainty
    effort     — G_hat: social growth, even while listeners are flat (social-first)
    conversion — beta − beta_sd: social → listener conversion (experimental, weight 0)
    ECS        — consistent Instagram engagement
    genre      — genre_match_score

Usage: python -m features.scores   # score all active artists
"""

import logging
from datetime import date
from typing import Optional

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from config import (
    ANOMALY_CONSECUTIVE_WEEKS,
    ANOMALY_RESIDUAL_ZSCORE_THRESHOLD,
    BETA_MIN_SOCIAL_WEEKS,
    CONVERSION_CAP,
    DATABASE_URL,
    ECS_CAP,
    ECS_WINDOW_WEEKS,
    EFFORT_CAP_PCT,
    ESCALATE_SHARE,
    INGESTION_TEST_MODE_LIMIT,
    MIN_SCORE_WEEKS,
    MOMENTUM_CAP_Z,
    MONITOR_SHARE,
    SOCIAL_SIGNALS,
    VPS_WINDOW_WEEKS,
    W_CONVERSION,
    W_ECS,
    W_EFFORT,
    W_GENRE,
    W_MOMENTUM,
)
from db.models import Artist, KalmanState, Prediction, WeeklyMetrics
from features.social import compute_engagement_consistency

log = logging.getLogger(__name__)


def _scaled(value: Optional[float], cap: float) -> float:
    """value / cap, clipped to 0–1; a missing value counts as 0."""
    return float(np.clip((value or 0.0) / cap, 0.0, 1.0))


def velocity_persistence(states: list[KalmanState]) -> float:
    """VPS: share of the last VPS_WINDOW_WEEKS weeks with growing listeners (V_hat > 0)."""
    return float(np.mean([k.V_hat > 0 for k in states[-VPS_WINDOW_WEEKS:]]))


def count_social_weeks(weeks: list[WeeklyMetrics]) -> int:
    """Weeks with at least one social reading."""
    return sum(any(getattr(w, name) for name in SOCIAL_SIGNALS) for w in weeks)


def build_feature_vector(artist: Artist, session: Session) -> Optional[dict]:
    """Score components and VPS, or None with too little listener history."""
    weeks = session.scalars(
        select(WeeklyMetrics).where(WeeklyMetrics.artist_id == artist.artist_id)
        .order_by(WeeklyMetrics.week_date)
    ).all()
    states = session.scalars(
        select(KalmanState)
        .where(KalmanState.artist_id == artist.artist_id, KalmanState.V_hat.is_not(None))
        .order_by(KalmanState.week_date)
    ).all()
    if not states or sum(w.sp_monthly_listeners is not None for w in weeks) < MIN_SCORE_WEEKS:
        return None

    latest = states[-1]
    conversion = None
    if count_social_weeks(weeks) >= BETA_MIN_SOCIAL_WEEKS and latest.beta is not None:
        conversion = _scaled(latest.beta - latest.beta_sd, CONVERSION_CAP)
    rates = [w.ig_engagement_rate for w in weeks[-ECS_WINDOW_WEEKS:] if w.ig_engagement_rate is not None]

    return {
        "momentum":   _scaled(latest.V_hat / latest.V_sd, MOMENTUM_CAP_Z),
        "effort":     _scaled(latest.G_hat, EFFORT_CAP_PCT),
        "conversion": conversion,
        "ecs":        _scaled(compute_engagement_consistency(rates), ECS_CAP),
        "genre":      artist.genre_match_score or 0.0,
        "vps":        velocity_persistence(states),
    }


def compute_scout_score(features: dict) -> float:
    """Weighted sum of the components, 0–1."""
    return (
        features["momentum"] * W_MOMENTUM
        + features["effort"] * W_EFFORT
        + (features["conversion"] or 0.0) * W_CONVERSION
        + features["ecs"] * W_ECS
        + features["genre"] * W_GENRE
    )


def compute_action_tag(rank: int, total: int, score_delta: Optional[float], anomaly_flag: str) -> str:
    """Tag for the artist ranked `rank` (1 = best) of `total`; some anomalies override the rank."""
    if anomaly_flag == "ORGANIC_BREAKOUT":
        return "ESCALATE"
    if anomaly_flag == "SUSPICIOUS":
        return "INVESTIGATE"
    if rank <= round(total * ESCALATE_SHARE):
        return "ESCALATE"
    if rank <= round(total * (ESCALATE_SHARE + MONITOR_SHARE)):
        return "FOLLOW_UP" if score_delta is not None and score_delta < 0 else "MONITOR"
    return "PASS"


# ── Weekly score pipeline ──────────────────────────────────────────────────────

def run_score_pipeline(
    session: Optional[Session] = None,
    test_mode: bool = False,
) -> dict:
    """
    Weekly scoring for active artists: features → scout_score → anomaly flag →
    action tag by rank → Prediction row (one per artist and day). Artists with less than
    MIN_SCORE_WEEKS of listener history are skipped.

    Returns {artists_scored, anomalies_flagged, errors}.
    """
    own_session = session is None
    if own_session:
        engine = create_engine(DATABASE_URL)
        session = Session(engine)

    run_date = date.today()
    scored: list[Prediction] = []
    anomalies_flagged = 0
    errors: list[str] = []

    try:
        artists: list[Artist] = (
            session.execute(select(Artist).where(Artist.status == "active"))
            .scalars()
            .all()
        )
        if test_mode:
            artists = artists[:INGESTION_TEST_MODE_LIMIT]
            log.info("run_score_pipeline: test_mode — %d artists", len(artists))
        else:
            log.info("run_score_pipeline: %d active artists", len(artists))

        for artist in artists:
            try:
                features = build_feature_vector(artist, session)
                if features is None:
                    continue

                prev_score = session.scalars(
                    select(Prediction.scout_score)
                    .where(Prediction.artist_id == artist.artist_id, Prediction.run_date < run_date)
                    .order_by(Prediction.run_date.desc())
                    .limit(1)
                ).first()
                score = compute_scout_score(features)
                anomaly_flag = _detect_anomaly(artist.artist_id, session)

                prediction = session.scalars(
                    select(Prediction).where(
                        Prediction.artist_id == artist.artist_id,
                        Prediction.run_date == run_date,
                    )
                ).first()
                if prediction is None:
                    prediction = Prediction(artist_id=artist.artist_id, run_date=run_date)
                    session.add(prediction)

                prediction.scout_score      = score
                prediction.score_delta_1w   = score - prev_score if prev_score is not None else None
                prediction.momentum_score   = features["momentum"]
                prediction.effort_score     = features["effort"]
                prediction.conversion_score = features["conversion"]
                prediction.ecs_score        = features["ecs"]
                prediction.vps              = round(features["vps"] * 100)
                prediction.anomaly_flag     = anomaly_flag

                scored.append(prediction)
                if anomaly_flag != "NONE":
                    anomalies_flagged += 1

            except Exception as exc:
                msg = f"{artist.artist_id}: {exc}"
                log.warning("score pipeline failed for artist: %s", msg)
                errors.append(msg)

        scored.sort(key=lambda p: p.scout_score, reverse=True)
        for rank, p in enumerate(scored, start=1):
            p.action_tag = compute_action_tag(rank, len(scored), p.score_delta_1w, p.anomaly_flag)

        session.commit()

    except Exception as exc:
        log.error("run_score_pipeline failed: %s", exc, exc_info=True)
        errors.append(str(exc))
        session.rollback()
        raise
    finally:
        if own_session:
            session.close()

    result = {
        "artists_scored":    len(scored),
        "anomalies_flagged": anomalies_flagged,
        "errors":            errors,
    }
    log.info(
        "run_score_pipeline done: scored=%d anomalies=%d errors=%d",
        len(scored), anomalies_flagged, len(errors),
    )
    return result


def _detect_anomaly(artist_id: str, session: Session) -> str:
    """
    Rule-based flag for the latest week, from the artist's own z scores (how
    surprising each week was for their filter).
    """
    states = session.scalars(
        select(KalmanState)
        .where(KalmanState.artist_id == artist_id)
        .order_by(KalmanState.week_date.desc())
        .limit(ANOMALY_CONSECUTIVE_WEEKS + 1)
    ).all()
    z = states[0].z if states else None
    if z is None or abs(z) < ANOMALY_RESIDUAL_ZSCORE_THRESHOLD:
        return "NONE"
    if z < 0:
        return "SUSPICIOUS"

    latest_week = session.scalars(
        select(WeeklyMetrics)
        .where(WeeklyMetrics.artist_id == artist_id)
        .order_by(WeeklyMetrics.week_date.desc())
        .limit(1)
    ).first()
    if latest_week and latest_week.editorial_flag:
        return "PLAYLIST_SPIKE"
    positive_weeks = sum(k.z is not None and k.z > 0 for k in states)
    return "ORGANIC_BREAKOUT" if positive_weeks >= ANOMALY_CONSECUTIVE_WEEKS else "STRUCTURAL_SHIFT"


if __name__ == "__main__":
    print(run_score_pipeline())
