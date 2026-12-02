"""
scheduler/cron.py

APScheduler weekly job definitions for the AR Scout pipeline.

Schedule (UTC):
    Mon 05:30 — run_discovery_sweep()         → seed newly qualifying artists
    Mon 06:00 — run_ingestion_pipeline()      → stats + editorial/release flags for active artists
    Mon 07:00 — run_kalman_update()           → update Kalman state from new observations
    Mon 08:00 — run_score_pipeline()          → features, scout_score, anomaly flag, action_tag
    Mon 08:15 — job_notify_anomalies()        → log ORGANIC_BREAKOUT artists

Usage:
    from scheduler.cron import configure_scheduler
    scheduler = configure_scheduler()
    scheduler.start()
"""

import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from config import DATABASE_URL

log = logging.getLogger(__name__)


def job_discovery_sweep() -> None:
    """Mon 05:30 UTC — seed newly qualifying artists from Chartmetric list/filter."""
    from ingestion.seed_artists import run_discovery_sweep
    engine = create_engine(DATABASE_URL)
    with Session(engine) as session:
        result = run_discovery_sweep(session)
    log.info(
        "[pipeline] discovery_sweep done: seeded=%d skipped_existing=%d skipped_gate=%d api_calls=%d",
        result["seeded"], result["skipped_existing"],
        result["skipped_gate"], result["api_calls_made"],
    )


def job_ingestion_pipeline() -> None:
    """Mon 06:00 UTC — weekly Chartmetric pull for all active artists."""
    from ingestion.chartmetric_pull import run_ingestion_pipeline
    engine = create_engine(DATABASE_URL)
    with Session(engine) as session:
        result = run_ingestion_pipeline(session=session)
    log.info(
        "[pipeline] ingestion done: updated=%d errors=%d api_calls=%d duration=%.1fs",
        result["artists_updated"], result["errors"],
        result["api_calls_made"], result["duration_seconds"],
    )


def job_kalman_update() -> None:
    """Mon 07:00 UTC — update Kalman state for all active artists."""
    from kalman.filter import run_kalman_update
    engine = create_engine(DATABASE_URL)
    with Session(engine) as session:
        result = run_kalman_update(session)
    log.info(
        "[pipeline] kalman_update done: updated=%d errors=%d",
        result["updated"], len(result["errors"]),
    )
    if result["errors"]:
        for err in result["errors"]:
            log.warning("  Kalman error: %s", err)


def job_score_pipeline() -> None:
    """Mon 08:00 UTC — compute scout scores and write to predictions table."""
    from features.scores import run_score_pipeline
    engine = create_engine(DATABASE_URL)
    with Session(engine) as session:
        result = run_score_pipeline(session=session)
    log.info(
        "[pipeline] score_pipeline done: scored=%d anomalies=%d errors=%d",
        result["artists_scored"], result["anomalies_flagged"], len(result["errors"]),
    )
    if result["anomalies_flagged"] > 0:
        log.warning("[pipeline] %d anomalies flagged — check /anomalies", result["anomalies_flagged"])


def job_notify_anomalies() -> None:
    """Mon 08:15 UTC — log ORGANIC_BREAKOUT anomalies (extend to email when ready)."""
    from db.models import Artist, Prediction
    import datetime

    engine = create_engine(DATABASE_URL)
    with Session(engine) as session:
        today = datetime.date.today()
        breakouts = (
            session.query(Prediction, Artist)
            .join(Artist, Prediction.artist_id == Artist.artist_id)
            .filter(
                Prediction.run_date == today,
                Prediction.anomaly_flag == "ORGANIC_BREAKOUT",
            )
            .order_by(Prediction.scout_score.desc())
            .all()
        )
        if breakouts:
            log.warning("[notify] %d ORGANIC_BREAKOUT artists this week:", len(breakouts))
            for pred, artist in breakouts:
                log.warning(
                    "  %r — score=%.3f action=%s",
                    artist.name, pred.scout_score or 0, pred.action_tag,
                )
        else:
            log.info("[notify] no ORGANIC_BREAKOUT anomalies this week")


def configure_scheduler() -> BlockingScheduler:
    """Build and return a configured APScheduler instance with the full pipeline."""
    scheduler = BlockingScheduler(timezone="UTC")

    scheduler.add_job(
        job_discovery_sweep,
        trigger=CronTrigger(day_of_week="mon", hour=5, minute=30),
        id="discovery_sweep",
        name="Discovery: seed list/filter sweep",
        replace_existing=True,
    )
    scheduler.add_job(
        job_ingestion_pipeline,
        trigger=CronTrigger(day_of_week="mon", hour=6, minute=0),
        id="ingestion_pipeline",
        name="Ingestion: weekly Chartmetric pull",
        replace_existing=True,
    )
    scheduler.add_job(
        job_kalman_update,
        trigger=CronTrigger(day_of_week="mon", hour=7, minute=0),
        id="kalman_update",
        name="Kalman: state update",
        replace_existing=True,
    )
    scheduler.add_job(
        job_score_pipeline,
        trigger=CronTrigger(day_of_week="mon", hour=8, minute=0),
        id="score_pipeline",
        name="Scoring: scout_score + action_tag",
        replace_existing=True,
    )
    scheduler.add_job(
        job_notify_anomalies,
        trigger=CronTrigger(day_of_week="mon", hour=8, minute=15),
        id="notify_anomalies",
        name="Notify: ORGANIC_BREAKOUT alerts",
        replace_existing=True,
    )

    log.info("Scheduler configured with %d jobs", len(scheduler.get_jobs()))
    return scheduler


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    log.info("Starting AR Scout weekly pipeline scheduler...")
    configure_scheduler().start()
