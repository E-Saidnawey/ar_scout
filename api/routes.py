"""
api/routes.py

FastAPI route definitions.

Endpoints:
    GET  /watchlist        — active artists sorted by scout_score
    GET  /artists/{id}    — full artist detail with Kalman series
    GET  /anomalies        — ORGANIC_BREAKOUT anomalies from latest run
    POST /artists          — add artist by Chartmetric ID or name
    POST /notes            — save analyst note
"""

from datetime import date
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from config import DATABASE_URL
from db.models import AnalystNote, Artist, Prediction


# ── FastAPI routes ─────────────────────────────────────────────────────────────

def register_routes(app) -> None:
    """Register all API routes on a FastAPI app instance."""
    from fastapi import HTTPException

    @app.get("/watchlist")
    def get_watchlist(limit: int = 20, status: str = "active"):
        """Active artists sorted by latest scout_score."""
        engine = create_engine(DATABASE_URL)
        with Session(engine) as session:
            today = date.today()
            results = (
                session.query(Prediction, Artist)
                .join(Artist, Prediction.artist_id == Artist.artist_id)
                .filter(
                    Prediction.run_date == today,
                    Artist.status == status,
                )
                .order_by(Prediction.scout_score.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "artist_id":    a.artist_id,
                    "name":         a.name,
                    "genre_match":  a.genre_match_score,
                    "scout_score":  p.scout_score,
                    "score_delta":  p.score_delta_1w,
                    "momentum":     p.momentum_score,
                    "effort":       p.effort_score,
                    "ecs_score":    p.ecs_score,
                    "experimental": {"conversion": p.conversion_score},
                    "anomaly_flag": p.anomaly_flag,
                    "action_tag":   p.action_tag,
                    "pinned":       a.pinned,
                }
                for p, a in results
            ]

    @app.get("/artists/{artist_id}")
    def get_artist(artist_id: str):
        """Full artist detail including Kalman series and latest prediction."""
        engine = create_engine(DATABASE_URL)
        with Session(engine) as session:
            artist = session.get(Artist, artist_id)
            if artist is None:
                raise HTTPException(status_code=404, detail="Artist not found")

            kalman_series = [
                {
                    "week_date": str(k.week_date),
                    "L_hat":     k.L_hat,
                    "V_hat":     k.V_hat,
                    "V_sd":      k.V_sd,
                    "G_hat":     k.G_hat,
                    "experimental": {"beta": k.beta, "beta_sd": k.beta_sd},
                    "residual":  k.residual,
                    "z":         k.z,
                    "loglik":    k.loglik,
                }
                for k in sorted(artist.kalman_states, key=lambda x: x.week_date)
            ]

            latest_pred: Optional[Prediction] = (
                session.query(Prediction)
                .filter(Prediction.artist_id == artist_id)
                .order_by(Prediction.run_date.desc())
                .first()
            )

            notes = [
                {
                    "note_date":  str(n.note_date),
                    "note_text":  n.note_text,
                    "action_tag": n.action_tag,
                    "author":     n.author,
                }
                for n in sorted(artist.analyst_notes, key=lambda x: x.note_date, reverse=True)
            ]

            return {
                "artist_id":              artist.artist_id,
                "name":                   artist.name,
                "status":                 artist.status,
                "signed_flag":            artist.signed_flag,
                "genre_match_score":      artist.genre_match_score,
                "seed_source":            artist.seed_source,
                "editorial_playlist_count": artist.editorial_playlist_count,
                "editorial_first_date":   str(artist.editorial_first_date) if artist.editorial_first_date else None,
                "ig_handle":              artist.ig_handle,
                "tiktok_handle":          artist.tiktok_handle,
                "pinned":                 artist.pinned,
                "kalman_series":          kalman_series,
                "latest_prediction": {
                    "scout_score":   latest_pred.scout_score    if latest_pred else None,
                    "score_delta":   latest_pred.score_delta_1w if latest_pred else None,
                    "momentum":      latest_pred.momentum_score,
                    "effort":        latest_pred.effort_score,
                    "ecs_score":     latest_pred.ecs_score,
                    "experimental":  {"conversion": latest_pred.conversion_score},
                    "vps":           latest_pred.vps            if latest_pred else None,
                    "anomaly_flag":  latest_pred.anomaly_flag   if latest_pred else None,
                    "action_tag":    latest_pred.action_tag     if latest_pred else None,
                } if latest_pred else None,
                "notes": notes,
            }

    @app.get("/anomalies")
    def list_anomalies():
        """ORGANIC_BREAKOUT and other anomalies from the latest pipeline run."""
        engine = create_engine(DATABASE_URL)
        with Session(engine) as session:
            today = date.today()
            preds = (
                session.query(Prediction, Artist)
                .join(Artist, Prediction.artist_id == Artist.artist_id)
                .filter(
                    Prediction.run_date == today,
                    Prediction.anomaly_flag != "NONE",
                    Prediction.anomaly_flag.isnot(None),
                )
                .order_by(Prediction.scout_score.desc())
                .all()
            )
            return [
                {
                    "artist_id":    a.artist_id,
                    "name":         a.name,
                    "anomaly_flag": p.anomaly_flag,
                    "scout_score":  p.scout_score,
                    "action_tag":   p.action_tag,
                }
                for p, a in preds
            ]

    @app.post("/artists")
    def add_artist(chartmetric_id: Optional[str] = None, name: Optional[str] = None):
        """Add a new artist by Chartmetric ID or name search."""
        if not chartmetric_id and not name:
            raise HTTPException(status_code=400, detail="Provide chartmetric_id or name")
        from ingestion.seed_artists import seed_from_chartmetric_search
        engine = create_engine(DATABASE_URL)
        with Session(engine) as session:
            result = seed_from_chartmetric_search(chartmetric_id or name, session)
        if result is None:
            raise HTTPException(status_code=404, detail="Artist not found on Chartmetric")
        return result

    @app.post("/notes")
    def save_note(
        artist_id: str,
        note_text: str,
        action_tag: Optional[str] = None,
        author: Optional[str] = None,
    ):
        """Save an analyst note with optional action tag."""
        engine = create_engine(DATABASE_URL)
        with Session(engine) as session:
            artist = session.get(Artist, artist_id)
            if artist is None:
                raise HTTPException(status_code=404, detail="Artist not found")
            note = AnalystNote(
                artist_id=artist_id,
                note_text=note_text,
                action_tag=action_tag,
                author=author,
            )
            session.add(note)
            session.commit()
            return {"status": "ok", "note_date": str(note.note_date)}
