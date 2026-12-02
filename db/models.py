"""SQLAlchemy ORM models — works with SQLite (local) and PostgreSQL (prod)."""

import json
from datetime import datetime

from sqlalchemy import (
    Boolean, Column, Date, DateTime, Float, ForeignKey,
    Index, Integer, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship
from sqlalchemy.types import TypeDecorator

from config import DB_FLOAT_DECIMALS


class RoundedFloat(TypeDecorator):
    """Float column rounded to DB_FLOAT_DECIMALS places when saved."""
    impl = Float
    cache_ok = True

    def process_bind_param(self, value, dialect):
        return None if value is None else round(float(value), DB_FLOAT_DECIMALS)


class Base(DeclarativeBase):
    pass


class Artist(Base):
    __tablename__ = "artists"
    __table_args__ = (
        Index("idx_artists_status", "status"),
    )

    artist_id             = Column(String,  primary_key=True)
    name                  = Column(String,  nullable=False)
    chartmetric_id        = Column(String,  unique=True)
    genre_tags            = Column(Text)                          # JSON array
    record_label          = Column(Text)
    signed_flag           = Column(Boolean, nullable=False, default=False)
    genre_match_score     = Column(RoundedFloat)
    ig_handle             = Column(String)
    tiktok_handle         = Column(String)
    editorial_playlist_count = Column(Integer, default=0)
    editorial_first_date  = Column(Date)
    pinned                = Column(Boolean, nullable=False, default=False)
    status                = Column(String,  nullable=False, default="active")  # active|graduated|stale|signed
    seed_source           = Column(String)                        # list_filter|manual|search
    created_at            = Column(DateTime, nullable=False, default=datetime.utcnow)
    last_updated          = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)

    weekly_metrics = relationship("WeeklyMetrics", back_populates="artist", cascade="all, delete-orphan")
    kalman_states  = relationship("KalmanState",   back_populates="artist", cascade="all, delete-orphan")
    predictions    = relationship("Prediction",    back_populates="artist", cascade="all, delete-orphan")
    analyst_notes  = relationship("AnalystNote",   back_populates="artist", cascade="all, delete-orphan")

    @property
    def genre_tags_list(self) -> list[str]:
        if self.genre_tags is None:
            return []
        return json.loads(self.genre_tags)

    @genre_tags_list.setter
    def genre_tags_list(self, value: list[str]) -> None:
        self.genre_tags = json.dumps(value)

    def __repr__(self) -> str:
        return f"<Artist id={self.artist_id!r} name={self.name!r} status={self.status!r}>"


class WeeklyMetrics(Base):
    __tablename__ = "weekly_metrics"
    __table_args__ = (
        UniqueConstraint("artist_id", "week_date", name="uq_weekly_metrics_artist_week"),
        Index("idx_weekly_metrics_artist_week", "artist_id", "week_date"),
    )

    id        = Column(Integer, primary_key=True, autoincrement=True)
    artist_id = Column(String,  ForeignKey("artists.artist_id", ondelete="CASCADE"), nullable=False)
    week_date = Column(Date,    nullable=False)

    sp_monthly_listeners  = Column(Integer)
    sp_followers          = Column(Integer)
    sp_popularity         = Column(Integer)

    tt_followers          = Column(Integer)
    tt_avg_views_per_post = Column(Integer)
    tt_avg_likes_per_post = Column(Integer)

    ig_followers          = Column(Integer)
    ig_engagement_rate    = Column(RoundedFloat)
    ig_avg_views_per_post = Column(Integer)
    ig_avg_likes_per_post = Column(Integer)

    editorial_flag = Column(Boolean, nullable=False, default=False)
    release_flag   = Column(Boolean, nullable=False, default=False)

    artist = relationship("Artist", back_populates="weekly_metrics")

    def __repr__(self) -> str:
        return f"<WeeklyMetrics artist={self.artist_id!r} week={self.week_date}>"


class KalmanState(Base):
    __tablename__ = "kalman_state"
    __table_args__ = (
        UniqueConstraint("artist_id", "week_date", name="uq_kalman_state_artist_week"),
        Index("idx_kalman_state_artist_week", "artist_id", "week_date"),
    )

    id        = Column(Integer,     primary_key=True, autoincrement=True)
    artist_id = Column(String,      ForeignKey("artists.artist_id", ondelete="CASCADE"), nullable=False)
    week_date = Column(Date,        nullable=False)

    L_hat    = Column(RoundedFloat)   # estimated true listener count
    V_hat    = Column(RoundedFloat)   # listener growth, %/week
    V_sd     = Column(RoundedFloat)   # uncertainty of V_hat, %/week
    G_hat    = Column(RoundedFloat)   # combined social growth, %/week (NULL = no recent social data)
    beta     = Column(RoundedFloat)   # experimental: social → listener conversion (NULL = no social data)
    beta_sd  = Column(RoundedFloat)   # uncertainty of beta
    residual = Column(RoundedFloat)   # y = ln(observed) − ln(predicted)
    z        = Column(RoundedFloat)   # y / √S: how surprising the week was for this artist
    loglik   = Column(RoundedFloat)   # one-step log-likelihood of the listener filter

    filter_state = Column(Text)       # JSON: both filters, so the weekly update can resume

    artist = relationship("Artist", back_populates="kalman_states")

    def __repr__(self) -> str:
        return f"<KalmanState artist={self.artist_id!r} week={self.week_date} L_hat={self.L_hat}>"


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("artist_id", "run_date", name="uq_predictions_artist_run"),
        Index("idx_predictions_artist_run", "artist_id", "run_date"),
    )

    id        = Column(Integer, primary_key=True, autoincrement=True)
    artist_id = Column(String,  ForeignKey("artists.artist_id", ondelete="CASCADE"), nullable=False)
    run_date  = Column(Date,    nullable=False)

    scout_score    = Column(RoundedFloat)
    score_delta_1w = Column(RoundedFloat)
    # Score components, 0–1
    momentum_score   = Column(RoundedFloat)
    effort_score     = Column(RoundedFloat)
    conversion_score = Column(RoundedFloat)  # experimental, not scored (NULL = too little social data)
    ecs_score        = Column(RoundedFloat)
    vps            = Column(Integer)
    anomaly_flag   = Column(String)  # ORGANIC_BREAKOUT|PLAYLIST_SPIKE|SUSPICIOUS|STRUCTURAL_SHIFT|NONE
    action_tag     = Column(String)  # ESCALATE|MONITOR|FOLLOW_UP|PASS|INVESTIGATE

    artist = relationship("Artist", back_populates="predictions")

    def __repr__(self) -> str:
        return f"<Prediction artist={self.artist_id!r} run={self.run_date} score={self.scout_score}>"


class AnalystNote(Base):
    __tablename__ = "analyst_notes"
    __table_args__ = (
        Index("idx_analyst_notes_artist", "artist_id"),
    )

    id         = Column(Integer,  primary_key=True, autoincrement=True)
    artist_id  = Column(String,   ForeignKey("artists.artist_id", ondelete="CASCADE"), nullable=False)
    note_date  = Column(DateTime, nullable=False, default=datetime.utcnow)
    note_text  = Column(Text,     nullable=False)
    action_tag = Column(String)
    author     = Column(String)

    artist = relationship("Artist", back_populates="analyst_notes")

    def __repr__(self) -> str:
        return f"<AnalystNote artist={self.artist_id!r} tag={self.action_tag!r}>"


class ApiResponseCache(Base):
    """Raw API response cache — keyed by endpoint + params. TTL 7 days."""
    __tablename__ = "api_response_cache"
    __table_args__ = (
        Index("idx_api_cache_expires", "expires_at"),
    )

    cache_key     = Column(String, primary_key=True)
    response_json = Column(Text,   nullable=False)
    fetched_at    = Column(String, nullable=False)  # ISO 8601 UTC datetime
    expires_at    = Column(String, nullable=False)  # ISO 8601 UTC datetime

    def __repr__(self) -> str:
        return f"<ApiResponseCache key={self.cache_key!r} expires={self.expires_at!r}>"
