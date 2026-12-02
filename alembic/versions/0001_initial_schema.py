"""Initial schema — matches db/models.py.

Revision ID: 0001
Revises:
Create Date: 2026-12-01
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def _fk() -> sa.ForeignKey:
    return sa.ForeignKey("artists.artist_id", ondelete="CASCADE")


def upgrade() -> None:
    op.create_table(
        "artists",
        sa.Column("artist_id", sa.String(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("chartmetric_id", sa.String(), unique=True),
        sa.Column("genre_tags", sa.Text()),
        sa.Column("record_label", sa.Text()),
        sa.Column("signed_flag", sa.Boolean(), nullable=False),
        sa.Column("genre_match_score", sa.Float()),
        sa.Column("career_start_date", sa.Date()),
        sa.Column("ig_handle", sa.String()),
        sa.Column("tiktok_handle", sa.String()),
        sa.Column("editorial_playlist_count", sa.Integer()),
        sa.Column("editorial_first_date", sa.Date()),
        sa.Column("pinned", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("seed_source", sa.String()),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("last_updated", sa.DateTime(), nullable=False),
        sa.Column("sp_popularity", sa.Integer()),
        sa.Column("ins_engagement_rate", sa.Float()),
        sa.Column("tiktok_followers", sa.Integer()),
        sa.Column("tiktok_track_posts", sa.Integer()),
        sa.Column("tiktok_virality", sa.Float()),
    )
    op.create_index("idx_artists_status", "artists", ["status"])

    op.create_table(
        "weekly_metrics",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("artist_id", sa.String(), _fk(), nullable=False),
        sa.Column("week_date", sa.Date(), nullable=False),
        sa.Column("sp_monthly_listeners", sa.Integer()),
        sa.Column("sp_followers", sa.Integer()),
        sa.Column("sp_popularity", sa.Integer()),
        sa.Column("tt_followers", sa.Integer()),
        sa.Column("tt_avg_views_per_post", sa.Integer()),
        sa.Column("tt_avg_likes_per_post", sa.Integer()),
        sa.Column("ig_followers", sa.Integer()),
        sa.Column("ig_engagement_rate", sa.Float()),
        sa.Column("ig_avg_views_per_post", sa.Integer()),
        sa.Column("editorial_flag", sa.Boolean(), nullable=False),
        sa.Column("release_flag", sa.Boolean(), nullable=False),
        sa.UniqueConstraint("artist_id", "week_date", name="uq_weekly_metrics_artist_week"),
    )
    op.create_index("idx_weekly_metrics_artist_week", "weekly_metrics", ["artist_id", "week_date"])

    op.create_table(
        "kalman_state",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("artist_id", sa.String(), _fk(), nullable=False),
        sa.Column("week_date", sa.Date(), nullable=False),
        sa.Column("L_hat", sa.Float()),
        sa.Column("V_hat", sa.Float()),
        sa.Column("A_hat", sa.Float()),
        sa.Column("residual", sa.Float()),
        sa.Column("P_trace", sa.Float()),
        sa.Column("filter_blob", sa.LargeBinary()),
        sa.UniqueConstraint("artist_id", "week_date", name="uq_kalman_state_artist_week"),
    )
    op.create_index("idx_kalman_state_artist_week", "kalman_state", ["artist_id", "week_date"])

    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("artist_id", sa.String(), _fk(), nullable=False),
        sa.Column("run_date", sa.Date(), nullable=False),
        sa.Column("scout_score", sa.Float()),
        sa.Column("score_delta_1w", sa.Float()),
        sa.Column("ecs_score", sa.Float()),
        sa.Column("sls_score", sa.Float()),
        sa.Column("vps", sa.Integer()),
        sa.Column("accel_flag", sa.String()),
        sa.Column("anomaly_flag", sa.String()),
        sa.Column("action_tag", sa.String()),
        sa.UniqueConstraint("artist_id", "run_date", name="uq_predictions_artist_run"),
    )
    op.create_index("idx_predictions_artist_run", "predictions", ["artist_id", "run_date"])

    op.create_table(
        "analyst_notes",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("artist_id", sa.String(), _fk(), nullable=False),
        sa.Column("note_date", sa.DateTime(), nullable=False),
        sa.Column("note_text", sa.Text(), nullable=False),
        sa.Column("action_tag", sa.String()),
        sa.Column("author", sa.String()),
    )
    op.create_index("idx_analyst_notes_artist", "analyst_notes", ["artist_id"])

    op.create_table(
        "api_response_cache",
        sa.Column("cache_key", sa.String(), primary_key=True),
        sa.Column("response_json", sa.Text(), nullable=False),
        sa.Column("fetched_at", sa.String(), nullable=False),
        sa.Column("expires_at", sa.String(), nullable=False),
    )
    op.create_index("idx_api_cache_expires", "api_response_cache", ["expires_at"])


def downgrade() -> None:
    for table in ("api_response_cache", "analyst_notes", "predictions",
                  "kalman_state", "weekly_metrics", "artists"):
        op.drop_table(table)
