"""Social + listener Kalman model: new state, score components, IG likes.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-02
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

_KALMAN_FLOATS = ("V_sd", "G_hat", "beta", "beta_sd", "z", "loglik")
_SCORE_FLOATS = ("momentum_score", "effort_score", "conversion_score")


def upgrade() -> None:
    op.add_column("weekly_metrics", sa.Column("ig_avg_likes_per_post", sa.Integer()))
    # Old states belong to a different model; rebuild with: python -m kalman.filter --backfill
    op.execute("DELETE FROM kalman_state")
    with op.batch_alter_table("kalman_state") as t:
        t.drop_column("P_trace")
        t.drop_column("filter_blob")
        for name in _KALMAN_FLOATS:
            t.add_column(sa.Column(name, sa.Float()))
        t.add_column(sa.Column("filter_state", sa.Text()))
    with op.batch_alter_table("predictions") as t:
        t.drop_column("sls_score")
        for name in _SCORE_FLOATS:
            t.add_column(sa.Column(name, sa.Float()))


def downgrade() -> None:
    with op.batch_alter_table("predictions") as t:
        for name in _SCORE_FLOATS:
            t.drop_column(name)
        t.add_column(sa.Column("sls_score", sa.Float()))
    op.execute("DELETE FROM kalman_state")
    with op.batch_alter_table("kalman_state") as t:
        for name in (*_KALMAN_FLOATS, "filter_state"):
            t.drop_column(name)
        t.add_column(sa.Column("P_trace", sa.Float()))
        t.add_column(sa.Column("filter_blob", sa.LargeBinary()))
    with op.batch_alter_table("weekly_metrics") as t:
        t.drop_column("ig_avg_likes_per_post")
