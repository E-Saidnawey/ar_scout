"""Damped-growth listener model: drop acceleration.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-02
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Old states have a different shape; rebuild with: python -m kalman.filter --backfill
    op.execute("DELETE FROM kalman_state")
    with op.batch_alter_table("kalman_state") as t:
        t.drop_column("A_hat")
    with op.batch_alter_table("predictions") as t:
        t.drop_column("accel_flag")


def downgrade() -> None:
    with op.batch_alter_table("predictions") as t:
        t.add_column(sa.Column("accel_flag", sa.String()))
    op.execute("DELETE FROM kalman_state")
    with op.batch_alter_table("kalman_state") as t:
        t.add_column(sa.Column("A_hat", sa.Float()))
