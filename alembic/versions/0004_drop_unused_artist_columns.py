"""Drop artist columns nothing reads.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-02
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_COLUMNS = {
    "career_start_date": sa.Date(),
    "sp_popularity": sa.Integer(),
    "ins_engagement_rate": sa.Float(),
    "tiktok_followers": sa.Integer(),
    "tiktok_track_posts": sa.Integer(),
    "tiktok_virality": sa.Float(),
}


def upgrade() -> None:
    for name in _COLUMNS:
        op.drop_column("artists", name)


def downgrade() -> None:
    for name, column_type in _COLUMNS.items():
        op.add_column("artists", sa.Column(name, column_type))
