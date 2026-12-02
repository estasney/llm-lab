"""delete placement from job specs"""

from alembic import op

revision: str = "96f74051d46e"
down_revision: str | None = "9395d98d9cb4"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute(
        "UPDATE job_transitions SET record = json_remove(record, '$.spec.placement') "
        "WHERE json_type(record, '$.spec.placement') IS NOT NULL"
    )


def downgrade() -> None:
    raise NotImplementedError("the upgrade deleted the placement of each stored job spec, so it cannot be restored")
