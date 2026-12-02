"""delete artifacts directory from job specs"""

from alembic import op

revision: str = "54e0efa8cb45"
down_revision: str | None = "d5a6e3988e64"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute(
        "UPDATE job_transitions SET record = json_remove(record, '$.spec.artifacts_directory') "
        "WHERE json_type(record, '$.spec.artifacts_directory') IS NOT NULL"
    )


def downgrade() -> None:
    raise NotImplementedError(
        "the upgrade deleted the artifacts directory of each stored job spec, so it cannot be restored"
    )
