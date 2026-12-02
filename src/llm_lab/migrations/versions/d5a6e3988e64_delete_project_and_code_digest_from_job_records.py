"""delete project and code digest from job records"""

from alembic import op

revision: str = "d5a6e3988e64"
down_revision: str | None = "96f74051d46e"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute(
        "UPDATE job_transitions SET record = json_remove(record, '$.spec.project', '$.code_digest') "
        "WHERE json_type(record, '$.spec.project') IS NOT NULL OR json_type(record, '$.code_digest') IS NOT NULL"
    )


def downgrade() -> None:
    raise NotImplementedError(
        "the upgrade deleted the project and the code digest of each stored job record, so they cannot be restored"
    )
