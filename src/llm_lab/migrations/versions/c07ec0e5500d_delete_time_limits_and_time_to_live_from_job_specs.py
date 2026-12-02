"""delete time limits and time to live from job specs"""

from alembic import op

revision: str = "c07ec0e5500d"
down_revision: str | None = "54e0efa8cb45"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute(
        "UPDATE job_transitions SET record = json_remove(record, '$.spec.max_lifetime_seconds', "
        "'$.spec.after_command_timeout_seconds', '$.spec.ttl_seconds_after_finished') "
        "WHERE json_type(record, '$.spec.max_lifetime_seconds') IS NOT NULL "
        "OR json_type(record, '$.spec.after_command_timeout_seconds') IS NOT NULL "
        "OR json_type(record, '$.spec.ttl_seconds_after_finished') IS NOT NULL"
    )


def downgrade() -> None:
    raise NotImplementedError(
        "the upgrade deleted the time limits and the time to live of each stored job spec, so they cannot be restored"
    )
