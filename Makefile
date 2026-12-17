.PHONY: check check-router

check:
	uv run ruff format --check && uv run ruff check && uv run basedpyright && uv run ast-grep test --skip-snapshot-tests && uv run ast-grep scan && uv run pytest

check-router:
	cd router && cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked
