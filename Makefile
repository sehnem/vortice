# SPDX-License-Identifier: AGPL-3.0-or-later
PY := .venv/bin/python

.PHONY: dev check fmt test rust-test docs

dev:  ## build the extension into .venv (release)
	.venv/bin/maturin develop --release -q

check:  ## the full quality gate
	.venv/bin/ruff format --check python tests
	.venv/bin/ruff check python tests
	.venv/bin/ty check --python .venv python
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings
	cargo test --workspace -q
	$(PY) -m pytest
	$(MAKE) -C debug test

fmt:
	.venv/bin/ruff format python tests
	.venv/bin/ruff check --fix python tests
	cargo fmt --all

test:
	cargo test --workspace -q
	$(PY) -m pytest

docs:  ## regenerate the configuration reference from the schemas
	$(PY) -m vortice.config.docs
