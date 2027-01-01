# Contributing to `ferrix-search`

Thanks for your interest! This is a solo portfolio repo where changes land on `main` via conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`), and PRs are welcome for external contributions.

## Local Checks (Match CI)
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p ferrix-core
ruff check python scripts tests examples
ruff format --check python scripts tests examples
mypy python tests examples
python examples/quickstart.py
pytest --cov=ferrix_search --cov-fail-under=70
```

> **Note:** Run `cargo test -p ferrix-core` rather than `cargo test --workspace` because `ferrix-py` is a Python `cdylib` (`extension-module`) tested via `pytest`.

## Guidelines
- Keep `ferrix-core` **zero runtime dependencies** (`[dependencies]` must stay empty).
- Every `unsafe` block needs a short `// SAFETY:` comment explaining the upheld invariant.
- Add or update `proptest` cases whenever modifying serialization, codecs, SIMD kernels, or WAL recovery.
- Record non-obvious architectural choices as short ADRs under `docs/decisions/`.
