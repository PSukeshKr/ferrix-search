## Summary
-

## Verification
- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test -p ferrix-core` (including `proptest`)
- [ ] `ruff check`, `ruff format --check`, `mypy`, `pytest --cov=ferrix_search`
- [ ] Benchmarks re-run and `eval/results.json` updated (if retrieval/perf changed)
