# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability (such as unsafe memory handling in `mmap`/`simd` blocks, segment parser panics on crafted inputs, or WAL corruption bypasses), please do **not** open a public issue.

Open a private GitHub Security Advisory on `PSukeshKr/ferrix-search` with:
- Steps to reproduce or a minimal crashing byte sequence / segment input
- Affected commit or release tag
- Expected vs. actual behavior

## Supported Versions
Only the latest tagged release on `main` receives security fixes.

## Hardening Notes
- `ferrix-core` has zero runtime third-party dependencies.
- All `FRXS` segments validate magic bytes, version, bounds, and IEEE CRC32 before exposing data.
- All WAL frames verify CRC32 before replay; torn or corrupted tail frames are cleanly truncated.
- Python dependencies are audited in CI via `pip-audit` (warn-only for transitive CVEs).
