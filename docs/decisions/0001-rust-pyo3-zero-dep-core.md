# ADR 0001: Rust + PyO3 with a Zero-Dependency Core Crate

## Status
Accepted

## Context
The goal is to replace black-box retrieval libraries (`rank_bm25`, `faiss-cpu`) with transparent, memory-safe, systems-level implementations exposed to Python.

## Decision
Split the Cargo workspace into two crates:
- `ferrix-core`: **zero runtime Cargo dependencies** (`std` only, plus raw OS mmap syscalls and `std::arch::x86_64` AVX2 intrinsics). Only `proptest` appears under `[dev-dependencies]`.
- `ferrix-py`: thin PyO3 (`abi3-py39`) wrapper built with `maturin`, releasing the Python GIL (`py.allow_threads`) on build, checkpoint, and search paths.

## Consequences
- Every retrieval primitive is self-contained, auditable, and compiles fast with no transitive runtime CVEs in the engine core.
- Rust's borrow checker and `RwLock` eliminate data races across concurrent reader/writer tests.
- Trade-off: writing ~140 lines of cross-platform `mmap` FFI instead of pulling `memmap2` requires explicit CI coverage on Linux and local verification on Windows.
