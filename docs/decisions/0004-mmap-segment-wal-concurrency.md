# ADR 0004: Immutable `FRXS` mmap Segments, CRC-Framed WAL, and `RwLock`

## Status
Accepted

## Context
Hybrid search needs durable incremental updates, crash recovery against torn writes, fast cold-start reload, and concurrent Python readers.

## Decision
- **Segment format (`FRXS` v1):** Single immutable binary file with magic bytes, version, and IEEE CRC32 checksum over the payload. Written atomically (`write .tmp -> sync_all -> rename`). Raw document texts are stored inside the segment so checkpoint compaction rebuilds both BM25 and HNSW losslessly.
- **Read-only mmap:** Platform-native `CreateFileMappingW`/`MapViewOfFile` (Windows) and `mmap`/`munmap` (Unix). BM25 scoring reads posting list slices straight from mapped OS pages without copying them into a `Vec<u8>`.
- **WAL (`wal.log`):** Append-only frames `[len: u32][crc32: u32][op: u8][payload]`. On recovery, any truncated or CRC-mismatched tail frame stops replay and is truncated in-place while preserving every prior committed op.
- **Concurrency:** `std::sync::RwLock` wraps the immutable base segment + mutable WAL delta buffer, allowing parallel GIL-free reads with serialized writes and checkpoints.

## Consequences
- Checkpointing sorts live documents by external ID, producing **byte-identical** segment files after restart and compaction (verified via `proptest`).
- Trade-off: storing full doc text in the segment inflates segment size relative to a pure vector index like FAISS; in exchange, the engine is fully self-contained for lossless compaction and hybrid search.
