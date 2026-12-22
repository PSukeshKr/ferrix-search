from pathlib import Path

from ferrix_search import FerrixEngine


def test_wal_persistence_checkpoint_and_byte_identical_reload(tmp_path: Path) -> None:
    idx_dir = tmp_path / "idx"
    eng = FerrixEngine.open(str(idx_dir), dim=4, quantization="sq8", sync_wal=False)
    eng.upsert("d1", "rust hybrid search engine", [1.0, 0.0, 0.0, 0.0])
    eng.upsert("d2", "python bindings with pyo3", [0.0, 1.0, 0.0, 0.0])
    eng.upsert("d3", "memory mapped segment wal recovery", [0.0, 0.0, 1.0, 0.0])
    eng.delete("d2")
    del eng

    # Reopen directly from WAL before checkpointing
    reopened = FerrixEngine.open(str(idx_dir), dim=4, quantization="sq8", sync_wal=False)
    assert reopened.live_doc_ids() == ["d1", "d3"]
    hybrid_hits = reopened.search_hybrid("rust search", [1.0, 0.0, 0.0, 0.0], top_k=2)
    assert hybrid_hits[0][0] == "d1"

    # Checkpoint writes atomic immutable segment and truncates WAL
    written = reopened.checkpoint()
    assert written > 0
    seg_bytes_1 = (idx_dir / "segment.frxs").read_bytes()
    assert (idx_dir / "wal.log").stat().st_size == 0
    del reopened

    # Reload and re-checkpoint -> byte-identical segment
    reloaded = FerrixEngine.open(str(idx_dir), dim=4, quantization="sq8", sync_wal=False)
    reloaded.checkpoint()
    seg_bytes_2 = (idx_dir / "segment.frxs").read_bytes()
    assert seg_bytes_1 == seg_bytes_2


def test_standalone_segment_save_and_mmap_load(tmp_path: Path) -> None:
    seg_path = tmp_path / "standalone.frxs"
    eng = FerrixEngine.build_bulk(
        doc_ids=["a", "b", "c"],
        texts=["cat dog", "dog bird", "rust cargo"],
        vectors_flat=[1.0, 0.0, 0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 1.0],
        dim=3,
        quantization="f32",
    )
    eng.save_segment(str(seg_path))
    loaded = FerrixEngine.load_segment(str(seg_path))
    assert loaded.live_doc_ids() == ["a", "b", "c"]
    assert loaded.search_bm25("rust", top_k=1)[0][0] == "c"
