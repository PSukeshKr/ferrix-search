use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use ferrix_core::codec::{decode_postings, decode_vbyte, encode_postings, encode_vbyte};
use ferrix_core::engine::{EngineConfig, HybridEngine};
use ferrix_core::hnsw::{HnswConfig, QuantMode};
use ferrix_core::quantize::Sq8Quantizer;
use ferrix_core::segment::SegmentData;
use ferrix_core::simd::{
    dot_f32, dot_f32_scalar, dot_f32_u8, dot_f32_u8_scalar, dot_i8, dot_i8_scalar, l2_sq_f32,
    l2_sq_f32_scalar,
};
use ferrix_core::wal::{encode_frame, replay_bytes, WalOp};
use proptest::prelude::*;

fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tid = format!("{:?}", thread::current().id())
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>();
    let dir = std::env::temp_dir().join(format!("ferrix_{prefix}_{nanos}_{tid}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn vbyte_roundtrip(val in any::<u32>()) {
        let mut buf = Vec::new();
        encode_vbyte(val, &mut buf);
        let mut cursor = 0;
        let out = decode_vbyte(&buf, &mut cursor).unwrap();
        prop_assert_eq!(out, val);
        prop_assert_eq!(cursor, buf.len());
    }

    #[test]
    fn delta_vbyte_postings_roundtrip(
        gaps in prop::collection::vec(1u32..5000, 1..64),
        tfs in prop::collection::vec(1u32..200, 1..64),
    ) {
        let len = gaps.len().min(tfs.len());
        let mut postings = Vec::with_capacity(len);
        let mut doc = 0u32;
        for i in 0..len {
            doc = doc.saturating_add(gaps[i]);
            postings.push((doc, tfs[i]));
        }
        let mut buf = Vec::new();
        encode_postings(&postings, &mut buf).unwrap();
        let decoded = decode_postings(&buf, postings.len()).unwrap();
        prop_assert_eq!(decoded, postings);
    }

    #[test]
    fn simd_matches_scalar_arbitrary_dims(
        dim in 1usize..160,
        seed in any::<u64>(),
    ) {
        let mut s = seed;
        let mut next_f = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (((z >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let a: Vec<f32> = (0..dim).map(|_| next_f()).collect();
        let b: Vec<f32> = (0..dim).map(|_| next_f()).collect();
        let u: Vec<u8> = (0..dim).map(|_| ((next_f() + 1.0) * 127.0) as u8).collect();
        let ia: Vec<i8> = (0..dim).map(|_| (next_f() * 127.0) as i8).collect();
        let ib: Vec<i8> = (0..dim).map(|_| (next_f() * 127.0) as i8).collect();

        let d_simd = dot_f32(&a, &b);
        let d_scal = dot_f32_scalar(&a, &b);
        prop_assert!((d_simd - d_scal).abs() < 1e-3, "dot diff: {} vs {}", d_simd, d_scal);

        let l_simd = l2_sq_f32(&a, &b);
        let l_scal = l2_sq_f32_scalar(&a, &b);
        prop_assert!((l_simd - l_scal).abs() < 1e-3, "l2 diff: {} vs {}", l_simd, l_scal);

        let u_simd = dot_f32_u8(&a, &u);
        let u_scal = dot_f32_u8_scalar(&a, &u);
        prop_assert!((u_simd - u_scal).abs() < 1e-1, "u8 diff: {} vs {}", u_simd, u_scal);

        prop_assert_eq!(dot_i8(&ia, &ib), dot_i8_scalar(&ia, &ib));
    }

    #[test]
    fn sq8_error_bounded_by_half_scale(
        values in prop::collection::vec(-1.0f32..1.0f32, 32..64),
    ) {
        let dim = 8usize;
        let rows = values.len() / dim;
        let trimmed = &values[..rows * dim];
        let qz = Sq8Quantizer::fit(trimmed, dim).unwrap();
        for r in 0..rows {
            let row = &trimmed[r * dim..(r + 1) * dim];
            let code = qz.encode(row).unwrap();
            let dec = qz.decode(&code);
            for j in 0..dim {
                let bound = qz.scales[j] * 0.5 + 1e-5;
                prop_assert!((row[j] - dec[j]).abs() <= bound);
            }
        }
    }

    #[test]
    fn wal_crash_recovery_arbitrary_ops_and_tail_truncation(
        ops_raw in prop::collection::vec((0u8..3u8, 0u8..12u8), 1..25),
        cut_bytes in 1usize..40,
    ) {
        let dim = 4usize;
        let mut expected_live: BTreeSet<String> = BTreeSet::new();
        let mut wal_bytes = Vec::new();
        let mut valid_ops = Vec::new();

        for (idx, (kind, key)) in ops_raw.into_iter().enumerate() {
            let doc_id = format!("doc-{key}");
            let op = if kind < 2 {
                expected_live.insert(doc_id.clone());
                WalOp::Upsert {
                    doc_id,
                    text: format!("term{key} shared idx{idx}"),
                    vector: vec![(key as f32 + 1.0) * 0.1, 0.2, 0.3, 0.4],
                }
            } else {
                expected_live.remove(&doc_id);
                WalOp::Delete { doc_id }
            };
            wal_bytes.extend_from_slice(&encode_frame(&op));
            valid_ops.push(op);
        }

        let clean_len = wal_bytes.len();
        // Append a torn partial tail frame.
        let extra = encode_frame(&WalOp::Upsert {
            doc_id: "torn".into(),
            text: "never committed".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
        });
        let take = cut_bytes.min(extra.len() - 1);
        wal_bytes.extend_from_slice(&extra[..take]);

        let (recovered, recovered_bytes) = replay_bytes(&wal_bytes);
        prop_assert_eq!(recovered_bytes, clean_len);
        prop_assert_eq!(recovered.len(), valid_ops.len());

        // Write torn WAL to disk, open HybridEngine, verify exact recovered state.
        let dir = unique_temp_dir("wal_prop");
        std::fs::write(dir.join("wal.log"), &wal_bytes).unwrap();
        let mut cfg = EngineConfig::new(dim);
        cfg.sync_wal = false;
        let engine = HybridEngine::open(&dir, cfg).unwrap();
        let live: BTreeSet<String> = engine.live_doc_ids().into_iter().collect();
        prop_assert_eq!(live, expected_live);

        // Checkpoint and verify byte-identical reload across restart.
        engine.checkpoint().unwrap();
        let seg_bytes_1 = std::fs::read(dir.join("segment.frxs")).unwrap();
        drop(engine);

        let reloaded = HybridEngine::open(&dir, cfg).unwrap();
        reloaded.checkpoint().unwrap();
        let seg_bytes_2 = std::fs::read(dir.join("segment.frxs")).unwrap();
        prop_assert_eq!(seg_bytes_1, seg_bytes_2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn segment_mmap_reload_is_byte_identical_f32_and_sq8() {
    let dir = unique_temp_dir("seg_byte_id");
    let dim = 16;
    let doc_ids: Vec<String> = (0..40).map(|i| format!("d{i:03}")).collect();
    let doc_texts: Vec<String> = (0..40)
        .map(|i| format!("document {i} rust hybrid search bm25 hnsw group{}", i % 5))
        .collect();
    let vectors: Vec<f32> = (0..40 * dim).map(|i| ((i as f32) * 0.17).sin()).collect();

    for mode in [QuantMode::F32, QuantMode::Sq8] {
        let mut cfg = EngineConfig::new(dim);
        cfg.hnsw = HnswConfig {
            dim,
            m: 8,
            ef_construction: 64,
            ef_search: 32,
            seed: 7,
            quant_mode: mode,
        };
        let eng =
            HybridEngine::build_bulk(cfg, doc_ids.clone(), doc_texts.clone(), &vectors).unwrap();
        let seg_path = dir.join(format!("seg_{mode:?}.frxs"));
        eng.save_segment(&seg_path).unwrap();
        let disk_bytes = std::fs::read(&seg_path).unwrap();

        let reloaded = SegmentData::open_mmap(&seg_path).unwrap();
        let reserialized = reloaded.serialize();
        assert_eq!(disk_bytes, reserialized, "mode={mode:?} not byte-identical");

        // Verify corruption detection catches bit flips.
        let mut bad = disk_bytes.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0x01;
        let bad_path = dir.join(format!("bad_{mode:?}.frxs"));
        std::fs::write(&bad_path, &bad).unwrap();
        assert!(SegmentData::open_mmap(&bad_path).is_err());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_readers_and_writer_under_rwlock() {
    let dir = unique_temp_dir("rwlock");
    let dim = 8;
    let mut cfg = EngineConfig::new(dim);
    cfg.sync_wal = false;
    let engine = Arc::new(HybridEngine::open(&dir, cfg).unwrap());

    for i in 0..30 {
        let vec: Vec<f32> = (0..dim)
            .map(|j| ((i * dim + j) as f32 * 0.1).sin())
            .collect();
        engine
            .upsert(format!("init-{i}"), format!("search rust item {i}"), vec)
            .unwrap();
    }
    engine.checkpoint().unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _t in 0..4 {
        let e = Arc::clone(&engine);
        let s = Arc::clone(&stop);
        let st = Arc::clone(&started);
        handles.push(thread::spawn(move || {
            let q = vec![0.1f32; dim];
            let mut reads = 0usize;
            st.fetch_add(1, Ordering::Release);
            loop {
                let hits = e
                    .search_hybrid("search rust", &q, 5, Some(16), None)
                    .unwrap();
                assert!(!hits.is_empty());
                reads += 1;
                if s.load(Ordering::Relaxed) {
                    break;
                }
            }
            reads
        }));
    }

    while started.load(Ordering::Acquire) < 4 {
        thread::yield_now();
    }

    for i in 0..25 {
        let v: Vec<f32> = (0..dim).map(|j| ((i + j) as f32 * 0.2).cos()).collect();
        engine
            .upsert(format!("new-{i}"), format!("concurrent update rust {i}"), v)
            .unwrap();
        if i % 5 == 0 {
            engine.delete(format!("init-{i}")).unwrap();
        }
    }
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        assert!(h.join().unwrap() > 0);
    }

    let expected: BTreeMap<String, ()> = engine
        .live_doc_ids()
        .into_iter()
        .map(|id| (id, ()))
        .collect();
    assert!(expected.contains_key("new-24"));
    assert!(!expected.contains_key("init-0"));

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
