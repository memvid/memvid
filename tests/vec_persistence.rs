//! Stored vectors survive commits, whatever kind of index holds them.
//!
//! Every commit rebuilds the vector index from the vectors already stored plus
//! the new ones. With 1000 or more vectors the index is HNSW (when built with
//! HNSW support), so these tests cross that size.

use memvid_core::{DoctorOptions, DoctorStatus, Memvid, PutManyOpts, PutOptions};
use tempfile::TempDir;

const DIMENSION: usize = 32;

/// Deterministic, well-separated embedding for document `i` (splitmix64).
fn embedding(i: usize) -> Vec<f32> {
    let mut state = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..DIMENSION)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn options(uri: Option<String>) -> PutOptions {
    PutOptions {
        uri,
        // Vector search only: skip the per-put Tantivy commit and enrichment.
        instant_index: false,
        auto_tag: false,
        extract_dates: false,
        extract_triplets: false,
        ..Default::default()
    }
}

fn put_doc(mem: &mut Memvid, i: usize) {
    mem.put_with_embedding_and_options(
        format!("document {i}").as_bytes(),
        embedding(i),
        options(Some(format!("mv2://doc/{i}"))),
    )
    .unwrap();
}

/// Puts `count` documents in one batch and commits once.
fn create_with_vectors(path: &std::path::Path, count: usize) -> Memvid {
    let mut mem = Memvid::create(path).unwrap();
    mem.begin_batch(PutManyOpts::default()).unwrap();
    for i in 0..count {
        put_doc(&mut mem, i);
    }
    mem.end_batch().unwrap();
    mem.commit().unwrap();
    mem
}

/// Every stored vector is still there and is its own nearest neighbour.
fn assert_all_vectors_found(mem: &mut Memvid, count: usize) {
    assert_eq!(mem.stats().unwrap().vector_count, count as u64);
    for i in 0..count {
        let hits = mem.search_vec(&embedding(i), 1).unwrap();
        assert_eq!(hits.len(), 1, "no hit for document {i}");
        assert_eq!(
            mem.frame_by_id(hits[0].frame_id).unwrap().uri,
            Some(format!("mv2://doc/{i}")),
            "wrong nearest frame for document {i}"
        );
        assert!(hits[0].distance < 1e-3);
    }
}

/// Separate puts keep every vector across the auto-checkpoints that fill the
/// index and across commits made after it has grown past the HNSW threshold.
#[test]
fn separate_puts_and_commits_keep_all_vectors() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("separate_puts.mv2");
    let threshold = 1000;
    let count = threshold + 10;

    {
        let mut mem = Memvid::create(&path).unwrap();
        // No batch: the WAL auto-checkpoints (commits) along the way.
        for i in 0..threshold {
            put_doc(&mut mem, i);
        }
        mem.commit().unwrap();
        // Each of these commits rebuilds the index from the stored vectors.
        for i in threshold..count {
            put_doc(&mut mem, i);
            mem.commit().unwrap();
        }
        assert_all_vectors_found(&mut mem, count);
    }

    let mut mem = Memvid::open(&path).unwrap();
    assert_all_vectors_found(&mut mem, count);
}

/// A commit that adds a frame without an embedding still rebuilds the vector
/// index, and must keep the vectors already stored.
#[test]
fn commit_without_new_vectors_keeps_all_vectors() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("commit_no_embedding.mv2");
    let count = 1000;

    {
        let mut mem = create_with_vectors(&path, count);
        assert_all_vectors_found(&mut mem, count);

        mem.put_bytes_with_options(b"plain text without an embedding", options(None))
            .unwrap();
        mem.commit().unwrap();
        assert_all_vectors_found(&mut mem, count);
    }

    let mut mem = Memvid::open(&path).unwrap();
    assert_all_vectors_found(&mut mem, count);
}

/// The doctor compares the stored vector count with the index; a healthy HNSW
/// index must not be reported as corrupt and rebuilt without its vectors.
#[test]
fn doctor_keeps_all_vectors() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("doctor.mv2");
    let count = 1000;

    drop(create_with_vectors(&path, count));

    let report = Memvid::doctor(&path, DoctorOptions::default()).unwrap();
    assert_eq!(
        report.status,
        DoctorStatus::Clean,
        "{:?}",
        report.plan.findings
    );

    let mut mem = Memvid::open(&path).unwrap();
    assert_all_vectors_found(&mut mem, count);
}
