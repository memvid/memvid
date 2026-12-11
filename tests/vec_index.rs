//! Integration tests for the `vec_index` feature.
//! Tests: storing vectors from an external embedding provider and finding the
//! nearest frames, without ONNX Runtime or local embedding models.
#![cfg(feature = "vec_index")]

use memvid_core::vec::{VecIndex, VecIndexBuilder};
use memvid_core::{EmbeddingProvider, Memvid, PutManyOpts, PutOptions, Result};
use tempfile::TempDir;

/// Deterministic stand-in for an API embedding provider (no network, no model).
///
/// Each word is hashed into one of `dimension` buckets and the vector is
/// L2-normalized, so texts that share words end up close to each other.
struct StubEmbedder {
    dimension: usize,
}

impl EmbeddingProvider for StubEmbedder {
    fn kind(&self) -> &str {
        "stub"
    }

    fn model(&self) -> &str {
        "stub-hashed-words"
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let mut embedding = vec![0.0f32; self.dimension];
        for word in text.split_whitespace() {
            let word = word
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if word.is_empty() {
                continue;
            }
            // FNV-1a: stable across runs and platforms.
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for byte in word.bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
            embedding[(hash % self.dimension as u64) as usize] += 1.0;
        }
        let norm = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut embedding {
                *x /= norm;
            }
        }
        Ok(embedding)
    }
}

fn put_embedded(mem: &mut Memvid, embedder: &dyn EmbeddingProvider, uri: &str, text: &str) {
    let embedding = embedder.embed_text(text).unwrap();
    let opts = PutOptions {
        uri: Some(uri.to_string()),
        search_text: Some(text.to_string()),
        timestamp: Some(1700000000),
        // Vector search only: skip the per-put Tantivy commit and enrichment.
        instant_index: false,
        auto_tag: false,
        extract_dates: false,
        extract_triplets: false,
        ..Default::default()
    };
    mem.put_with_embedding_and_options(text.as_bytes(), embedding, opts)
        .unwrap();
}

fn uri_of(mem: &Memvid, frame_id: u64) -> Option<String> {
    mem.frame_by_id(frame_id).unwrap().uri
}

/// Vectors from a provider are stored in the .mv2 file and the nearest frames
/// are found, before and after reopening.
#[test]
fn stub_embeddings_find_nearest_frames() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("vec_index.mv2");
    let embedder = StubEmbedder { dimension: 256 };

    let docs = [
        (
            "mv2://physics/quantum",
            "Quantum mechanics describes the behavior of particles at the atomic scale",
        ),
        (
            "mv2://biology/cells",
            "Cells are the basic building blocks of all living organisms",
        ),
        (
            "mv2://chemistry/atoms",
            "Atoms combine to form molecules through chemical bonds",
        ),
        (
            "mv2://math/calculus",
            "Calculus studies continuous change and rates of change",
        ),
    ];

    {
        let mut mem = Memvid::create(&path).unwrap();
        for (uri, text) in docs {
            put_embedded(&mut mem, &embedder, uri, text);
        }
        mem.commit().unwrap();

        let stats = mem.stats().unwrap();
        assert!(stats.has_vec_index);
        assert_eq!(stats.vector_count, docs.len() as u64);
        assert_eq!(mem.vec_index_dimension(), Some(256));

        let query = "how do living cells build organisms";
        let query_embedding = embedder.embed_text(query).unwrap();
        let response = mem
            .vec_search_with_embedding(query, &query_embedding, 2, 200, None)
            .unwrap();
        assert_eq!(response.hits[0].uri, "mv2://biology/cells");
    }

    let mut mem = Memvid::open(&path).unwrap();
    let query_embedding = embedder
        .embed_text("particles at the atomic scale")
        .unwrap();
    let hits = mem.search_vec(&query_embedding, 2).unwrap();
    assert_eq!(
        uri_of(&mem, hits[0].frame_id).as_deref(),
        Some("mv2://physics/quantum")
    );
    assert!(hits[0].distance < hits[1].distance);
}

/// With 1000 or more vectors the index is built as HNSW, which `vec_index`
/// enables without the local embedding models.
#[test]
fn stub_embeddings_use_hnsw_index() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("vec_index_hnsw.mv2");
    let embedder = StubEmbedder { dimension: 128 };

    let count = 1200;
    let text_for = |i: usize| {
        format!(
            "record {i} alpha{} beta{} gamma{} delta{}",
            i % 7,
            i % 11,
            i % 13,
            i % 17
        )
    };

    // The public builder chooses HNSW at this size.
    let mut builder = VecIndexBuilder::new();
    for i in 0..count {
        builder.add_document(i as u64, embedder.embed_text(&text_for(i)).unwrap());
    }
    let artifact = builder.finish().unwrap();
    assert!(matches!(
        VecIndex::decode(&artifact.bytes).unwrap(),
        VecIndex::Hnsw(_)
    ));

    {
        let mut mem = Memvid::create(&path).unwrap();
        // Batch mode: no auto-checkpoint, so one commit builds the index from all vectors.
        mem.begin_batch(PutManyOpts::default()).unwrap();
        for i in 0..count {
            put_embedded(
                &mut mem,
                &embedder,
                &format!("mv2://stub/{i}"),
                &text_for(i),
            );
        }
        mem.end_batch().unwrap();
        mem.commit().unwrap();
        assert_eq!(mem.stats().unwrap().vector_count, count as u64);
    }

    let mut mem = Memvid::open(&path).unwrap();
    for probe in [0, 500, 999, 1199] {
        let query_embedding = embedder.embed_text(&text_for(probe)).unwrap();
        let hits = mem.search_vec(&query_embedding, 5).unwrap();
        assert_eq!(hits.len(), 5);
        assert_eq!(
            uri_of(&mem, hits[0].frame_id),
            Some(format!("mv2://stub/{probe}"))
        );
        assert!(hits[0].distance < 1e-3);
    }
}
