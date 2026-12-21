//! Node-wide decoupled Engram Host Engine (`keel-engram-host`).
//!
//! Holds the single Host RAM copy of the model's n-gram embedding tables
//! (0 GPU VRAM, 0 per-replica Host RAM duplication) and serves concurrent Master / Replica
//! clients via zero-copy `EngramStaging` `memfd` buffers.

pub mod client;
pub mod component;
mod ext;
pub mod hash;
pub mod protocol;
pub mod server;
pub mod table;

pub use client::{EngramHostClient, PendingLookup};
pub use component::{ENGRAM_RECORD272_PURPOSE_PREFIX, EngramComponent, schemas};
pub use ext::{EngramRowFormat, STEP_ENGRAM_REF_BYTES, StepEngramRef};
pub use hash::{DEAD_ID, EngramHasher, EngramLayoutConfig, find_next_prime, is_prime};
pub use protocol::{
    EngramCapabilities, ExportedLayerDesc, LookupReply, LookupRequest, TableExportLayout,
};
pub use server::{EngramHostServer, serve_connection};
pub use table::{
    ENGRAM_PAGE_BYTES, ENGRAM_RECORD272_BYTES, ENGRAM_RECORDS_PER_PAGE, EngramTableStore,
    ExportedShmLayer, LayerTable, pack_record272_row, packed_record272_bytes, record272_offset,
};

#[cfg(test)]
mod tests {
    use std::os::fd::AsFd;
    use std::sync::Arc;

    use keel_engine_protocol::{BufferId, SharedMapping};

    use super::{
        ENGRAM_RECORD272_BYTES, ENGRAM_RECORDS_PER_PAGE, EngramHasher, EngramHostClient,
        EngramHostServer, EngramLayoutConfig, EngramRowFormat, EngramTableStore, TableExportLayout,
        is_prime, pack_record272_row, packed_record272_bytes, record272_offset,
    };

    fn mini_engram_config() -> EngramLayoutConfig {
        EngramLayoutConfig {
            layer_ids: vec![1, 3],
            num_embeddings: vec![2048, 2048],
            max_ngram_size: 4,
            n_heads: 2,
            head_dim: 64,
            engram_vocab_size: 200,
            compressed_vocab_size: 128,
            pad_token_id: 0,
            dead_token_ids: vec![129264],
            token_map: (0..256).map(|i| i % 128).collect(),
            multipliers: vec![vec![11, 23, 37, 53], vec![13, 29, 41, 59]],
        }
    }

    #[test]
    fn rejects_unrepresentable_engram_dimensions_before_allocation() {
        let mut cfg = mini_engram_config();
        cfg.n_heads = usize::MAX;
        assert!(EngramHasher::from_config(cfg).is_err());
        let mut cfg = mini_engram_config();
        cfg.head_dim = 65536;
        assert!(EngramHasher::from_config(cfg).is_err());
        let mut cfg = mini_engram_config();
        cfg.engram_vocab_size = usize::MAX;
        assert!(EngramHasher::from_config(cfg).is_err());
    }

    #[test]
    fn invalid_batch_partitions_and_positions_leave_staging_untouched() {
        let hasher = EngramHasher::from_config(mini_engram_config()).unwrap();
        let store = EngramTableStore::synthetic(hasher, 2);
        let mut rows = [0x55; 4096];
        let mut mask = [0x55; 3];
        for (starts, positions) in [
            ([4, 1, 3], [0, 1, 2]),
            ([0, 4, 3], [0, 1, 2]),
            ([0, 1, 2], [0, 1, 2]),
            ([0, 1, 3], [0, 0, 2]),
            ([0, 1, 3], [1 << 63, 0, 1]),
        ] {
            assert!(
                store
                    .gather_batch_into(
                        EngramRowFormat::PackedFp8E8m0,
                        &starts,
                        &positions,
                        &[-1; 6],
                        &[1, 2, 3],
                        &mut rows,
                        &mut mask,
                    )
                    .is_err()
            );
            assert_eq!(mask, [0x55; 3]);
            assert_eq!(rows, [0x55; 4096]);
        }
    }

    #[test]
    fn prime_buckets_and_hash_dead_token_blocking() {
        let hasher = EngramHasher::from_config(mini_engram_config()).unwrap();
        assert_eq!(hasher.n_hash_cols, 6); // (4 - 1) * 2
        assert_eq!(hasher.lookback_depth, 3);
        // All primes across all layers and heads must be strictly distinct and prime.
        let mut all_primes = std::collections::HashSet::new();
        for lp in &hasher.primes {
            for &p in lp {
                assert!(is_prime(p as u64));
                assert!(all_primes.insert(p));
            }
        }

        // Token at pos 1 following a dead image token at pos 0 must fall back to pad_id for 2-gram.
        let tokens = [129264u32, 42, 43];
        let lookback = [-1i32; 3];
        let mut rows_after_dead = vec![0u32; 6];
        hasher.hash_token_layer(0, 0, 1, 0, 1, &tokens, &lookback, &mut rows_after_dead);

        let tokens_pad = [0u32, 42, 43];
        let mut rows_after_pad = vec![0u32; 6];
        hasher.hash_token_layer(0, 0, 1, 0, 1, &tokens_pad, &lookback, &mut rows_after_pad);
        assert_eq!(rows_after_dead, rows_after_pad);
    }

    #[test]
    fn shutdown_joins_live_clients_and_preserves_a_replacement_socket() {
        let hasher = EngramHasher::from_config(mini_engram_config()).unwrap();
        let store = Arc::new(EngramTableStore::synthetic(hasher, 2));
        let uds =
            std::env::temp_dir().join(format!("keel-engram-stop-{}.sock", std::process::id()));
        let server = EngramHostServer::start(&uds, store.clone()).unwrap();
        assert!(EngramHostServer::start(&uds, store.clone()).is_err());
        let mut idle = EngramHostClient::connect(&uds).unwrap();
        std::fs::remove_file(&uds).unwrap();
        let replacement = EngramHostServer::start(&uds, store.clone()).unwrap();
        server.stop();
        assert!(idle.detach_staging(BufferId(1)).is_err());
        EngramHostClient::connect(&uds).unwrap().shutdown().unwrap();
        replacement.stop();
        assert_eq!(Arc::strong_count(&store), 1);
        assert!(!uds.exists());
    }

    #[test]
    fn single_host_server_serves_two_concurrent_replicas_zero_copy() {
        let hasher = EngramHasher::from_config(mini_engram_config()).unwrap();
        let store = Arc::new(EngramTableStore::synthetic(hasher, 2));
        let uds =
            std::env::temp_dir().join(format!("keel-engram-test-{}.sock", std::process::id()));
        let server = EngramHostServer::start(&uds, store.clone()).unwrap();

        let mut c1 = EngramHostClient::connect(&uds).unwrap();
        let mut c2 = EngramHostClient::connect(&uds).unwrap();
        assert_eq!(c1.capabilities().layer_ids, vec![1, 3]);
        assert_eq!(
            c2.capabilities().total_table_bytes,
            store.total_table_bytes()
        );

        let (map1, fd1) = SharedMapping::create(c"engram-stage-1", 1 << 20).unwrap();
        let (map2, fd2) = SharedMapping::create(c"engram-stage-2", 1 << 20).unwrap();
        c1.attach_staging(BufferId(1), map1.len() as u64, fd1.as_fd())
            .unwrap();
        c2.attach_staging(BufferId(2), map2.len() as u64, fd2.as_fd())
            .unwrap();

        let ref1 = c1
            .lookup_into_staging(
                BufferId(1),
                EngramRowFormat::PackedFp8E8m0,
                0,
                512 * 1024,
                vec![0, 4],
                vec![0, 1, 2, 3],
                vec![-1, -1, -1],
                vec![10, 11, 129264, 13],
            )
            .unwrap();
        let ref2 = c2
            .lookup_into_staging(
                BufferId(2),
                EngramRowFormat::Bf16,
                0,
                512 * 1024,
                vec![0, 4],
                vec![0, 1, 2, 3],
                vec![-1, -1, -1],
                vec![10, 11, 129264, 13],
            )
            .unwrap();

        assert_eq!(ref1.rows_byte_len, (2 * 4 * 6 * (64 + 2)) as u64);
        assert_eq!(ref2.rows_byte_len, (2 * 4 * 6 * (64 * 2)) as u64);
        // Token index 2 is dead image token 129264 -> mask must be [1, 1, 0, 1].
        let mask1 = unsafe { std::slice::from_raw_parts(map1.ptr().as_ptr().add(512 * 1024), 4) };
        assert_eq!(mask1, &[1, 1, 0, 1]);

        c1.shutdown().unwrap();
        c2.shutdown().unwrap();
        server.stop();
    }

    #[test]
    fn default_multipliers_match_numpy_pcg64_exact() {
        let m129280 = super::hash::default_multipliers(&[0, 1, 2, 15, 27, 60], 4, 129280);
        assert_eq!(
            m129280[0],
            vec![45443491765071, 19247704452697, 2923221340691, 1179150149823]
        );
        assert_eq!(
            m129280[1],
            vec![
                58737837727525,
                3709723095905,
                27562777300965,
                56710653182447
            ]
        );
        assert_eq!(
            m129280[2],
            vec![
                58642312736175,
                28435146343417,
                17359024821955,
                54746300285445
            ]
        );
        assert_eq!(
            m129280[3],
            vec![
                22166238923025,
                42939128327945,
                41336139856257,
                25248353063959
            ]
        );
        assert_eq!(
            m129280[4],
            vec![
                4903343745703,
                34567362920655,
                39770188891891,
                16348904121975
            ]
        );
        assert_eq!(
            m129280[5],
            vec![
                35184450437243,
                39579450674215,
                55666937272973,
                8033100266727
            ]
        );

        let m1000 = super::hash::default_multipliers(&[0, 1, 15], 4, 1000);
        assert_eq!(
            m1000[0],
            vec![
                5874934615388535,
                2488343231644625,
                377914054924497,
                152440531369163
            ]
        );
        assert_eq!(
            m1000[1],
            vec![
                7593627661414631,
                479593001838623,
                3563315849468963,
                7331553243427023
            ]
        );
        assert_eq!(
            m1000[2],
            vec![
                2865651367968763,
                5551170510236881,
                5343936160617101,
                3264107084108719
            ]
        );
    }

    #[test]
    fn server_rejects_cross_slot_overflow_without_clobbering_neighbor_slot() {
        let hasher = EngramHasher::from_config(mini_engram_config()).unwrap();
        let store = Arc::new(EngramTableStore::synthetic(hasher, 2));
        let uds = std::env::temp_dir().join(format!(
            "keel-engram-slot-bound-{}.sock",
            std::process::id()
        ));
        let server = EngramHostServer::start(&uds, store).unwrap();

        let mut client = EngramHostClient::connect(&uds).unwrap();
        // Two ring slots of 4096 bytes each.
        // Per token (2 layers * 6 cols * 66 bytes) = 792 bytes.
        // 4 tokens = 3168 bytes (fits in slot 0 with 64-byte mask);
        // 6 tokens = 4752 bytes (exceeds 4096-byte slot 0 and would clobber slot 1).
        let slot_stride = 4096usize;
        let total = slot_stride * 2;
        let (map, fd) = SharedMapping::create(c"engram-slot-guard", total).unwrap();
        // Fill slot 1 with sentinel bytes to prove a rejected slot-0 write never touches it.
        unsafe {
            std::slice::from_raw_parts_mut(map.ptr().as_ptr().add(slot_stride), slot_stride)
                .fill(0xA5);
        }

        client
            .attach_staging_with_stride(
                BufferId(1),
                total as u64,
                Some(slot_stride as u64),
                fd.as_fd(),
            )
            .unwrap();

        // Valid write strictly inside slot 0 succeeds.
        client
            .lookup_into_staging(
                BufferId(1),
                EngramRowFormat::PackedFp8E8m0,
                64,
                0,
                vec![0, 4],
                vec![0, 1, 2, 3],
                vec![-1, -1, -1],
                vec![1, 2, 3, 4],
            )
            .unwrap();

        // Write starting in slot 0 that would spill into slot 1 must fail with out-of-bounds.
        let err = client
            .lookup_into_staging(
                BufferId(1),
                EngramRowFormat::PackedFp8E8m0,
                64,
                0,
                vec![0, 6],
                vec![0, 1, 2, 3, 4, 5],
                vec![-1, -1, -1],
                vec![1, 2, 3, 4, 5, 6],
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("status=2"),
            "unexpected error: {err}"
        );

        // Cross-slot split (mask in slot 0, rows in slot 1) must also fail.
        let err2 = client
            .lookup_into_staging(
                BufferId(1),
                EngramRowFormat::PackedFp8E8m0,
                slot_stride as u64,
                0,
                vec![0, 1],
                vec![0],
                vec![-1, -1, -1],
                vec![1],
            )
            .unwrap_err();
        assert!(
            err2.to_string().contains("status=2"),
            "unexpected error: {err2}"
        );

        // Slot 1 sentinel bytes must be completely untouched.
        let slot1 =
            unsafe { std::slice::from_raw_parts(map.ptr().as_ptr().add(slot_stride), slot_stride) };
        assert!(slot1.iter().all(|&b| b == 0xA5));

        client.shutdown().unwrap();
        server.stop();
    }

    #[test]
    fn pipelined_nonblocking_lookups_and_record272_shm_export() {
        let cfg = EngramLayoutConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![2048, 2048],
            max_ngram_size: 4,
            n_heads: 2,
            head_dim: 256,
            engram_vocab_size: 200,
            compressed_vocab_size: 128,
            pad_token_id: 0,
            dead_token_ids: vec![129264],
            token_map: (0..256).map(|i| i % 128).collect(),
            multipliers: vec![vec![11, 23, 37, 53], vec![13, 29, 41, 59]],
        };
        let hasher = EngramHasher::from_config(cfg).unwrap();
        let store = Arc::new(EngramTableStore::synthetic(hasher, 4));
        let uds = std::env::temp_dir().join(format!(
            "keel-engram-pipe-export-{}.sock",
            std::process::id()
        ));
        let server = EngramHostServer::start(&uds, store.clone()).unwrap();

        let mut client = EngramHostClient::connect(&uds).unwrap();
        let slot_stride = 256 * 1024usize;
        let (map, fd) = SharedMapping::create(c"engram-pipe-stage", slot_stride * 2).unwrap();
        client
            .attach_staging_with_stride(
                BufferId(1),
                (slot_stride * 2) as u64,
                Some(slot_stride as u64),
                fd.as_fd(),
            )
            .unwrap();

        // Pipeline 2 lookups back-to-back into separate staging slots without waiting between them.
        let p0 = client
            .submit_lookup(
                BufferId(1),
                EngramRowFormat::PackedFp8E8m0,
                64,
                0,
                vec![0, 4],
                vec![0, 1, 2, 3],
                vec![-1, -1, -1],
                vec![10, 11, 12, 13],
            )
            .unwrap();
        let p1 = client
            .submit_lookup(
                BufferId(1),
                EngramRowFormat::PackedFp8E8m0,
                slot_stride as u64 + 64,
                slot_stride as u64,
                vec![0, 4],
                vec![4, 5, 6, 7],
                vec![13, 12, 11],
                vec![14, 15, 16, 17],
            )
            .unwrap();
        assert_eq!(client.in_flight_lookups(), 2);
        assert_eq!(
            client.detach_staging(BufferId(1)).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );

        let r0 = client.recv_next_lookup_reply().unwrap();
        let mut short = r0;
        short.rows_byte_len -= 1;
        assert!(client.finish_lookup(p0, short).is_err());
        let ref0 = client.finish_lookup(p0, r0).unwrap();
        let r1 = client.recv_next_lookup_reply().unwrap();
        let ref1 = client.finish_lookup(p1, r1).unwrap();
        assert_eq!(client.in_flight_lookups(), 0);
        assert_eq!(ref0.rows_byte_len, (2 * 4 * 6 * (256 + 8)) as u64);
        assert_eq!(ref1.rows_byte_len, (2 * 4 * 6 * (256 + 8)) as u64);

        // Verify read-only sealed 272 B SHM table export matching the Record272 layout.
        let exported = client.export_tables(TableExportLayout::Record272).unwrap();
        assert_eq!(exported.len(), 2);
        let (mut layers, mut fds): (Vec<_>, Vec<_>) = exported
            .iter()
            .map(|(layer, fd)| (layer.clone(), fd.try_clone().unwrap()))
            .unzip();
        layers.swap(0, 1);
        assert!(client.validate_tables(&layers, &fds).is_err());
        layers.swap(0, 1);
        layers[0].byte_len -= 1;
        assert!(client.validate_tables(&layers, &fds).is_err());
        layers[0].byte_len += 1;
        fds[0] = fd.try_clone().unwrap();
        assert!(client.validate_tables(&layers, &fds).is_err());
        for (layer_idx, (desc, layer_fd)) in exported.iter().enumerate() {
            assert_eq!(desc.record_bytes, ENGRAM_RECORD272_BYTES as u16);
            assert_eq!(desc.records_per_page, ENGRAM_RECORDS_PER_PAGE as u16);
            assert_eq!(
                desc.byte_len as usize,
                packed_record272_bytes(desc.num_embeddings as usize)
            );
            // Verify F_SEAL_WRITE seal is set on the exported fd.
            let seals = unsafe {
                libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(layer_fd), libc::F_GET_SEALS)
            };
            assert_ne!(
                seals & libc::F_SEAL_WRITE,
                0,
                "exported table fd must be sealed read-only"
            );
            // Map read-only and verify row 0 and row 15 (start of page 1) match pack_record272_row.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    desc.byte_len as usize,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    std::os::fd::AsRawFd::as_raw_fd(layer_fd),
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED);
            let slice =
                unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), desc.byte_len as usize) };
            for row in [0usize, 14, 15, 2047] {
                let mut expected = [0u8; ENGRAM_RECORD272_BYTES];
                pack_record272_row(
                    store.layers[layer_idx].weight_row(row),
                    store.layers[layer_idx].scale_row(row),
                    &mut expected,
                );
                let off = record272_offset(row);
                assert_eq!(&slice[off..off + ENGRAM_RECORD272_BYTES], &expected);
                assert_eq!(&slice[off + 264..off + 272], &[0u8; 8]);
            }
            unsafe { libc::munmap(ptr, desc.byte_len as usize) };
        }
        drop(map);
        client.shutdown().unwrap();
        server.stop();
    }

    #[test]
    #[ignore]
    fn bench_persistent_pool_vs_scoped_threads() {
        use std::time::Instant;

        let cfg = EngramLayoutConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![65536, 65536],
            max_ngram_size: 4,
            n_heads: 8,
            head_dim: 256,
            engram_vocab_size: 2048,
            compressed_vocab_size: 1024,
            pad_token_id: 0,
            dead_token_ids: vec![129264],
            token_map: (0..4096).map(|i| i % 1024).collect(),
            multipliers: Vec::new(),
        };
        let hasher = EngramHasher::from_config(cfg).unwrap();
        let threads = 16usize;
        let store = EngramTableStore::synthetic(hasher, threads);
        let n_hash_cols = store.hasher.n_hash_cols;
        let head_dim = store.hasher.head_dim;
        let bytes_per_head = EngramRowFormat::PackedFp8E8m0.bytes_per_head(head_dim);
        let token_stride = n_hash_cols * bytes_per_head;

        for &num_tokens in &[16usize, 32, 64, 256] {
            let query_starts = vec![0u32, num_tokens as u32];
            let positions: Vec<u64> = (0..num_tokens as u64).collect();
            let lookback = vec![-1i32; 3];
            let tokens: Vec<u32> = (0..num_tokens as u32)
                .map(|i| (i * 31 + 7) % 4096)
                .collect();
            let layer_stride = num_tokens * token_stride;
            let total_bytes = store.layers.len() * layer_stride;
            let mut rows_pool = vec![0u8; total_bytes];
            let mut mask_pool = vec![0u8; num_tokens];
            let mut rows_scoped = vec![0u8; total_bytes];

            // Warmup persistent pool.
            for _ in 0..20 {
                store
                    .gather_batch_into(
                        EngramRowFormat::PackedFp8E8m0,
                        &query_starts,
                        &positions,
                        &lookback,
                        &tokens,
                        &mut rows_pool,
                        &mut mask_pool,
                    )
                    .unwrap();
            }

            let iters = 300usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                store
                    .gather_batch_into(
                        EngramRowFormat::PackedFp8E8m0,
                        &query_starts,
                        &positions,
                        &lookback,
                        &tokens,
                        &mut rows_pool,
                        &mut mask_pool,
                    )
                    .unwrap();
            }
            let pool_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // Paired baseline: per-call `std::thread::scope` (matching prior table.rs behavior).
            let t1 = Instant::now();
            for _ in 0..iters {
                let layer_chunks: Vec<&mut [u8]> = rows_scoped.chunks_mut(layer_stride).collect();
                if num_tokens < 32 {
                    for (layer_idx, layer_buf) in layer_chunks.into_iter().enumerate() {
                        let table = &store.layers[layer_idx];
                        let mut row_ids = vec![0u32; n_hash_cols];
                        for tok_idx in 0..num_tokens {
                            store.hasher.hash_token_layer(
                                layer_idx,
                                0,
                                tok_idx,
                                0,
                                tok_idx as i64,
                                &tokens,
                                &lookback,
                                &mut row_ids,
                            );
                            let dst_tok = &mut layer_buf
                                [tok_idx * token_stride..(tok_idx + 1) * token_stride];
                            for (col, &rid) in row_ids.iter().enumerate() {
                                let dst_head =
                                    &mut dst_tok[col * bytes_per_head..(col + 1) * bytes_per_head];
                                dst_head[..head_dim]
                                    .copy_from_slice(table.weight_row(rid as usize));
                                dst_head[head_dim..].copy_from_slice(table.scale_row(rid as usize));
                            }
                        }
                    }
                } else {
                    let chunk_toks = num_tokens.div_ceil(threads);
                    std::thread::scope(|scope| {
                        for (layer_idx, layer_buf) in layer_chunks.into_iter().enumerate() {
                            let mut remaining = layer_buf;
                            let mut t_off = 0usize;
                            while t_off < num_tokens {
                                let count = chunk_toks.min(num_tokens - t_off);
                                let (head, tail) = remaining.split_at_mut(count * token_stride);
                                remaining = tail;
                                let t_start = t_off;
                                let t_end = t_off + count;
                                t_off = t_end;
                                let table = &store.layers[layer_idx];
                                let hasher = &store.hasher;
                                let tokens_ref = &tokens;
                                let lookback_ref = &lookback;
                                scope.spawn(move || {
                                    let mut row_ids = vec![0u32; n_hash_cols];
                                    for (local_i, tok_idx) in (t_start..t_end).enumerate() {
                                        hasher.hash_token_layer(
                                            layer_idx,
                                            0,
                                            tok_idx,
                                            0,
                                            tok_idx as i64,
                                            tokens_ref,
                                            lookback_ref,
                                            &mut row_ids,
                                        );
                                        let dst_tok = &mut head
                                            [local_i * token_stride..(local_i + 1) * token_stride];
                                        for (col, &rid) in row_ids.iter().enumerate() {
                                            let dst_head = &mut dst_tok
                                                [col * bytes_per_head..(col + 1) * bytes_per_head];
                                            dst_head[..head_dim]
                                                .copy_from_slice(table.weight_row(rid as usize));
                                            dst_head[head_dim..]
                                                .copy_from_slice(table.scale_row(rid as usize));
                                        }
                                    }
                                });
                            }
                        }
                    });
                }
            }
            let scoped_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_eq!(rows_pool, rows_scoped, "pool output must be bit-exact");
            println!(
                "ENGRAM_BENCH tokens={num_tokens:3} threads={threads} scoped_us={scoped_us:7.2} pool_us={pool_us:7.2} speedup={:.2}x",
                scoped_us / pool_us
            );
        }
    }
}
