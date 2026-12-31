//! Cross-shard dense, routed and PLE scales in the same transaction.
use super::*;
use zerogravity_artifacts::{
    artifact::parse_gguf,
    codecs::{e4m3fn_to_f32, f16_to_f32, f32_to_f16_rne},
};
use zerogravity_core::accelerator::program::MatrixAxes;
use zerogravity_cpu::source::{GgufInput, project_gguf};

// Shrink a synthetic matrix in place, leaving the next aligned tensor intact.
fn retag<'a>(part: &'a mut [u8], name: &str, tag: u8) -> &'a mut [u8] {
    let info = parse_gguf(&mut std::io::Cursor::new(&*part), part.len() as u64).unwrap();
    let t = info.tensors.iter().find(|t| t.name == name).unwrap();
    assert!(matches!(t.shape.len(), 2 | 3));
    let at = part
        .windows(name.len())
        .position(|w| w == name.as_bytes())
        .unwrap();
    part[at + name.len() + 4 + 8 * t.shape.len()] = tag;
    &mut part[t.byte_offset as usize..][..t.byte_len as usize]
}

fn fp8(part: &mut [u8], name: &str, factors: &[f32]) {
    let data = retag(part, name, 43);
    let original = data.to_vec();
    let stride = original.len() / 4 / factors.len();
    assert_eq!(stride * factors.len() * 4, original.len());
    for (i, &b) in original.as_chunks::<4>().0.iter().enumerate() {
        let x = f32::from_le_bytes(b) / factors[i / stride];
        data[i] = (0..=255).find(|&code| e4m3fn_to_f32(code) == x).unwrap();
    }
}

#[test]
fn scaled_readout_and_trunk_replay_across_tiles() {
    let (path, store, host) = fixture("dense", 128 << 20);
    let stop = AtomicBool::new(false);
    let reserved = || host.arbiter.snapshot(&host.resource).unwrap().reserved;
    let bind = |pair: &[Vec<u8>; 2]| {
        TextSource::open(
            plan(&store, &host, pair).without_window_cache(),
            CONFIG,
            &hash(CONFIG),
            &stop,
        )
    };
    let reference = traversal::check(&bind(&parts(2, None)).unwrap());
    // 256-byte authentication chunks: 64 FP8 rows per tile, then 32.
    // Period three deliberately changes phase across that boundary.
    let factors: [f32; 96] = std::array::from_fn(|i| [0.5, 2., 4.][i % 3]);
    let expert = [0.5, 2., 4., 0.25];
    let channels: [f32; 128] = std::array::from_fn(|i| factors[i % 3]);
    let mut pair = split(
        43,
        Some((SCALE, 0.5)),
        CONFIG,
        &[
            ("output.scale", &[16], &factors[..16]),
            ("blk.0.attn_qkv_gate.scale", &[96], &factors),
            ("blk.2.indexer.k_proj.scale", &[1], &[0.5]),
            ("blk.0.ffn_gate_up_exps.scale", &[32, 4], &channels),
            ("blk.1.ffn_gate_exps.scale", &[4], &expert),
            ("blk.1.ffn_up_exps.scale", &[1], &[2.]),
            ("blk.1.ffn_down_exps.scale", &[4], &expert),
            ("blk.2.ffn_gate_up_exps.scale", &[1], &[0.5]),
        ],
    );
    let merged = "blk.0.attn_qkv_gate.weight";
    fp8(&mut pair[0], merged, &factors);
    fp8(&mut pair[0], "output.weight", &factors[..16]);
    retag(&mut pair[0], "blk.2.indexer.k_proj.weight", 8)[3] = 2;
    fp8(&mut pair[0], "blk.0.ffn_gate_up_exps.weight", &channels);
    fp8(&mut pair[0], "blk.1.ffn_gate_exps.weight", &expert);
    fp8(&mut pair[0], "blk.1.ffn_up_exps.weight", &[2.]);
    fp8(&mut pair[0], "blk.1.ffn_down_exps.weight", &expert);
    for block in retag(&mut pair[0], "blk.2.ffn_gate_up_exps.weight", 8).chunks_exact_mut(34) {
        if block[1] == 0x2c {
            block[1] = 0x30; // Q8_0 block scale 1/16 -> 1/8
        }
    }
    // Reimporting the fixture creates staging links and changes ctime.
    // Keep the newest descriptor stamps for retained reads.
    let other = bind(&pair).unwrap();
    let model = bind(&pair).unwrap();
    let source = model.source();
    let p = source.gguf_projection(merged).unwrap();
    assert!(project_gguf(other.source(), &p, &[1.; 64], &stop).is_err());
    drop(other);
    let baseline = reserved();
    assert_eq!(traversal::check(&model), reference);
    assert_eq!(reserved(), baseline);
    assert!(source.gguf_projection(lookup::WEIGHT).is_err());
    for name in [merged, "output.weight", "blk.2.indexer.k_proj.weight"] {
        assert!(source.matrix(name, MatrixAxes::InputOutput).is_err());
        assert!(source.gguf_lookup(name).is_err());
    }
    assert!(source.parameter("output.scale").is_err());
    assert!(source.dense_parameter("output.scale", &[16]).is_err());
    let read = |r| source.read_projection_rows(&p, r, &stop, None);
    assert!(read(95..97).is_err());
    assert!(project_gguf(source, &p, &[1.; 64], &AtomicBool::new(true)).is_err());
    // Leave enough for the weight but one byte short of the pair.
    let probe = read(63..66).unwrap();
    let pair_bytes = reserved() - baseline;
    drop(probe);
    let hold = source
        .reserve_backend_workspace(
            (source.workspace_limit_bytes().unwrap() - baseline - pair_bytes + 1) as usize,
        )
        .unwrap();
    assert!(matches!(read(63..66), Err(Error::Resource(_))));
    drop(hold);
    assert_eq!(reserved(), baseline);
    let slice = read(63..66).unwrap();
    let witness = source.weak_owner();
    #[cfg(unix)]
    {
        use zerogravity_core::resource_arbiter::AllocationClass::{
            ImmutableWeights, TransferStaging,
        };
        let before = host.arbiter.snapshot(&host.resource).unwrap();
        let hold = source
            .reserve_backend_workspace((before.remaining - 1) as usize)
            .unwrap();
        let refusal = model.retain_readout(&stop).unwrap_err();
        assert!(matches!(refusal, Error::Resource(_)), "{refusal}");
        drop(hold);
        assert!(model.retain_readout(&AtomicBool::new(true)).is_err());
        assert_eq!(reserved(), before.reserved);
        model.retain_readout(&stop).unwrap();
        let retained = host.arbiter.snapshot(&host.resource).unwrap();
        assert_eq!(
            retained.per_class[&ImmutableWeights]
                - before
                    .per_class
                    .get(&ImmutableWeights)
                    .copied()
                    .unwrap_or(0),
            model.output.tensor().byte_len + 16 * 4,
        );
        assert_eq!(
            retained.per_class.get(&TransferStaging),
            before.per_class.get(&TransferStaging),
        );
        model.retain_readout(&stop).unwrap();
        assert_eq!(traversal::check(&model), reference);
        assert_eq!(reserved(), retained.reserved);

        // Only the companion shard changes. Already issued bytes remain
        // readable, but the retained readout cannot authorize a new result.
        let object = path.join("cache/blobs/sha256").join(hash(&pair[1]));
        *pair[1].last_mut().unwrap() ^= 1;
        std::fs::write(object, &pair[1]).unwrap();
        let super::super::rows::Projection::Gguf(output) = &model.output else {
            panic!("expected GGUF readout")
        };
        assert!(matches!(
            project_gguf(source, output, &[1.; 64], &stop),
            Err(Error::Malformed(_))
        ));
    }
    drop(p);
    let source_only = baseline - model._metadata.bytes() as u64;
    drop(model);
    assert!(witness.retained());
    assert!(reserved() > source_only);
    let (weights, scales) = slice.operands();
    assert_eq!(weights.len(), 3 * 64);
    assert!(
        scales
            .unwrap()
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .eq(factors[63..66].iter().copied())
    );
    drop(slice);
    assert!(!witness.retained());
    assert_eq!(reserved(), 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn selected_planes_match_ggml_mul_mat_id_ext() {
    let (path, store, host) = fixture("routed", 128 << 20);
    let stop = AtomicBool::new(false);
    let bind = |pair: &[Vec<u8>; 2]| {
        TextSource::open(
            plan(&store, &host, pair).without_window_cache(),
            CONFIG,
            &hash(CONFIG),
            &stop,
        )
    };
    let name = "blk.0.ffn_gate_up_exps.weight";
    let key = "blk.0.ffn_gate_up_exps.scale";
    let per_expert = [0.5, -0.7, 1.25, 0.375];
    let per_channel: [f32; 128] = std::array::from_fn(|i| (i as f32 - 57.) * 0.07);
    for (shape, factors) in [
        (&[1][..], &[0.7][..]),
        (&[4], &per_expert),
        (&[32, 4], &per_channel),
    ] {
        let pair = split(2, None, CONFIG, &[(key, shape, factors)]);
        let model = bind(&pair).unwrap();
        let source = model.source();
        assert!(source.expert_matrix(name, 3).is_err());
        assert!(source.gguf_projection(name).is_err());
        assert!(source.gguf_lookup(name).is_err());
        assert!(source.dense_parameter(key, shape).is_err());
        assert!(source.matrix(key, MatrixAxes::InputOutput).is_err());
        let stack = source.gguf_experts(name).unwrap();
        assert!(stack.select(4).is_err());
        // GGML Haswell: two routes per token; IDs 1 and 3 change rank.
        // Nonzero outputs straddle the two 16-row tiles.
        for (x, ids) in [(1.713, [3, 1]), (-2.25, [2, 0]), (0.625, [1, 3])] {
            let mut input = [0.; 64];
            input[0] = x;
            for id in ids {
                let plane = stack.select(id).unwrap();
                let y = project_gguf(source, &plane, &input, &stop).unwrap();
                assert_eq!(y.len(), 32);
                for (row, value) in y.into_iter().enumerate() {
                    let dot = match row {
                        0 => x * ((id + 1) as f32 / 16.),
                        16 => x * 0.25,
                        _ => 0.,
                    };
                    let scale = match shape {
                        [1] => 0.7,
                        [4] => per_expert[id],
                        _ => per_channel[32 * id + row],
                    };
                    assert_eq!(value.to_bits(), (dot * scale).to_bits());
                }
            }
        }
        let other = bind(&pair).unwrap();
        let plane = stack.select(3).unwrap();
        assert!(
            source
                .read_projection_rows(&plane, 31..33, &stop, None)
                .is_err()
        );
        assert!(
            other
                .source()
                .read_projection_rows(&plane, 15..18, &stop, None)
                .is_err()
        );
        drop(other);
        let slice = source
            .read_projection_rows(&plane, 15..18, &stop, None)
            .unwrap();
        drop(plane);
        drop(stack);
        drop(model);
        let (weights, scales) = slice.operands();
        assert_eq!(weights.len(), 3 * 64 * 4);
        let expected = match shape {
            [1] => factors,
            [4] => &per_expert[3..],
            _ => &per_channel[111..114],
        };
        assert!(
            scales
                .unwrap()
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .eq(expected.iter().copied())
        );
        drop(slice);
        assert_eq!(host.arbiter.snapshot(&host.resource).unwrap().reserved, 0);
    }

    let mut missing = parts(2, None);
    retag(&mut missing[0], name, 43);
    assert!(bind(&missing).is_err());
    // Invalid codes in expert 3 must not poison expert 0. A failing
    // selected route after private GDN work must leave the root intact.
    let mut pair = split(2, None, CONFIG, &[(key, &[4], &[8., 1., 1., 1.])]);
    // Token 0: zero embedding, tied router selects IDs 0 and 1.
    retag(&mut pair[0], "token_embd.weight", 0)[..64 * 4].fill(0);
    fp8(&mut pair[0], name, &[1.]);
    retag(&mut pair[0], name, 43)[3 * 32 * 64] = 127;
    let model = bind(&pair).unwrap();
    let source = model.source();
    let stack = source.gguf_experts(name).unwrap();
    let good = stack.select(0).unwrap();
    // Finite dot MAX/4 on row 16 overflows only after scaling by eight.
    assert!(
        matches!(project_gguf(source, &good, &[f32::MAX; 64], &stop),
        Err(Error::Malformed(msg)) if msg.contains("nonfinite result"))
    );
    assert!(project_gguf(source, &good, &[1.; 64], &stop).is_ok());
    let mut session = model.session(2, &stop).unwrap();
    let before = session.binding();
    let baseline = source.workspace_reserved_bytes().unwrap();
    // Only the second token selects the bad plane. Drop all grouped work.
    assert!(
        matches!(session.prepare(&[0, 1], &stop), Err(Error::Malformed(msg)) if msg.contains(name))
    );
    assert_eq!(session.binding(), before);
    assert_eq!(source.workspace_reserved_bytes().unwrap(), baseline);
    session.prefill_without_logits(&[0, 0], &stop).unwrap();
    assert_ne!(session.binding(), before);
    drop((session, good, stack));
    drop(model);
    assert_eq!(host.arbiter.snapshot(&host.resource).unwrap().reserved, 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn logical_expert_batches_survive_physical_tails() {
    use zerogravity_cpu::ops::GgmlBatch;

    let (path, store, host) = fixture("logical", 128 << 20);
    let cancel = AtomicBool::new(false);
    let json = std::str::from_utf8(CONFIG).unwrap().replace(
        "\"moe_intermediate_size\":16",
        "\"moe_intermediate_size\":256",
    );
    let config = json.as_bytes();
    let mut shards = family(2, None, config);
    // Populate the whole intermediate row, not just one dot lane.
    let gate = retag(&mut shards[0], "blk.0.ffn_gate_up_exps.weight", 0);
    for (i, row) in gate.chunks_exact_mut(64 * 4).enumerate() {
        row[..4].copy_from_slice(&(((i * 37 % 113) as f32 - 56.) / 1024.).to_le_bytes());
    }
    // One 64-wide F32 row per authenticated window. Dense uses the
    // full output width (4); an expert with the same bytes uses vec_dot.
    let router = "blk.0.ffn_gate_inp.weight";
    for name in [router, "blk.0.ffn_gate_up_exps.weight"] {
        for (i, word) in retag(&mut shards[0], name, 0)[..64 * 4 * 4]
            .chunks_exact_mut(4)
            .enumerate()
        {
            word.copy_from_slice(&((((i * 31 + 7) % 127) as f32 - 63.) / 41.).to_le_bytes());
        }
    }
    let name = "blk.0.ffn_down_exps.weight";
    let down = retag(&mut shards[0], name, 12);
    for (row, block) in down[..4 * 64 * 144].chunks_exact_mut(144).enumerate() {
        block[..4].copy_from_slice(&[0xad, 0x26, 0x91, 0x15]);
        for (j, v) in block.iter_mut().enumerate().skip(4) {
            *v = (31 * j + 7 + row % 64) as u8;
        }
    }
    let model =
        TextSource::open(plan(&store, &host, &shards), config, &hash(config), &cancel).unwrap();
    let source = model.source();
    let experts = source.gguf_experts(name).unwrap();
    // GGML Haswell mul_mat_id, 15 identical inputs routed 7/8.
    // Both physical slices are a single row of their respective expert.
    let x: [f32; 256] = std::array::from_fn(|i| ((i * 37 % 113) as f32 - 56.) / 57.);
    let gate = source
        .gguf_experts("blk.0.ffn_gate_up_exps.weight")
        .unwrap();
    let xs = [&x[..64]];
    let mut input = GgufInput::batch_with(source, &xs, GgmlBatch::Tiled, &cancel);
    let dense = input
        .project(&source.gguf_projection(router).unwrap())
        .unwrap();
    let routed = input.project(&gate.select(0).unwrap()).unwrap();
    assert_eq!(dense[1].to_bits(), 0xbfb9c893);
    assert_eq!(routed[1].to_bits(), 0xbfb9c895);
    drop(gate);
    for (id, n, expected) in [(0, 7, 0xc2265f3a), (1, 8, 0xc2265f39)] {
        let y = GgufInput::batch_with(source, &[&x], GgmlBatch::for_rows(n), &cancel)
            .project(&experts.select(id).unwrap())
            .unwrap();
        assert_eq!(y[7].to_bits(), expected);
    }
    drop(experts);
    let ready = source.workspace_reserved_bytes().unwrap();
    let mut session = model.ggml_session(64, &cancel).unwrap();
    let baseline = source.workspace_reserved_bytes().unwrap();
    let initial = session.binding();
    let ids = traversal::IDS.repeat(3);
    let visits = || {
        let stats = source.window_cache_stats().unwrap();
        stats.hits + stats.misses
    };
    let (tiles, scratch) = model.prompt_tiles(ids.len(), true).unwrap();
    assert_eq!(tiles.projection, ids.len());
    let wide_bytes = scratch.unwrap().bytes();
    let mut control = model.ggml_session(64, &cancel).unwrap();
    let before = visits();
    let full = control.prepare(&ids, &cancel).unwrap();
    let wide_visits = visits() - before;
    let logits: Vec<_> = full.logits().unwrap().iter().map(|x| x.to_bits()).collect();
    full.commit().unwrap();
    let next = control.prepare(&[3], &cancel).unwrap();
    let continuation: Vec<_> = next.logits().unwrap().iter().map(|x| x.to_bits()).collect();
    drop(next);
    drop(control);
    assert_eq!(source.workspace_reserved_bytes().unwrap(), baseline);
    // The wide lease alone fits, but not its concurrent gathers and cold
    // windows. Fall back to ordinary tiles without splitting logical counts.
    let available = source.workspace_limit_bytes().unwrap() - baseline;
    let hold = source
        .reserve_backend_workspace(available as usize - wide_bytes)
        .unwrap();
    let before = visits();
    let split = session.prepare(&ids, &cancel).unwrap();
    if cfg!(unix) {
        assert!(wide_visits < visits() - before);
    }
    assert!(
        split
            .logits()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .eq(logits.iter().copied())
    );
    cancel.store(true, std::sync::atomic::Ordering::Release);
    assert!(split.commit().is_err());
    drop(hold);
    assert_eq!(session.binding(), initial);
    assert_eq!(source.workspace_reserved_bytes().unwrap(), baseline);
    cancel.store(false, std::sync::atomic::Ordering::Release);
    // Cross multiple ranked dispatch spans as well as physical tiles.
    session.tile_limit = 1;
    let retry = session.prepare(&ids, &cancel).unwrap();
    assert!(
        retry
            .logits()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .eq(logits)
    );
    let prefix = retry.commit().unwrap();
    assert_eq!((prefix.root(), prefix.frontier()), (1, ids.len() as u64));
    // The cropped multi-row query must leave the same KV and index history
    // for a later selection as executing single-row physical tiles.
    let next = session.prepare(&[3], &cancel).unwrap();
    assert!(
        next.logits()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .eq(continuation)
    );
    drop(next);
    #[cfg(feature = "diagnostic-cpu-checkpoint")]
    {
        let file = path.join("ggml-prefix");
        let mut saved = CpuPrefix::start(&model, 64, &cancel).unwrap();
        saved
            .extend(&ids, false, &cancel, |x| {
                assert!(x.is_none());
                Ok(())
            })
            .unwrap();
        // Leave an unpublished suffix in append-only physical storage.
        assert!(
            saved
                .extend(&[3], true, &cancel, |_| Err(Error::State(
                    "reject readout".into()
                )))
                .is_err()
        );
        saved.save(&file, &cancel).unwrap();
        drop(saved);
        let restore = |chunks: &[&[u32]]| CpuPrefix::restore(&model, 64, &file, chunks, &cancel);
        assert!(restore(&[&ids[..8], &ids[8..]]).is_err());
        let mut changed = ids.clone();
        changed[0] ^= 1;
        assert!(restore(&[&changed]).is_err());
        let restore_vector = || CpuPrefix::restore_vector(&model, 64, &file, &[&ids], &cancel);
        assert!(matches!(restore_vector(), Err(Error::Malformed(_))));
        let check_continuation = |control: &mut TextSession<'_>, saved: CpuPrefix<'_>| {
            let mut restored = saved.into_session();
            assert_ne!(restored.binding().session(), control.binding().session());
            assert!(control.same_committed_state(&restored).unwrap());
            let a = control.prepare(&[3], &cancel).unwrap();
            let b = restored.prepare(&[3], &cancel).unwrap();
            assert!(super::super::same_words(
                a.logits().unwrap(),
                b.logits().unwrap()
            ));
            a.commit().unwrap();
            b.commit().unwrap();
            assert!(control.same_committed_state(&restored).unwrap());
        };
        check_continuation(&mut session, restore(&[&ids]).unwrap());
        let mut bytes = std::fs::read(&file).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&file, bytes).unwrap();
        let before = source.workspace_reserved_bytes().unwrap();
        assert!(restore(&[&ids]).is_err());
        assert_eq!(source.workspace_reserved_bytes().unwrap(), before);

        let mut vector = CpuPrefix::start_vector(&model, 64, &cancel).unwrap();
        vector.extend(&ids, false, &cancel, |_| Ok(())).unwrap();
        vector.save(&file, &cancel).unwrap();
        assert!(matches!(restore(&[&ids]), Err(Error::Malformed(_))));
        check_continuation(&mut vector.into_session(), restore_vector().unwrap());
    }
    drop(session);
    assert_eq!(source.workspace_reserved_bytes().unwrap(), ready);
    drop(model);
    assert_eq!(host.arbiter.snapshot(&host.resource).unwrap().reserved, 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn paired_dots_validate_both_planes_before_publication() {
    let (path, store, host) = fixture("paired", 128 << 20);
    let stop = AtomicBool::new(false);
    let bind = |pair: &[Vec<u8>; 2]| {
        TextSource::open(plan(&store, &host, pair), CONFIG, &hash(CONFIG), &stop)
    };
    let factors: [f32; 16] = std::array::from_fn(|i| (i as f32 - 5.) * 0.7);
    let mut pair = split(2, None, CONFIG, &[("output.scale", &[16], &factors)]);
    assert!(plan(&store, &host, &pair).open().is_err());
    assert!(
        plan(&store, &host, &pair)
            .open_with_gguf_lookup(lookup::WEIGHT, &stop)
            .is_err()
    );
    let name = "output.weight";
    let model = bind(&pair).unwrap();
    assert!(model.source().dense_parameter(name, &[64, 16]).is_err());
    drop(model);
    // Same nontrivial GGML Haswell NVFP4 x Q8_0 control as the owned reader.
    let mut block = [0x21; 36];
    block[..4].copy_from_slice(&[0x38, 0x40, 0x44, 0x48]);
    retag(&mut pair[0], name, 40)[..16 * 36].copy_from_slice(&block.repeat(16));
    // Same activation, three tiles (60 + 60 + 8), then scaled NVFP4.
    let key = "blk.1.ple_key.weight";
    let mut q8 = [1; 34];
    q8[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    retag(&mut pair[0], key, 8)[..128 * 68].copy_from_slice(&q8.repeat(256));
    let x: [f32; 64] = std::array::from_fn(|i| [127., 1., 63., 2., 23., 3., 7., 4.][i / 8]);
    let d = f16_to_f32(f32_to_f16_rne(23. / 127.));
    let model = bind(&pair).unwrap();
    let source = model.source();
    let p = source.gguf_projection(name).unwrap();
    let mut input = GgufInput::new(source, &x, &stop);
    assert_eq!(
        input
            .project(&source.gguf_projection(key).unwrap())
            .unwrap(),
        [1544. + 1640. * d; 128]
    );
    assert_eq!(
        input.project(&p).unwrap(),
        factors.map(|f| (1052. + 3260. * d) * f)
    );
    // A direct F32 sibling cannot consume the previous Q8 codes.
    let dense = source
        .gguf_projection("blk.0.attn_qkv_gate.weight")
        .unwrap();
    assert_eq!(
        input.project(&dense).unwrap(),
        project_gguf(source, &dense, &x, &stop).unwrap()
    );
    // One packed batch, including a short final window and signed scales.
    let neg = x.map(|v| -v);
    let rows: [&[f32]; 9] = [&x, &neg, &neg, &x, &neg, &x, &x, &neg, &x];
    let mut siblings = GgufInput::batch(source, &rows, &stop);
    for matrix in [&source.gguf_projection(key).unwrap(), &p, &dense] {
        let batch = siblings.project(matrix).unwrap();
        for (row, values) in batch.chunks_exact(matrix.rows()).zip(rows) {
            let one = project_gguf(source, matrix, values, &stop).unwrap();
            assert!(row.iter().zip(one).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
    drop((siblings, input, dense, p));
    drop(model);

    for tag in [40, 43] {
        let mut missing = parts(2, None);
        retag(&mut missing[0], name, tag);
        assert!(bind(&missing).is_err());
        let mut bad = pair.clone();
        retag(&mut bad[0], name, tag)[0] = 127;
        let model = bind(&bad).unwrap();
        let mut session = model.session(2, &stop).unwrap();
        let root = session.binding();
        assert!(session.prepare(&[1], &stop).is_err());
        assert_eq!(session.binding(), root);
        session.prefill_without_logits(&[1], &stop).unwrap();
    }
    let mut bad = pair.clone();
    let last = bad[1].len() - 4;
    bad[1][last..].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(bind(&bad).is_err());
    let key = "output.scale";
    let at = pair[1]
        .windows(key.len())
        .position(|w| w == key.as_bytes())
        .unwrap()
        + key.len();
    for (j, value) in [(4, 15), (12, 1)] {
        let mut bad = pair.clone();
        bad[1][at + j] = value;
        assert!(bind(&bad).is_err());
    }
    // A finite multiplier may still overflow after the final reduction.
    let model = bind(&parts(2, Some(("output.scale", f32::MAX)))).unwrap();
    let mut session = model.session(2, &stop).unwrap();
    let root = session.binding();
    assert!(session.prepare(&[1], &stop).is_err());
    assert_eq!(session.binding(), root);
    drop(session);
    drop(model);
    assert_eq!(host.arbiter.snapshot(&host.resource).unwrap().reserved, 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}
