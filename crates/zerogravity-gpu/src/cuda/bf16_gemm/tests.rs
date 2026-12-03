use super::*;
use cubecl_common::device::{DeviceId, ServiceId};
use cubecl_core::environment::stream::StreamId;
use cubecl_runtime::kernel::KernelMetadata;

#[test]
fn output_stride_preserves_operands_and_checks_the_complete_view() -> Result<()> {
    let compact = Bf16Gemm::new(17, 3, 49)?;
    let strided = Bf16Gemm::with_output_stride(17, 3, 49, Bf16GemmReduction::Ordered, 83)?;
    assert_eq!(strided.grid, compact.grid);
    assert_eq!(strided.kernel.id(), compact.kernel.id());
    assert_eq!(
        strided.kernel.binding_sizes(),
        [17 * 49 * 2, 3 * 49 * 2, (2 * 83 + 17) * 2]
    );
    assert_eq!(
        Bf16Gemm::with_output_stride_certified(17, 3, 49, Bf16GemmReduction::Ordered, 83)?
            .kernel
            .binding_sizes(),
        [17 * 49 * 2, 3 * 49 * 2, (2 * 83 + 17) * 2, 4]
    );
    assert_eq!(output_span(17, 1, 83)?, 34);
    assert!(output_span(17, 3, 16).is_err());
    assert!(output_span(17, 3, usize::MAX).is_err());
    Ok(())
}

#[test]
fn geometry_checks_extents_and_tiles_without_case_whitelists() -> Result<()> {
    for (columns, rows, inner, grid) in [
        (1, 1, 1, [1, 1, 1]),
        (65, 8, 17, [2, 1, 1]),
        (65, 9, 31, [2, 1, 1]),
        (128, 65, 33, [2, 3, 1]),
        (128, 65, 2048, [2, 2, 1]),
        (248_320, 1, 1024, [3880, 1, 1]),
    ] {
        let gemm = Bf16Gemm::new(columns, rows, inner)?;
        assert_eq!(gemm.grid, grid);
        assert_eq!(
            gemm.kernel.binding_sizes(),
            [columns * inner * 2, rows * inner * 2, rows * columns * 2]
        );
    }
    for shape in [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (usize::MAX, 1, 2),
        (1, 1, usize::MAX),
    ] {
        assert!(Bf16Gemm::new(shape.0, shape.1, shape.2).is_err());
    }
    Ok(())
}

#[test]
fn reduction_geometry_and_spans_are_checked() -> Result<()> {
    use Bf16GemmReduction::*;
    for reduction in [
        InterleavedPair { terms: 0 },
        RoundedSegments { terms: 17 },
        LaneStrided {
            lanes: 3,
            terms: 48,
        },
        LaneStrided {
            lanes: 64,
            terms: 128,
        },
        LaneStrided {
            lanes: 16,
            terms: 33,
        },
        LaneBlocked { lanes: 0, terms: 1 },
        LaneBlocked {
            lanes: 32,
            terms: usize::MAX / 16,
        },
    ] {
        assert!(Bf16Gemm::with_reduction(17, 3, 49, reduction).is_err());
    }
    for lanes in [1, 2, 4, 8, 16, 32] {
        let gemm = Bf16Gemm::with_reduction(17, 3, 49, LaneBlocked { lanes, terms: 7 })?;
        assert_eq!(gemm.grid, [17usize.div_ceil(128 / lanes) as u32, 3, 1]);
    }
    assert!(
        Bf16Gemm::with_reduction(
            1,
            65_536,
            1,
            LaneBlocked {
                lanes: 32,
                terms: 7
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn output_alias_is_refused_but_disjoint_views_and_shared_reads_are_valid() -> Result<()> {
    let handle = Handle::new(
        ServiceId::of::<()>(DeviceId::new(0, 0)),
        StreamId::current(),
        32,
    );
    let left = handle.clone().offset_end(16);
    let right = handle.clone().offset_start(16);
    require_disjoint_output(&left, &left, &right)?;
    assert!(require_disjoint_output(&left, &right, &right).is_err());
    assert!(require_disjoint_output(&left, &left, &handle).is_err());
    assert!(require_disjoint_output(&handle.clone().offset_start(33), &left, &right).is_err());
    let other = Handle::new(handle.service, StreamId::current(), 32);
    assert!(require_disjoint_output(&other.clone().offset_end(33), &left, &right).is_err());
    assert!(require_disjoint_output(&left, &right, &other.offset_start(33)).is_err());
    Ok(())
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
#[test]
#[ignore = "isolated SM86 driver-only GEMM numerical/guard/retirement qualification"]
fn tensor_core_gemm_on_nvidia() -> Result<()> {
    const CHILD: &str = "ZG_BF16_GEMM_COHORT";
    const DONE: &str = "BF16_GEMM_COHORT_PASS";
    const COHORTS: [&str; 5] = [
        "ordered",
        "interleaved-pair",
        "rounded-segments",
        "lane-strided",
        "lane-blocked",
    ];
    if let Some(cohort) = std::env::var_os(CHILD) {
        let cohort = cohort
            .to_str()
            .filter(|cohort| COHORTS.contains(cohort))
            .ok_or_else(|| Error::State("invalid BF16 GEMM cohort".into()))?;
        futures_lite::future::block_on(physical_gemm(synthetic_cases(cohort)))?;
        println!("{DONE} {cohort}");
        return Ok(());
    }

    // Fresh finite compiler context per family; related variants reuse code.
    let executable = std::env::current_exe()
        .map_err(|error| Error::State(format!("GEMM test executable: {error}")))?;
    let mut failed = 0usize;
    for cohort in COHORTS {
        let output = std::process::Command::new(&executable)
            .args([
                "--exact",
                "cuda::bf16_gemm::tests::tensor_core_gemm_on_nvidia",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, cohort)
            .output()
            .map_err(|error| Error::State(format!("GEMM cohort {cohort} launch: {error}")))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        let done = format!("{DONE} {cohort}");
        if !output.status.success() || !stdout.lines().any(|line| line == done) {
            eprintln!("GEMM cohort {cohort} failed: {}", output.status);
            failed += 1;
        }
    }
    if failed != 0 {
        return Err(Error::State(format!("GEMM failed in {failed} cohorts")));
    }
    Ok(())
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
#[test]
#[ignore = "isolated SM86 inner-major B2/B4/B8 lane-strided exactness qualification"]
fn lane_strided_batch_inner_major_matches_row_major() -> Result<()> {
    futures_lite::future::block_on(async {
        use crate::cuda::bf16_rows::{DenseRows, launch_row_major_to_inner_major};

        let diagnostic = crate::cuda::test_support::CudaDiagnostic::new("bf16-gemm-inner-major")?;
        let service = diagnostic.service.clone();
        let client = service.client();
        let queue = service.pinned_cuda_queue()?.clone();
        let columns = 256usize;
        let inner = 2048usize;
        let bf16 = |i: usize, seed: usize| -> u16 {
            match (i * 13 + seed * 7) % 8 {
                0 => 0x3f80,
                1 => 0xbf00,
                2 => 0x3e80,
                3 => 0x4000,
                4 => 0xbe00,
                5 => 0x3f00,
                6 => 0xc000,
                _ => 0x0000,
            }
        };
        let encode = |words: &[u16]| {
            words
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        for terms in [256usize, 512] {
            let reduction = Bf16GemmReduction::LaneStrided { lanes: 16, terms };
            for rows in [2usize, 4, 8] {
                let weights = (0..columns * inner).map(|i| bf16(i, 3)).collect::<Vec<_>>();
                let row_major = (0..rows * inner).map(|i| bf16(i, 5)).collect::<Vec<_>>();

                let weights = client.create_from_slice(&encode(&weights));
                let row_major = client.create_from_slice(&encode(&row_major));
                let inner_major = client.empty(rows * inner * 2);
                let output_bytes = rows * columns * 2;
                let accepted_output = client.create_from_slice(&vec![0xa5; output_bytes]);
                let candidate_output = client.create_from_slice(&vec![0xa5; output_bytes]);
                let pack_status = client.create_from_slice(&0u32.to_ne_bytes());
                let accepted_status = client.create_from_slice(&0u32.to_ne_bytes());
                let candidate_status = client.create_from_slice(&0u32.to_ne_bytes());

                launch_row_major_to_inner_major(
                    client,
                    DenseRows {
                        rows,
                        columns: inner,
                    },
                    &row_major,
                    &inner_major,
                    &pack_status,
                )?;
                let accepted = Bf16Gemm::with_reduction_certified(columns, rows, inner, reduction)?;
                let candidate = Bf16Gemm::with_reduction_input_layout_certified(
                    columns,
                    rows,
                    inner,
                    reduction,
                    Bf16GemmInputLayout::InnerMajor,
                )?;
                accepted.prepare_code(&queue)?;
                candidate.prepare_code(&queue)?;
                let accepted_launch = accepted.prepare_certified(
                    client,
                    weights.clone(),
                    row_major.clone(),
                    accepted_output.clone(),
                    accepted_status.clone(),
                )?;
                let candidate_launch = candidate.prepare_certified(
                    client,
                    weights,
                    inner_major.clone(),
                    candidate_output.clone(),
                    candidate_status.clone(),
                )?;
                accepted_launch.launch_on(client)?;
                candidate_launch.launch_on(client)?;

                client.sync().await.map_err(|error| {
                    Error::State(format!("inner-major GEMM exactness sync: {error}"))
                })?;
                let accepted_bytes = client
                    .read_one(accepted_output)
                    .map_err(|error| Error::State(format!("inner-major accepted read: {error}")))?;
                let candidate_bytes = client.read_one(candidate_output).map_err(|error| {
                    Error::State(format!("inner-major candidate read: {error}"))
                })?;
                let pack_flags = client
                    .read_one(pack_status.clone())
                    .map_err(|error| Error::State(format!("inner-major pack status: {error}")))?;
                let accepted_flags = client.read_one(accepted_status).map_err(|error| {
                    Error::State(format!("inner-major accepted status: {error}"))
                })?;
                let candidate_flags = client.read_one(candidate_status).map_err(|error| {
                    Error::State(format!("inner-major candidate status: {error}"))
                })?;
                let zero = 0u32.to_ne_bytes();
                if accepted_bytes != candidate_bytes
                    || &pack_flags[..] != zero.as_slice()
                    || accepted_flags != candidate_flags
                    || &accepted_flags[..] != zero.as_slice()
                {
                    return Err(Error::State(format!(
                        "inner-major B{rows} lane-strided terms={terms} path differs from row-major contract"
                    )));
                }
            }
        }

        client
            .memory_cleanup()
            .map_err(|error| Error::State(format!("inner-major GEMM cleanup: {error}")))?;
        service.close_model_namespace()?;
        Ok(())
    })
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
#[test]
#[ignore = "isolated SM86 shared-input B8 pair preserves both independent reductions exactly"]
fn shared_input_projection_pair_matches_separate_gemms() -> Result<()> {
    futures_lite::future::block_on(async {
        let diagnostic = crate::cuda::test_support::CudaDiagnostic::new("bf16-gemm-shared-pair")?;
        let service = diagnostic.service.clone();
        let client = service.client();
        let queue = service.pinned_cuda_queue()?.clone();
        let rows = 8usize;
        let inner = 2048usize;
        let primary_columns = 256usize;
        let secondary_columns = 32usize;
        let encode = |words: Vec<u16>| {
            words
                .into_iter()
                .flat_map(u16::to_ne_bytes)
                .collect::<Vec<_>>()
        };
        let value = |i: usize, seed: usize| match (i * 17 + seed * 11) % 8 {
            0 => 0x3f80,
            1 => 0xbf00,
            2 => 0x3e80,
            3 => 0xbe80,
            4 => 0x3f00,
            5 => 0xbf80,
            6 => 0x3d80,
            _ => 0,
        };
        let input =
            client.create_from_slice(&encode((0..rows * inner).map(|i| value(i, 1)).collect()));
        let primary_weights = client.create_from_slice(&encode(
            (0..primary_columns * inner).map(|i| value(i, 3)).collect(),
        ));
        let secondary_weights = client.create_from_slice(&encode(
            (0..secondary_columns * inner)
                .map(|i| value(i, 5))
                .collect(),
        ));
        let primary_shape = Bf16GemmShape::new(primary_columns, rows, inner)?;
        let secondary_shape = Bf16GemmShape::new(secondary_columns, rows, inner)?;
        let secondary_reduction = Bf16GemmReduction::LaneBlocked {
            lanes: 32,
            terms: 64,
        };
        let primary = Bf16Gemm::with_reduction_certified(
            primary_columns,
            rows,
            inner,
            Bf16GemmReduction::Ordered,
        )?;
        let secondary = Bf16Gemm::with_reduction_certified(
            secondary_columns,
            rows,
            inner,
            secondary_reduction,
        )?;
        let pair = Bf16SharedInputProjectionPair::new(
            primary_shape,
            Bf16GemmReduction::Ordered,
            secondary_shape,
            secondary_reduction,
        )?;
        primary.prepare_code(&queue)?;
        secondary.prepare_code(&queue)?;
        pair.prepare_code(&queue)?;

        let primary_expected = client.empty(primary_shape.output_bytes());
        let secondary_expected = client.empty(secondary_shape.output_bytes());
        let primary_actual = client.empty(primary_shape.output_bytes());
        let secondary_actual = client.empty(secondary_shape.output_bytes());
        let primary_status = client.create_from_slice(&0u32.to_ne_bytes());
        let secondary_status = client.create_from_slice(&0u32.to_ne_bytes());
        let pair_status = client.create_from_slice(&0u32.to_ne_bytes());
        primary
            .prepare_certified(
                client,
                primary_weights.clone(),
                input.clone(),
                primary_expected.clone(),
                primary_status.clone(),
            )?
            .launch_on(client)?;
        secondary
            .prepare_certified(
                client,
                secondary_weights.clone(),
                input.clone(),
                secondary_expected.clone(),
                secondary_status.clone(),
            )?
            .launch_on(client)?;
        pair.prepare(
            client,
            primary_weights,
            secondary_weights,
            input,
            primary_actual.clone(),
            secondary_actual.clone(),
            pair_status.clone(),
        )?
        .launch_on(client)?;
        client
            .sync()
            .await
            .map_err(|error| Error::State(format!("shared-input pair sync: {error}")))?;
        let primary_expected = client
            .read_one(primary_expected)
            .map_err(|error| Error::State(format!("shared-input primary reference: {error}")))?;
        let secondary_expected = client
            .read_one(secondary_expected)
            .map_err(|error| Error::State(format!("shared-input secondary reference: {error}")))?;
        let primary_actual = client
            .read_one(primary_actual)
            .map_err(|error| Error::State(format!("shared-input primary candidate: {error}")))?;
        let secondary_actual = client
            .read_one(secondary_actual)
            .map_err(|error| Error::State(format!("shared-input secondary candidate: {error}")))?;
        let zero = 0u32.to_ne_bytes();
        for status in [primary_status, secondary_status, pair_status] {
            let status = client
                .read_one(status)
                .map_err(|error| Error::State(format!("shared-input status read: {error}")))?;
            if &status[..] != zero.as_slice() {
                return Err(Error::State(
                    "shared-input projection status differs".into(),
                ));
            }
        }
        if primary_actual != primary_expected || secondary_actual != secondary_expected {
            return Err(Error::State(
                "shared-input projection pair differs from independent reductions".into(),
            ));
        }

        client
            .memory_cleanup()
            .map_err(|error| Error::State(format!("shared-input pair cleanup: {error}")))?;
        service.close_model_namespace()?;
        println!(
            "BF16_SHARED_INPUT_PAIR_PASS rows=8 exact=true reductions=ordered_k64+lane_blocked"
        );
        Ok(())
    })
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
#[test]
#[ignore = "isolated SM86 B8 head greedy partials match full BF16 head plus batch greedy"]
fn head_greedy_partials_match_full_head() -> Result<()> {
    futures_lite::future::block_on(async {
        use crate::cuda::bf16_rows::{DenseRows, launch_row_major_to_inner_major};

        const ROWS: usize = 8;
        let diagnostic = crate::cuda::test_support::CudaDiagnostic::new("bf16-head-greedy")?;
        let service = diagnostic.service.clone();
        let client = service.client();
        let queue = service.pinned_cuda_queue()?.clone();
        let columns = 512usize;
        let inner = 2048usize;
        let reduction = Bf16GemmReduction::LaneStrided {
            lanes: 16,
            terms: 512,
        };
        let bf16 = |i: usize, seed: usize| -> u16 {
            match (i * 17 + seed * 11) % 10 {
                0 => 0x3f80,
                1 => 0xbf00,
                2 => 0x3e80,
                3 => 0x4000,
                4 => 0xbe00,
                5 => 0x3f00,
                6 => 0xc000,
                7 => 0x0001,
                8 => 0x8000,
                _ => 0x0000,
            }
        };
        let encode = |words: &[u16]| {
            words
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect::<Vec<_>>()
        };

        for inject_nonfinite in [false, true] {
            let mut weights = (0..columns * inner).map(|i| bf16(i, 3)).collect::<Vec<_>>();
            if inject_nonfinite {
                weights[17 * inner] = 0x7f80;
            }
            let row_major = (0..ROWS * inner).map(|i| bf16(i, 5)).collect::<Vec<_>>();
            let weights = client.create_from_slice(&encode(&weights));
            let row_major = client.create_from_slice(&encode(&row_major));
            let inner_major = client.empty(ROWS * inner * 2);
            let pack_status = client.create_from_slice(&0u32.to_ne_bytes());
            launch_row_major_to_inner_major(
                client,
                DenseRows {
                    rows: ROWS,
                    columns: inner,
                },
                &row_major,
                &inner_major,
                &pack_status,
            )?;

            let full_output = client.empty(ROWS * columns * 2);
            let full_status = client.create_from_slice(&0u32.to_ne_bytes());
            let full = Bf16Gemm::with_reduction_input_layout_certified(
                columns,
                ROWS,
                inner,
                reduction,
                Bf16GemmInputLayout::InnerMajor,
            )?;
            full.prepare_code(&queue)?;
            full.prepare_certified(
                client,
                weights.clone(),
                inner_major.clone(),
                full_output.clone(),
                full_status.clone(),
            )?
            .launch_on(client)?;

            let full_sizes = crate::resident_batch_greedy::workspace_bytes(columns, ROWS)?;
            let full_workspace: [Handle; 3] =
                std::array::from_fn(|index| client.empty(full_sizes[index]));
            let full_packets = (0..ROWS).map(|_| client.empty(12)).collect::<Vec<_>>();
            crate::resident_batch_greedy::launch_bf16_numeric_zero(
                client,
                &full_output,
                columns,
                ROWS,
                &full_workspace,
                &full_packets,
                &full_status,
            )?;

            let candidate = Bf16HeadGreedyPartials::new(columns, inner)?;
            candidate.prepare_code(&queue)?;
            let candidate_partials = client.empty(candidate.output_bytes());
            let candidate_status = client.create_from_slice(&0u32.to_ne_bytes());
            candidate
                .prepare(
                    client,
                    weights,
                    inner_major,
                    candidate_partials.clone(),
                    candidate_status.clone(),
                )?
                .launch_on(client)?;
            let continuation_sizes = crate::resident_batch_greedy::continuation_workspace_bytes(
                candidate.record_count(),
                ROWS,
            )?;
            let continuation: [Handle; 3] =
                std::array::from_fn(|index| client.empty(continuation_sizes[index]));
            let candidate_packets = (0..ROWS).map(|_| client.empty(12)).collect::<Vec<_>>();
            let source_stride = candidate.record_count() * 3;
            crate::resident_batch_greedy::launch_partials_numeric_zero(
                client,
                &candidate_partials,
                candidate.record_count(),
                source_stride,
                columns,
                ROWS,
                &continuation,
                &candidate_packets,
                &candidate_status,
            )?;

            client
                .sync()
                .await
                .map_err(|error| Error::State(format!("head greedy exactness sync: {error}")))?;
            let pack_flags = client
                .read_one(pack_status)
                .map_err(|error| Error::State(format!("head greedy pack status: {error}")))?;
            let full_flags = client
                .read_one(full_status)
                .map_err(|error| Error::State(format!("head greedy full status: {error}")))?;
            let candidate_flags = client
                .read_one(candidate_status)
                .map_err(|error| Error::State(format!("head greedy candidate status: {error}")))?;
            let zero = 0u32.to_ne_bytes();
            if &pack_flags[..] != zero.as_slice()
                || full_flags != candidate_flags
                || (!inject_nonfinite && &full_flags[..] != zero.as_slice())
            {
                return Err(Error::State(format!(
                    "head greedy status differs nonfinite={inject_nonfinite}"
                )));
            }
            for (row, (full_packet, candidate_packet)) in
                full_packets.into_iter().zip(candidate_packets).enumerate()
            {
                let full_bytes = client.read_one(full_packet).map_err(|error| {
                    Error::State(format!("head greedy full packet row={row}: {error}"))
                })?;
                let candidate_bytes = client.read_one(candidate_packet).map_err(|error| {
                    Error::State(format!("head greedy candidate packet row={row}: {error}"))
                })?;
                if full_bytes != candidate_bytes {
                    return Err(Error::State(format!(
                        "head greedy packet differs row={row} nonfinite={inject_nonfinite}"
                    )));
                }
            }
        }

        client
            .memory_cleanup()
            .map_err(|error| Error::State(format!("head greedy cleanup: {error}")))?;
        service.close_model_namespace()?;
        println!("bf16-head-greedy B8 PASS");
        Ok(())
    })
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
#[test]
#[ignore = "isolated SM86 B2/B4/B8 physical rows preserve original B1 reduction exactness"]
fn batch_rows_preserve_single_row_reduction_exactly() -> Result<()> {
    futures_lite::future::block_on(async {
        let diagnostic =
            crate::cuda::test_support::CudaDiagnostic::new("bf16-gemm-independent-rows")?;
        let service = diagnostic.service.clone();
        let client = service.client();
        let queue = service.pinned_cuda_queue()?.clone();
        let cases = [
            (
                64usize,
                1024usize,
                Bf16GemmReduction::LaneStrided {
                    lanes: 16,
                    terms: 512,
                },
            ),
            (
                64usize,
                2048usize,
                Bf16GemmReduction::LaneStrided {
                    lanes: 16,
                    terms: 256,
                },
            ),
            (
                64usize,
                1024usize,
                Bf16GemmReduction::LaneBlocked {
                    lanes: 32,
                    terms: 32,
                },
            ),
            (
                64usize,
                3584usize,
                Bf16GemmReduction::RoundedSegments { terms: 1216 },
            ),
        ];
        let bf16 = |i: usize, seed: usize| -> u16 {
            match (i * 17 + seed * 11) % 8 {
                0 => 0x3f80,
                1 => 0xbf00,
                2 => 0x3e80,
                3 => 0x4000,
                4 => 0xbe00,
                5 => 0x3f00,
                6 => 0xc000,
                _ => 0x0000,
            }
        };
        let encode = |words: &[u16]| {
            words
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect::<Vec<_>>()
        };

        for rows in [2usize, 4, 8] {
            for &(columns, inner, reduction) in &cases {
                let weights_words = (0..columns * inner).map(|i| bf16(i, 3)).collect::<Vec<_>>();
                let input_words = (0..rows * inner).map(|i| bf16(i, 5)).collect::<Vec<_>>();
                let weights = client.create_from_slice(&encode(&weights_words));
                let input = client.create_from_slice(&encode(&input_words));
                let wide_output = client.create_from_slice(&vec![0xa5; rows * columns * 2]);
                let wide_status = client.create_from_slice(&0u32.to_ne_bytes());
                let wide = Bf16Gemm::with_reduction_certified(columns, rows, inner, reduction)?;
                let single = Bf16Gemm::with_reduction_certified(columns, 1, inner, reduction)?;
                wide.prepare_code(&queue)?;
                single.prepare_code(&queue)?;

                wide.prepare_certified(
                    client,
                    weights.clone(),
                    input.clone(),
                    wide_output.clone(),
                    wide_status.clone(),
                )?
                .launch_on(client)?;

                let mut single_outputs = Vec::with_capacity(rows);
                let mut single_statuses = Vec::with_capacity(rows);
                for row in 0..rows {
                    let input_offset = row * inner * 2;
                    let row_input = input
                        .clone()
                        .offset_start(input_offset as u64)
                        .offset_end(((rows - row - 1) * inner * 2) as u64);
                    let output = client.create_from_slice(&vec![0xa5; columns * 2]);
                    let status = client.create_from_slice(&0u32.to_ne_bytes());
                    single
                        .prepare_certified(
                            client,
                            weights.clone(),
                            row_input,
                            output.clone(),
                            status.clone(),
                        )?
                        .launch_on(client)?;
                    single_outputs.push(output);
                    single_statuses.push(status);
                }

                client.sync().await.map_err(|error| {
                    Error::State(format!("independent-row GEMM exactness sync: {error}"))
                })?;
                let wide_bytes = client.read_one(wide_output).map_err(|error| {
                    Error::State(format!("wide independent GEMM read: {error}"))
                })?;
                let wide_flags = client.read_one(wide_status).map_err(|error| {
                    Error::State(format!("wide independent GEMM status: {error}"))
                })?;
                let mut singles = Vec::<u8>::with_capacity(wide_bytes.len());
                for output in single_outputs {
                    let bytes = client.read_one(output).map_err(|error| {
                        Error::State(format!("single independent GEMM read: {error}"))
                    })?;
                    singles.extend_from_slice(&bytes);
                }
                let zero = 0u32.to_ne_bytes();
                if &wide_bytes[..] != singles.as_slice() || &wide_flags[..] != zero.as_slice() {
                    return Err(Error::State(format!(
                        "B{rows} physical rows differ from B1 reductions: inner={inner} reduction={reduction:?}"
                    )));
                }
                for status in single_statuses {
                    let flags = client.read_one(status).map_err(|error| {
                        Error::State(format!("single independent GEMM status: {error}"))
                    })?;
                    if &flags[..] != zero.as_slice() {
                        return Err(Error::State(
                            "single independent GEMM reported nonfinite status".into(),
                        ));
                    }
                }
                println!(
                    "INDEPENDENT_GEMM_ROWS_PASS rows={rows} columns={columns} inner={inner} reduction={reduction:?} exact=true"
                );
            }
        }

        client
            .memory_cleanup()
            .map_err(|error| Error::State(format!("independent-row GEMM cleanup: {error}")))?;
        service.close_model_namespace()?;
        Ok(())
    })
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
async fn physical_gemm(cases: Vec<TestCase>) -> Result<()> {
    use zerogravity_core::{
        device_events::{BufferRole, DeviceAccess},
        resource_arbiter::{AllocationClass, AllocationRequest},
    };
    let diagnostic = crate::cuda::test_support::CudaDiagnostic::new("bf16-gemm")?;
    let service = diagnostic.service.clone();
    let compiler = diagnostic.compiler.clone();
    let queue = service.pinned_cuda_queue()?.clone();
    let mut failed = 0usize;
    for TestCase {
        columns,
        rows,
        inner,
        offset,
        wb,
        xb,
        expected,
        reduction,
    } in cases
    {
        let gemm = Bf16Gemm::with_reduction(columns, rows, inner, reduction)?;
        let total = wb.len() + xb.len() + expected.len();
        let ticket = service.queue().submit(
            service.budget(),
            service.owner().clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: total as u64,
            }],
            None,
        )?;
        let mut slot = ticket.wait().await?;
        slot.begin_submission()?;
        let mut init = service.begin_initialization(0)?;
        init.retain_completion_owner(compiler.clone())?;
        gemm.prepare_code(&queue)?;
        let weights = init.upload_bytes(&wb, BufferRole::ImmutableWeights)?;
        let input = init.upload_bytes(&xb, BufferRole::Activation)?;
        let output = init.upload_bytes(&vec![0xa5; expected.len()], BufferRole::Output)?;
        drop(init.complete_sync().await?);
        slot.finish()?;

        let view = |h: Handle| h.offset_start(offset as u64).offset_end(4);
        let launch = gemm.prepare(
            service.client(),
            view(weights.handle()),
            view(input.handle()),
            view(output.handle()),
        )?;
        let ticket = service.queue().submit(
            service.budget(),
            service.owner().clone(),
            &[AllocationRequest {
                kind: AllocationClass::Output,
                bytes: expected.len() as u64,
            }],
            None,
        )?;
        let mut slot = ticket.wait().await?;
        slot.begin_submission()?;
        let mut flight = service.submit(
            0,
            &[
                (weights.clone(), DeviceAccess::Read),
                (input.clone(), DeviceAccess::Read),
                (output.clone(), DeviceAccess::Write),
            ],
        )?;
        flight.retain_completion_owner(compiler.clone())?;
        launch.launch_on(service.client())?;
        let (ready, actual) = flight
            .complete_with_readback(
                std::slice::from_ref(&output),
                &[output.readback(0, expected.len())?],
                |actual| {
                    if actual.len() != 1
                        || actual[0].len() != expected.len()
                        || actual[0][..offset] != expected[..offset]
                        || actual[0][expected.len() - 4..] != expected[expected.len() - 4..]
                    {
                        return Err(Error::State("GEMM output extent/guards differ".into()));
                    }
                    Ok(())
                },
            )
            .await?;
        let mismatches = actual[0][offset..expected.len() - 4]
            .chunks_exact(2)
            .zip(expected[offset..expected.len() - 4].chunks_exact(2))
            .filter(|(a, b)| a != b)
            .count();
        let first = actual[0]
            .chunks_exact(2)
            .zip(expected.chunks_exact(2))
            .enumerate()
            .find(|(_, (a, b))| a != b)
            .map(|(i, (a, b))| {
                (
                    i,
                    u16::from_le_bytes([a[0], a[1]]),
                    u16::from_le_bytes([b[0], b[1]]),
                )
            });
        failed += usize::from(mismatches != 0);
        drop(ready);
        slot.finish()?;
        drop((launch, weights, input, output));
        if service.resident_bytes()? != 0 || service.model_events()? != 0 {
            return Err(Error::State("GEMM case left resident bytes/events".into()));
        }
        println!(
            "owned-tensor-core-gemm M={columns} N={rows} K={inner} offset={offset} reduction={reduction:?} mismatches={mismatches} first={first:?} guards=true retired=true"
        );
    }
    service
        .client()
        .memory_cleanup()
        .map_err(|e| Error::State(format!("GEMM cleanup: {e}")))?;
    service.close_model_namespace()?;
    if failed != 0 {
        return Err(Error::State(format!(
            "GEMM numerical mismatch in {failed} cases; all cases completed and retired"
        )));
    }
    Ok(())
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
struct TestCase {
    columns: usize,
    rows: usize,
    inner: usize,
    offset: usize,
    wb: Vec<u8>,
    xb: Vec<u8>,
    expected: Vec<u8>,
    reduction: Bf16GemmReduction,
}
#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
fn synthetic_cases(cohort: &str) -> Vec<TestCase> {
    let mut cases = Vec::new();
    let shapes = [
        (1, 1, 1),
        (17, 2, 7),
        (65, 8, 17),
        (128, 8, 64),
        (65, 9, 31),
        (128, 17, 32),
        (129, 33, 33),
        (64, 64, 64),
        (96, 65, 80),
        (128, 4, 1024),
        (128, 8, 1024),
        (128, 47, 1024),
        (256, 1, 3584),
    ];
    let packed_prefill = (cohort == "ordered").then_some((65, 65, 2048));
    for (columns, rows, inner) in shapes.into_iter().chain(packed_prefill) {
        for reduction in [
            Bf16GemmReduction::Ordered,
            Bf16GemmReduction::InterleavedPair { terms: 32 },
            Bf16GemmReduction::InterleavedPair { terms: 96 },
            Bf16GemmReduction::RoundedSegments { terms: 64 },
            Bf16GemmReduction::RoundedSegments { terms: 96 },
            Bf16GemmReduction::LaneStrided {
                lanes: 16,
                terms: 512,
            },
            Bf16GemmReduction::LaneStrided {
                lanes: 8,
                terms: 48,
            },
            Bf16GemmReduction::LaneBlocked {
                lanes: 32,
                terms: 32,
            },
            Bf16GemmReduction::LaneBlocked { lanes: 4, terms: 7 },
        ] {
            let family = match reduction {
                Bf16GemmReduction::Ordered => "ordered",
                Bf16GemmReduction::InterleavedPair { .. } => "interleaved-pair",
                Bf16GemmReduction::RoundedSegments { .. } => "rounded-segments",
                Bf16GemmReduction::LaneStrided { .. } => "lane-strided",
                Bf16GemmReduction::LaneBlocked { .. } => "lane-blocked",
            };
            if family != cohort {
                continue;
            }
            for offset in [0usize, 4] {
                // Signed binary fractions: every multiply and FP32 sum is exact.
                // Non-identity matrices exercise all MMA lanes, tiles and K stages.
                let value = |i: usize, seed: usize| ((i * 13 + seed * 7) % 17) as f32 / 8.0 - 1.0;
                let w = (0..columns * inner)
                    .map(|i| {
                        value(i, 3)
                            + if (i / inner).is_multiple_of(3) {
                                1.0
                            } else {
                                0.0
                            }
                    })
                    .collect::<Vec<_>>();
                let x = (0..rows * inner)
                    .map(|i| {
                        value(i, 5)
                            + if (i / inner).is_multiple_of(2) {
                                1.0
                            } else {
                                0.0
                            }
                    })
                    .collect::<Vec<_>>();
                let bf16 = |v: f32| {
                    let bits = v.to_bits();
                    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                };
                let encode = |data: &[f32]| {
                    data.iter()
                        .flat_map(|v| bf16(*v).to_le_bytes())
                        .collect::<Vec<_>>()
                };
                let mut wb = vec![0x55; offset];
                wb.reserve_exact(w.len() * 2 + 4);
                wb.extend(encode(&w));
                wb.extend([0x55; 4]);
                let mut xb = vec![0x55; offset];
                xb.reserve_exact(x.len() * 2 + 4);
                xb.extend(encode(&x));
                xb.extend([0x55; 4]);
                let mut expected = vec![0xa5; offset];
                expected.reserve_exact(rows * columns * 2 + 4);
                for row in 0..rows {
                    for col in 0..columns {
                        let sum = match reduction {
                            Bf16GemmReduction::RoundedSegments { terms } => (0..inner)
                                .step_by(terms)
                                .map(|start| {
                                    let partial = (start..(start + terms).min(inner))
                                        .map(|k| w[col * inner + k] * x[row * inner + k])
                                        .sum::<f32>();
                                    f32::from_bits(u32::from(bf16(partial)) << 16)
                                })
                                .sum::<f32>(),
                            _ => (0..inner)
                                .map(|k| w[col * inner + k] * x[row * inner + k])
                                .sum::<f32>(),
                        };
                        expected.extend(bf16(sum).to_le_bytes());
                    }
                }
                expected.extend([0xa5; 4]);
                cases.push(TestCase {
                    columns,
                    rows,
                    inner,
                    offset,
                    wb,
                    xb,
                    expected,
                    reduction,
                });
            }
        }
    }
    cases
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
#[test]
#[ignore = "isolated driver-only GEMM versus independently captured authenticated operands"]
fn captured_projection_gemm_on_nvidia() -> Result<()> {
    futures_lite::future::block_on(physical_gemm(reference_cases()?))
}

#[cfg(all(feature = "qualification", feature = "cuda-cublas"))]
fn reference_cases() -> Result<Vec<TestCase>> {
    use sha2::{Digest, Sha256};
    use std::{
        fs,
        io::{Cursor, Read},
    };
    let path = std::env::var_os("ZG_BF16_GEMM_REFERENCE")
        .ok_or_else(|| Error::State("ZG_BF16_GEMM_REFERENCE required".into()))?;
    let metadata = fs::symlink_metadata(&path)
        .map_err(|e| Error::State(format!("GEMM fixture metadata: {e}")))?;
    if !metadata.is_file() || metadata.len() > 32 * 1024 * 1024 {
        return Err(Error::Limit(
            "GEMM fixture requires bounded regular file".into(),
        ));
    }
    let data = fs::read(path).map_err(|e| Error::State(format!("GEMM fixture read: {e}")))?;
    let digest = Sha256::digest(&data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if std::env::var("ZG_BF16_GEMM_REFERENCE_SHA256")
        .ok()
        .as_deref()
        != Some(digest.as_str())
    {
        return Err(Error::State(
            "GEMM fixture independent reference digest differs".into(),
        ));
    }
    let mut input = Cursor::new(data.as_slice());
    let mut magic = [0u8; 8];
    let io = |e| Error::State(format!("GEMM fixture decode: {e}"));
    input.read_exact(&mut magic).map_err(io)?;
    if &magic != b"ZGGM0001" {
        return Err(Error::State("GEMM fixture format".into()));
    }
    let word = |input: &mut Cursor<&[u8]>| -> Result<usize> {
        let mut b = [0u8; 8];
        input.read_exact(&mut b).map_err(io)?;
        usize::try_from(u64::from_le_bytes(b))
            .map_err(|_| Error::Limit("GEMM fixture dimension".into()))
    };
    let count = word(&mut input)?;
    if !(1..=32).contains(&count) {
        return Err(Error::Limit("GEMM fixture case count".into()));
    }
    let mut cases = Vec::new();
    for _ in 0..count {
        let columns = word(&mut input)?;
        let rows = word(&mut input)?;
        let inner = word(&mut input)?;
        let shape = Bf16GemmShape::new(columns, rows, inner)?;
        let mut payload = |size: usize, guard| -> Result<Vec<u8>> {
            if size > 32 * 1024 * 1024
                || input
                    .position()
                    .checked_add(size as u64)
                    .is_none_or(|end| end > data.len() as u64)
            {
                return Err(Error::Limit("GEMM fixture payload extent".into()));
            }
            let mut bytes = vec![guard; size + 4];
            input.read_exact(&mut bytes[..size]).map_err(io)?;
            Ok(bytes)
        };
        cases.push(TestCase {
            columns,
            rows,
            inner,
            offset: 0,
            wb: payload(shape.weight_bytes(), 0x55)?,
            xb: payload(shape.input_bytes(), 0x55)?,
            expected: payload(shape.output_bytes(), 0xa5)?,
            // Actual reference arithmetic under investigation, never a runtime selector.
            reduction: match (columns, rows, inner) {
                (8192, 47, 1024) => Bf16GemmReduction::Ordered,
                (8192, 1, 1024) => Bf16GemmReduction::LaneStrided {
                    lanes: 16,
                    terms: 512,
                },
                (32, 1, 1024) => Bf16GemmReduction::LaneBlocked {
                    lanes: 32,
                    terms: 32,
                },
                (32, 47 | 48, 1024) => Bf16GemmReduction::RoundedSegments { terms: 64 },
                (1024, 47, 2048) => Bf16GemmReduction::InterleavedPair { terms: 32 },
                (1024, 48, 2048) => Bf16GemmReduction::Ordered,
                (7168, 47 | 48, 1024) => Bf16GemmReduction::Ordered,
                (1024, 47 | 48, 3584) => Bf16GemmReduction::RoundedSegments { terms: 1792 },
                (1024, 1, 2048) => Bf16GemmReduction::RoundedSegments { terms: 704 },
                (5120, 47, 1024) => Bf16GemmReduction::InterleavedPair { terms: 512 },
                (5120, 1, 1024) => Bf16GemmReduction::LaneStrided {
                    lanes: 16,
                    terms: 512,
                },
                _ => {
                    return Err(Error::State(
                        "unexpected captured projection fixture geometry".into(),
                    ));
                }
            },
        });
    }
    if input.position() != data.len() as u64 {
        return Err(Error::State("GEMM fixture trailing bytes".into()));
    }
    Ok(cases)
}
