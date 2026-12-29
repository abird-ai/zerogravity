use super::*;
use zerogravity_core::encoding::StoredTensorEncoding;

pub(super) fn matrix(
    source: SourceIdentity,
    profile: impl Into<QwenForwardGeometry>,
    role: QwenMatrixRole,
) -> SourceTensor {
    let profile = profile.into();
    let h = profile.hidden_size();
    let m = profile.intermediate_size();
    let (name, rows, columns) = match role {
        QwenMatrixRole::Output if !profile.tied_embeddings() => {
            ("lm_head.weight".into(), 248_320, h)
        }
        QwenMatrixRole::Embedding | QwenMatrixRole::Output => (
            "model.language_model.embed_tokens.weight".into(),
            248_320,
            h,
        ),
        QwenMatrixRole::FfnGate(i) => (format!("layer.{i}.gate"), m, h),
        QwenMatrixRole::FfnUp(i) => (format!("layer.{i}.up"), m, h),
        QwenMatrixRole::FfnDown(i) => (format!("layer.{i}.down"), h, m),
        QwenMatrixRole::GdnQkvGate(_) | QwenMatrixRole::GdnBetaAlpha(_) => {
            panic!("original BF16 plan requested a merged GGUF projection")
        }
        QwenMatrixRole::GdnQkv(i) => (format!("layer.{i}.qkv"), profile.conv_channels(), h),
        QwenMatrixRole::GdnGate(i) => (format!("layer.{i}.z"), profile.recurrent_width(), h),
        QwenMatrixRole::GdnAlpha(i) => (format!("layer.{i}.a"), profile.value_heads(), h),
        QwenMatrixRole::GdnBeta(i) => (format!("layer.{i}.b"), profile.value_heads(), h),
        QwenMatrixRole::GdnOutput(i) => {
            (format!("layer.{i}.gdn_out"), h, profile.recurrent_width())
        }
        QwenMatrixRole::Query(i) => (format!("layer.{i}.q"), 2 * profile.query_width(), h),
        QwenMatrixRole::Key(i) => (format!("layer.{i}.k"), profile.kv_width(), h),
        QwenMatrixRole::Value(i) => (format!("layer.{i}.v"), profile.kv_width(), h),
        QwenMatrixRole::AttentionOutput(i) => {
            (format!("layer.{i}.attn_out"), h, profile.query_width())
        }
    };
    SourceTensor {
        source,
        name,
        kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
        axes: MatrixAxes::OutputInput,
        columns,
        rows,
    }
}

pub(super) fn parameter(
    source: SourceIdentity,
    profile: impl Into<QwenForwardGeometry>,
    role: QwenParameterRole,
) -> SourceParameter {
    let profile = profile.into();
    let h = profile.hidden_size();
    let (name, kind, shape) = match role {
        QwenParameterRole::FinalNorm => (
            "final_norm".into(),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![h as u64],
        ),
        QwenParameterRole::InputNorm(i) => (
            format!("layer.{i}.input_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![h as u64],
        ),
        QwenParameterRole::FfnNorm(i) => (
            format!("layer.{i}.ffn_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![h as u64],
        ),
        QwenParameterRole::GdnConvolution(i) => (
            format!("layer.{i}.conv"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![profile.conv_channels() as u64, 1, 4],
        ),
        QwenParameterRole::GdnNorm(i) => (
            format!("layer.{i}.gdn_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
            vec![128],
        ),
        QwenParameterRole::GdnA(i) => (
            format!("layer.{i}.A_log"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
            vec![profile.value_heads() as u64],
        ),
        QwenParameterRole::GdnDt(i) => (
            format!("layer.{i}.dt"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![profile.value_heads() as u64],
        ),
        QwenParameterRole::QueryNorm(i) => (
            format!("layer.{i}.q_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![256],
        ),
        QwenParameterRole::KeyNorm(i) => (
            format!("layer.{i}.k_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![256],
        ),
    };
    let element_bytes =
        if kind == StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16) {
            2
        } else {
            4
        };
    let bytes = shape.iter().map(|n| *n as usize).product::<usize>() * element_bytes;
    SourceParameter {
        source,
        name,
        kind,
        shape,
        bytes,
    }
}

fn plan(
    source: SourceIdentity,
    profile: QwenModelVariant,
    capacity: usize,
) -> Result<RecordedForwardPlan> {
    record_forward_plan(
        source,
        profile,
        NumericalContract::CudaSm86Bf16ReferenceV1,
        QwenForwardOptions::new(capacity, FORWARD_SOURCE_MAX_CHUNK_ROWS),
        |role| Ok(matrix(source, profile, role)),
        |role| Ok(parameter(source, profile, role)),
    )
}

fn invocation(
    plan: &RecordedForwardPlan,
    profile: QwenModelVariant,
    mode: InvocationPhase,
    base: usize,
    ids: Arc<[u32]>,
    emit_logits: bool,
) -> Result<BoundInvocation> {
    let bound = plan.plan.bind_invocation(InvocationInput::new(
        TextCallGeometry::new(
            plan.plan.source(),
            profile.vocabulary_size(),
            plan.plan.prefix_capacity(),
        )?,
        base,
        ids,
        emit_logits,
    )?)?;
    bound.input().text_invocation(mode)?;
    Ok(bound)
}

#[test]
fn wider_prefill_is_an_explicit_original_source_region() {
    let source = SourceIdentity::for_new_allocation().unwrap();
    let record = |profile, numerical, rows| {
        record_forward_plan(
            source,
            profile,
            numerical,
            QwenForwardOptions::new(512, rows),
            |role| Ok(matrix(source, profile, role)),
            |role| Ok(parameter(source, profile, role)),
        )
    };
    let profile = QwenModelVariant::Qwen2B;
    let native = NumericalContract::HipRocBlasBf16MixedV2;
    let wide = record(profile, native, FORWARD_HIP_NATIVE_PREFILL_ROWS).unwrap();
    assert_eq!(wide.plan.source_plan_geometry().unwrap().max_rows(), 128);
    let bound = invocation(
        &wide,
        profile,
        InvocationPhase::Prefill,
        64,
        Arc::from(vec![17; 128]),
        true,
    )
    .unwrap();
    assert!(bound.materialize(InvocationPhase::Prefill).is_ok());
    assert!(
        invocation(
            &wide,
            profile,
            InvocationPhase::Prefill,
            64,
            Arc::from(vec![17; 129]),
            true
        )
        .is_err()
    );
    assert_eq!(
        wide.plan
            .source_plan_geometry()
            .unwrap()
            .projection_reference_rows(),
        None
    );
    let large = geometry::large_fixture();
    for (profile, rows) in [
        (QwenForwardGeometry::from(QwenModelVariant::Qwen800M), 128),
        (large, 128),
        (large, 256),
    ] {
        let reference = record_forward_plan(
            source,
            profile,
            native,
            QwenForwardOptions::new(512, rows),
            |role| Ok(matrix(source, profile, role)),
            |role| Ok(parameter(source, profile, role)),
        )
        .unwrap();
        let geometry = reference.plan.source_plan_geometry().unwrap();
        assert_eq!(geometry.max_rows(), rows);
        assert_eq!(geometry.projection_reference_rows(), Some(64));
    }
    assert!(!large.supports_hip_prefill_rows(512));
    assert!(!large.supports_hip_paged_singleton());
    let small = QwenModelVariant::Qwen800M;
    for rows in [256, 512] {
        let wider = record(small, native, rows).unwrap();
        let geometry = wider.plan.source_plan_geometry().unwrap();
        assert_eq!(geometry.max_rows(), rows);
        assert_eq!(geometry.projection_reference_rows(), Some(64));
    }
    assert!(record(small, native, 1024).is_err());
    assert!(!QwenForwardGeometry::from(small).supports_hip_paged_singleton());
    assert!(QwenForwardGeometry::from(profile).supports_hip_paged_singleton());
    for rows in [256, 512] {
        let wider = record(profile, native, rows).unwrap();
        let geometry = wider.plan.source_plan_geometry().unwrap();
        assert_eq!(geometry.max_rows(), rows);
        assert_eq!(geometry.projection_reference_rows(), Some(64));
    }
    assert!(record(profile, NumericalContract::CudaSm86Bf16ReferenceV1, 128).is_err());
    assert_eq!(
        record(profile, native, 64)
            .unwrap()
            .plan
            .source_plan_geometry()
            .unwrap()
            .max_rows(),
        64
    );
}

#[test]
fn reference64_cohort_partition_is_explicit_and_source_bound() {
    let source = SourceIdentity::for_new_allocation().unwrap();
    let profile = QwenModelVariant::Qwen2B;
    let record = |numerical, options| {
        record_forward_plan(
            source,
            profile,
            numerical,
            options,
            |role| Ok(matrix(source, profile, role)),
            |role| Ok(parameter(source, profile, role)),
        )
    };
    let options = QwenForwardOptions {
        context: 18432,
        rows: 64,
        projection_arithmetic: ProjectionArithmetic::Reference64,
    };
    let auto = record(
        NumericalContract::HipRocBlasBf16MixedV2,
        QwenForwardOptions::new(18432, 64),
    )
    .unwrap();
    let explicit = record(NumericalContract::HipRocBlasBf16MixedV2, options).unwrap();
    let a = auto.plan.source_plan_geometry().unwrap();
    let b = explicit.plan.source_plan_geometry().unwrap();
    assert_eq!(a.projection_reference_rows(), None);
    assert_eq!(b.projection_reference_rows(), Some(64));
    assert_eq!(a.max_rows(), b.max_rows());
    assert_ne!(a, b);
    for numerical in [
        NumericalContract::CudaSm86Bf16ReferenceV1,
        NumericalContract::HipRocBlasBf16MixedV1,
    ] {
        assert!(record(numerical, options).is_err());
    }
    for bad in [
        QwenForwardOptions {
            rows: 128,
            ..options
        },
        QwenForwardOptions {
            context: 8192,
            ..options
        },
    ] {
        assert!(record(NumericalContract::HipRocBlasBf16MixedV2, bad).is_err());
    }
}

#[test]
fn native_hip_larger_context_keeps_other_contract_bounds() {
    let source = SourceIdentity::for_new_allocation().unwrap();
    let profile = QwenModelVariant::Qwen2B;
    for numerical in [
        NumericalContract::HipRocBlasBf16MixedV2,
        NumericalContract::HipRocBlasBf16MixedV1,
        NumericalContract::TorchCpuAvx2Bf16MixedV1,
        NumericalContract::CudaSm86Bf16ReferenceV1,
    ] {
        let record = |capacity| {
            record_forward_plan(
                source,
                profile,
                numerical,
                QwenForwardOptions::new(capacity, 64),
                |role| Ok(matrix(source, profile, role)),
                |role| Ok(parameter(source, profile, role)),
            )
        };
        let max = forward_source_context_limit(numerical);
        assert_eq!(record(max).unwrap().plan.prefix_capacity(), max);
        assert!(record(max + 1).is_err());
        assert_eq!(
            record(81_920).is_ok(),
            numerical == NumericalContract::HipRocBlasBf16MixedV2
        );
    }
}

#[test]
fn one_static_plan_serves_runtime_lengths_ids_and_emit_policy_for_both_profiles() {
    for profile in [QwenModelVariant::Qwen800M, QwenModelVariant::Qwen2B] {
        let source = SourceIdentity::for_new_allocation().unwrap();
        for capacity in [512, 4096, 32_768] {
            let plan = plan(source, profile, capacity).unwrap();
            assert_eq!(plan.plan.prefix_capacity(), capacity);
            assert_eq!(FORWARD_CUDA_MAX_CHUNK_ROWS, 64);
            let expected = domains(profile.into())
                .unwrap()
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(
                plan.plan
                    .required_domains()
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>(),
                expected
            );
            assert_eq!(plan.plan.proposed_domains().len(), 42);
            assert!(
                plan.plan
                    .proposed_domains()
                    .iter()
                    .all(|version| version.ordinal == 1 && expected.contains(&version.slot))
            );
            assert_eq!(plan.boundaries.len(), 24);
            assert_eq!(plan.plan.text_invocation(), None);
            assert_eq!(plan.plan.logits(), Some(plan.logits));
            assert!(plan.plan.nodes().iter().all(|node| matches!(
                node.operation,
                PlanOperation::SourceOperatorTemplate { .. }
            )));
            let head = plan.plan.nodes().last().unwrap();
            let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &head.operation else {
                panic!("call-free head absent")
            };
            assert_eq!(descriptor.row_selection(), SourceRowSelection::LastActive);
            assert_eq!(descriptor.output_elements().unwrap(), [248_320]);

            let first = invocation(
                &plan,
                profile,
                InvocationPhase::Prefill,
                0,
                Arc::from([11, 353]),
                true,
            )
            .unwrap();
            let cached = invocation(
                &plan,
                profile,
                InvocationPhase::Decode,
                capacity - 1,
                Arc::from([7]),
                false,
            )
            .unwrap();
            assert!(Arc::ptr_eq(first.plan(), cached.plan()));
            assert!(Arc::ptr_eq(first.plan(), &plan.plan));
            assert_eq!(
                (
                    first.input().base(),
                    first.input().token_count(),
                    first.input().frontier()
                ),
                (0, 2, 2)
            );
            assert_eq!(first.input().ids(), [11, 353]);
            assert!(first.input().emit_logits());
            assert_eq!(cached.input().frontier(), capacity);
            assert!(!cached.input().emit_logits());
            assert!(std::ptr::eq(first.active_nodes(), plan.plan.nodes()));
            assert!(std::ptr::eq(cached.active_nodes(), plan.plan.state_nodes()));
            assert_eq!(first.active_nodes().len(), cached.active_nodes().len() + 1);

            let materialized = first.materialize(InvocationPhase::Prefill).unwrap();
            assert!(materialized.shares_semantics(&plan.plan));
            assert!(materialized.text_invocation().is_some());
            assert_eq!(
                materialized.text_invocation().unwrap().tokens().ids(),
                [11, 353]
            );
            assert!(
                materialized
                    .nodes()
                    .iter()
                    .all(|node| matches!(node.operation, PlanOperation::SourceOperator { .. }))
            );
            let head = materialized.nodes().last().unwrap();
            let PlanOperation::SourceOperator { descriptor, .. } = &head.operation else {
                unreachable!()
            };
            assert_eq!(
                descriptor.kind(),
                SourceOperatorKind::Projection {
                    selected_row: Some(1)
                }
            );
            let kv = materialized
                .nodes()
                .iter()
                .find_map(|node| match &node.operation {
                    PlanOperation::SourceOperator { descriptor, .. }
                        if matches!(descriptor.kind(), SourceOperatorKind::KvAppend { .. }) =>
                    {
                        Some(descriptor)
                    }
                    _ => None,
                })
                .unwrap();
            let SourceOperatorKind::KvAppend { packed_value, .. } = kv.kind() else {
                unreachable!()
            };
            assert_eq!(packed_value.rows, 2);
        }
    }
}

#[test]
fn forward_plan_refuses_bad_context_chunk_frontier_ids_and_source_descriptors() {
    let source = SourceIdentity::for_new_allocation().unwrap();
    let profile = QwenModelVariant::Qwen800M;
    for capacity in [0, 511, 32_769] {
        assert!(plan(source, profile, capacity).is_err());
    }
    let plan = plan(source, profile, 512).unwrap();
    assert!(
        invocation(
            &plan,
            profile,
            InvocationPhase::Prefill,
            0,
            Arc::from([]),
            true
        )
        .is_err()
    );
    assert!(
        invocation(
            &plan,
            profile,
            InvocationPhase::Prefill,
            0,
            Arc::from(vec![11; 65]),
            true
        )
        .is_err()
    );
    assert!(
        invocation(
            &plan,
            profile,
            InvocationPhase::Prefill,
            500,
            Arc::from(vec![11; 13]),
            true
        )
        .is_err()
    );
    assert!(
        invocation(
            &plan,
            profile,
            InvocationPhase::Prefill,
            0,
            Arc::from([248_320]),
            true
        )
        .is_err()
    );
    assert!(
        invocation(
            &plan,
            profile,
            InvocationPhase::Decode,
            0,
            Arc::from([11]),
            true
        )
        .is_err()
    );

    let one_prefill = invocation(
        &plan,
        profile,
        InvocationPhase::Prefill,
        7,
        Arc::from([11]),
        true,
    )
    .unwrap();
    let one_decode = invocation(
        &plan,
        profile,
        InvocationPhase::Decode,
        7,
        Arc::from([11]),
        true,
    )
    .unwrap();
    assert_eq!(
        one_prefill
            .materialize(InvocationPhase::Prefill)
            .unwrap()
            .text_invocation()
            .unwrap()
            .phase(),
        InvocationPhase::Prefill
    );
    assert_eq!(
        one_decode
            .materialize(InvocationPhase::Decode)
            .unwrap()
            .text_invocation()
            .unwrap()
            .phase(),
        InvocationPhase::Decode
    );

    let foreign = SourceIdentity::for_new_allocation().unwrap();
    assert!(
        record_forward_plan(
            source,
            profile,
            NumericalContract::CudaSm86Bf16ReferenceV1,
            QwenForwardOptions::new(512, FORWARD_SOURCE_MAX_CHUNK_ROWS),
            |role| Ok(matrix(foreign, profile, role)),
            |role| Ok(parameter(source, profile, role)),
        )
        .is_err()
    );
    assert!(
        record_forward_plan(
            source,
            profile,
            NumericalContract::CudaSm86Bf16ReferenceV1,
            QwenForwardOptions::new(512, FORWARD_SOURCE_MAX_CHUNK_ROWS),
            |role| Ok(matrix(source, profile, role)),
            |role| Ok(parameter(foreign, profile, role)),
        )
        .is_err()
    );
}

#[test]
fn cpu_source_plan_reuses_family_traversal_with_distinct_gdn_arithmetic() {
    for profile in [QwenModelVariant::Qwen800M, QwenModelVariant::Qwen2B] {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let numerical = NumericalContract::TorchCpuAvx2Bf16MixedV1;
        let recorded = record_forward_plan(
            source,
            profile,
            numerical,
            QwenForwardOptions::new(514, FORWARD_SOURCE_MAX_CHUNK_ROWS),
            |role| Ok(matrix(source, profile, role)),
            |role| Ok(parameter(source, profile, role)),
        )
        .unwrap();
        assert_eq!(recorded.plan.required_domains().len(), 42);
        assert_eq!(recorded.boundaries.len(), 24);
        assert_eq!(
            recorded.plan.numerical_profile(),
            NumericalProfile::TorchCpuAvx2Bf16MixedV1
        );
        let mut recurrent = 0;
        for node in recorded.plan.nodes() {
            let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &node.operation else {
                panic!("original templates")
            };
            assert_eq!(descriptor.numerical_contract(), numerical);
            if let SourceOperatorKind::GatedDelta { geometry, .. } = descriptor.kind() {
                recurrent += 1;
                assert_eq!(geometry.contract, GdnContract::TorchCpuAvx2L2SiluBf16V1);
            }
        }
        assert_eq!(recurrent, 18);
        for (base, rows, mode) in [
            (0, 47, InvocationPhase::Prefill),
            (47, 64, InvocationPhase::Prefill),
            (512, 1, InvocationPhase::Decode),
        ] {
            let invocation = InvocationInput::new(
                TextCallGeometry::new(source, profile.vocabulary_size(), 514).unwrap(),
                base,
                vec![11; rows].into(),
                true,
            )
            .unwrap();
            let bound = recorded.plan.bind_invocation(invocation).unwrap();
            assert!(Arc::ptr_eq(bound.plan(), &recorded.plan));
            let plan = bound.materialize(mode).unwrap();
            assert_eq!(plan.text_invocation().unwrap().tokens().len(), rows);
            assert_eq!(plan.proposed_domains().len(), 42);
        }
    }
}

#[test]
fn cpu_source_cached_one_cannot_be_relabelled_as_chunk_prefill() {
    let cpu = NumericalContract::TorchCpuAvx2Bf16MixedV1;
    assert!(require_source_phase(cpu, InvocationPhase::Prefill, 47, 1).is_err());
    assert!(require_source_phase(cpu, InvocationPhase::Decode, 47, 1).is_ok());
    assert!(require_source_phase(cpu, InvocationPhase::Prefill, 0, 1).is_ok());
    assert!(require_source_phase(cpu, InvocationPhase::Prefill, 47, 17).is_ok());
    // The distinct CUDA source contract retains its explicit chunk semantics.
    assert!(
        require_source_phase(
            NumericalContract::CudaSm86Bf16ReferenceV1,
            InvocationPhase::Prefill,
            47,
            1
        )
        .is_ok()
    );
}

#[test]
fn hip_paged_cohort_preserves_qualified_context_scopes() {
    for small in [QwenModelVariant::Qwen800M, QwenModelVariant::Qwen2B] {
        let geometry = QwenForwardGeometry::from(small);
        assert!(!geometry.supports_hip_paged_cohort(2560));
        assert!(geometry.supports_hip_paged_cohort(16384));
        assert!(!geometry.supports_hip_paged_cohort(16385));
        assert!(geometry.supports_hip_paged_cohort(18432));
    }
    let large = geometry::large_fixture();
    assert!(large.supports_hip_paged_cohort(2560));
    assert!(!large.supports_hip_paged_cohort(2432));
    assert!(!large.supports_hip_paged_cohort(2688));
    assert!(!large.supports_hip_paged_cohort(18432));
}

#[test]
fn source_geometry_extends_the_same_plan_without_extending_captured_cuda() {
    let profile = geometry::large_fixture();
    assert!(QwenModelVariant::try_from(profile).is_err());
    for small in [QwenModelVariant::Qwen800M, QwenModelVariant::Qwen2B] {
        assert_eq!(
            QwenModelVariant::try_from(QwenForwardGeometry::from(small)).unwrap(),
            small
        );
    }
    for numerical in [
        NumericalContract::TorchCpuAvx2Bf16MixedV1,
        NumericalContract::CudaSm86Bf16ReferenceV1,
    ] {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let recorded = record_forward_plan(
            source,
            profile,
            numerical,
            QwenForwardOptions::new(1024, FORWARD_SOURCE_MAX_CHUNK_ROWS),
            |role| Ok(matrix(source, profile, role)),
            |role| {
                let mut p = parameter(source, profile, role);
                if matches!(
                    role,
                    QwenParameterRole::GdnA(_) | QwenParameterRole::GdnNorm(_)
                ) {
                    p.kind =
                        StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16);
                    p.bytes /= 2;
                }
                Ok(p)
            },
        )
        .unwrap();
        let plan = &recorded.plan;
        assert_eq!(recorded.boundaries.len(), 64);
        assert_eq!(plan.required_domains().len(), 112);
        assert_eq!(plan.proposed_domains().len(), 112);
        assert_eq!(plan.frontier_delta(), 0);
        assert!(plan.text_invocation().is_none());
        let mut recurrent = 0;
        let mut attention = 0;
        let mut untied_head = 0;
        for node in plan.nodes() {
            let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &node.operation else {
                panic!("non-template node")
            };
            match descriptor.kind() {
                SourceOperatorKind::GatedDelta { geometry, .. } => {
                    assert_eq!((geometry.key_heads, geometry.value_heads), (16, 48));
                    for p in descriptor.parameters() {
                        assert_eq!(
                            p.kind,
                            StoredTensorEncoding::Scalar(
                                zerogravity_core::encoding::ScalarDType::Bf16
                            )
                        );
                        assert_eq!(p.bytes, 2 * p.shape.iter().product::<u64>() as usize);
                    }
                    recurrent += 1;
                }
                SourceOperatorKind::Attention { geometry, .. } => {
                    assert_eq!(
                        (geometry.query_heads, geometry.kv_heads, geometry.width),
                        (24, 4, 256)
                    );
                    attention += 1;
                }
                SourceOperatorKind::CausalConvSplit { geometry, .. } => {
                    assert_eq!(
                        (
                            geometry.qkv_channels,
                            geometry.z_channels,
                            geometry.coefficient_channels
                        ),
                        (10240, 6144, 96)
                    );
                }
                _ => {}
            }
            untied_head += descriptor
                .matrices()
                .iter()
                .filter(|m| m.name == "lm_head.weight")
                .count();
        }
        assert_eq!((recurrent, attention, untied_head), (48, 16, 1));
        for (base, rows) in [(0, 47), (47, 64), (495, 17), (512, 1)] {
            let invocation = plan
                .bind_invocation(
                    InvocationInput::new(
                        TextCallGeometry::new(source, profile.vocabulary_size(), 1024).unwrap(),
                        base,
                        vec![11; rows].into(),
                        true,
                    )
                    .unwrap(),
                )
                .unwrap();
            let mode = if rows == 1 {
                InvocationPhase::Decode
            } else {
                InvocationPhase::Prefill
            };
            let materialized = invocation.materialize(mode).unwrap();
            assert_eq!(materialized.required_domains().len(), 112);
            assert_eq!(materialized.frontier_delta(), 0);
            let call = materialized.text_invocation().unwrap();
            assert_eq!(call.tokens().base(), base);
            assert_eq!(call.tokens().len(), rows);
            assert_eq!(call.tokens().frontier(), base + rows);
        }
    }
}
