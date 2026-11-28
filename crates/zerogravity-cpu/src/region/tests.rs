//! Synthetic authenticated source files; numerical primitive and owner integration.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use zerogravity_artifacts::{
    artifact::Artifact,
    source_weights::{ExpectedSourceShard, SourceWeights, WindowOpenLimits},
};
use zerogravity_core::{
    accelerator::program::{
        InvocationInput, InvocationPhase, KvDomain, MatrixAxes, PlanBuilder,
        SourceOperatorTemplate, SourcePlanGeometry, SourceRmsGeometry, SourceTensor, StateSlot,
        TensorView, TextCallGeometry,
    },
    encoding::{ScalarDType, StoredTensorEncoding},
    resource_arbiter::{
        AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceArbiter, ResourceOwner,
        TransferAdmission,
    },
};

const WIDTH: usize = 256;
const VOCABULARY: usize = 17;
const CONTEXT: usize = 512;
const ROWS: usize = 64;
const NUMERICAL: NumericalContract = NumericalContract::TorchCpuAvx2Bf16MixedV1;
const META: u64 = 16 * 1024 * 1024;
struct Fixture {
    directory: PathBuf,
    file: Vec<u8>,
    index: Vec<u8>,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "zg-cpu-rms-region-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&directory).unwrap();
        let gamma_bytes = WIDTH * 2;
        let embedding_bytes = VOCABULARY * WIDTH * 2;
        let mut header = serde_json::to_vec(&serde_json::json!({
            "gamma": {"dtype":"BF16","shape":[WIDTH],"data_offsets":[0,gamma_bytes]},
            "embedding": {"dtype":"BF16","shape":[VOCABULARY,WIDTH],
                "data_offsets":[gamma_bytes,gamma_bytes+embedding_bytes]},
        }))
        .unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        for index in 0..WIDTH {
            file.extend((if index % 2 == 0 { 0x3e80u16 } else { 0xbf00u16 }).to_le_bytes());
        }
        file.resize(file.len() + embedding_bytes, 0);
        fs::write(directory.join("model.safetensors"), &file).unwrap();
        let index = serde_json::to_vec(&serde_json::json!({
            "metadata": {"total_size": gamma_bytes+embedding_bytes},
            "weight_map": {"gamma":"model.safetensors","embedding":"model.safetensors"},
        }))
        .unwrap();
        Self {
            directory,
            file,
            index,
        }
    }
    fn source(&self, host: &TransferAdmission) -> VerifiedTensorSource {
        let shard = ExpectedSourceShard::new(
            "model.safetensors".into(),
            Artifact::from_file(
                File::open(self.directory.join("model.safetensors")).unwrap(),
                Path::new("model.safetensors"),
            )
            .unwrap(),
            self.file.len() as u64,
            sha(&self.file),
        )
        .unwrap();
        SourceWeights::prepare_verified_windows(
            &self.index,
            &sha(&self.index),
            vec![shard],
            WindowOpenLimits {
                max_source_bytes: 1 << 20,
                max_metadata_bytes: META,
                max_shards: 1,
                max_tensors: 2,
                scan_chunk_bytes: 4096,
            },
            host,
        )
        .unwrap()
        .open()
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}
fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn host() -> TransferAdmission {
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "cpu-rms-region-fixture").unwrap();
    arbiter
        .register(resource.clone(), 64 * 1024 * 1024)
        .unwrap();
    TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("synthetic-source", "region").unwrap(),
    }
}
fn program(
    source: &VerifiedTensorSource,
    numerical: NumericalContract,
    epsilon: f32,
) -> ModelProgram<VerifiedTensorSource> {
    let geometry =
        SourcePlanGeometry::new(source.source_identity(), VOCABULARY, CONTEXT, ROWS).unwrap();
    let mut builder = PlanBuilder::new_source_template_with_contract(
        geometry,
        vec![StateSlot::Kv(KvDomain(0))],
        numerical,
    )
    .unwrap();
    let matrix = SourceTensor {
        source: source.source_identity(),
        name: "embedding".into(),
        kind: StoredTensorEncoding::Scalar(ScalarDType::Bf16),
        axes: MatrixAxes::OutputInput,
        columns: WIDTH,
        rows: VOCABULARY,
    };
    let template = |kind, rows, matrices, parameters| {
        SourceOperatorTemplate::new(geometry, rows, kind, numerical, matrices, parameters).unwrap()
    };
    let embedding = builder
        .record_source_template(
            "embedding",
            &template(
                SourceOperatorKind::EmbeddingRows,
                SourceRowSelection::AllActive,
                vec![matrix.clone()],
                vec![],
            ),
            &[],
        )
        .unwrap()[0];
    let normalized = builder
        .record_source_template(
            "rms",
            &template(
                SourceOperatorKind::Rms(SourceRmsGeometry {
                    width: WIDTH,
                    epsilon,
                    gamma: SourceGamma::OnePlus,
                }),
                SourceRowSelection::AllActive,
                vec![],
                vec![source.parameter("gamma").unwrap().source_parameter()],
            ),
            &[embedding],
        )
        .unwrap()[0];
    // A whole forward recording requires an explicit state transition. It
    // remains outside the selected stateless RMS region.
    builder
        .record_source_template(
            "append",
            &template(
                SourceOperatorKind::KvAppend {
                    domain: KvDomain(0),
                    key_width: WIDTH,
                    packed_value: TensorView {
                        offset: 0,
                        rows: ROWS,
                        width: WIDTH,
                        row_stride: WIDTH,
                    },
                },
                SourceRowSelection::AllActive,
                vec![],
                vec![],
            ),
            &[normalized, normalized],
        )
        .unwrap();
    let head = builder
        .record_source_template(
            "head",
            &template(
                SourceOperatorKind::Projection { selected_row: None },
                SourceRowSelection::LastActive,
                vec![matrix],
                vec![],
            ),
            &[normalized],
        )
        .unwrap()[0];
    ModelProgram::from_recorded(
        source.clone(),
        Arc::new(builder.finish_source_template(head).unwrap()),
    )
    .unwrap()
}
fn invocation(
    program: &ModelProgram<VerifiedTensorSource>,
    rows: usize,
) -> zerogravity_core::semantic::BoundInvocation {
    program
        .program()
        .bind_invocation(
            InvocationInput::new(
                TextCallGeometry::new(program.source().source_identity(), VOCABULARY, CONTEXT)
                    .unwrap(),
                0,
                vec![1; rows].into(),
                true,
            )
            .unwrap(),
        )
        .unwrap()
}
fn output_bytes(host: &TransferAdmission) -> u64 {
    host.arbiter
        .snapshot(&host.resource)
        .unwrap()
        .per_class
        .get(&AllocationClass::Output)
        .copied()
        .unwrap_or(0)
}

#[test]
fn actual_rms_region_matches_primitive_and_retains_only_original_output_charge() {
    let fixture = Fixture::new();
    let host = host();
    let source = fixture.source(&host);
    let original = program(&source, NUMERICAL, 1e-6);
    let prepared = CpuRmsProvider
        .prepare_region_blocking(original.closed_region(1..2).unwrap())
        .unwrap();
    assert!(Arc::ptr_eq(
        prepared.contract().model().program(),
        original.program()
    ));
    assert!(source.same_issuer(prepared.contract().model().source()));
    assert_eq!(prepared.contract().selected(), SELECTED);
    assert_eq!(prepared.contract().supported_rows(), 1..=ROWS);
    assert_eq!(output_bytes(&host), 0);
    let (output_bound, scratch_bound) = prepared.max_host_buffer_bytes().unwrap();
    assert!(output_bound > 0 && scratch_bound > output_bound);
    assert!(output_bound + scratch_bound <= 32 * 1024 * 1024);
    for rows in [1, 3, 64] {
        let invocation = invocation(&original, rows);
        let call = invocation.call(InvocationPhase::Prefill).unwrap();
        let input: Vec<_> = (0..WIDTH * rows)
            .map(|i| f32::from_bits(0x3f00_0000 + ((i % 16) as u32) * 0x1_0000))
            .collect();
        let gamma = source.parameter("gamma").unwrap();
        let window = source.read_parameter(&gamma, 0..WIDTH).unwrap();
        let expected = crate::numerics::torch_cpu::norm::zero_centered_rms(
            source.source_identity(),
            SourceTensorRef {
                kind: gamma.tensor().kind,
                shape: &gamma.tensor().shape,
                packed_bytes: window.as_slice(),
            },
            &input,
            WIDTH,
        )
        .unwrap()
        .into_output_bf16();
        drop(window);
        let result = prepared.execute(call, &input).unwrap();
        assert_eq!(
            result
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(result.source_identity(), source.source_identity());
        assert_eq!(
            result.value(),
            prepared.contract().model().region().outputs()[0].value
        );
        assert_eq!(result.rows(), rows);
        assert!(output_bytes(&host) >= (input.len() * 4) as u64);
        drop(result);
        assert_eq!(output_bytes(&host), 0);
    }
    drop((prepared, original, source));
    assert_eq!(host.arbiter.snapshot(&host.resource).unwrap().reserved, 0);
}

#[test]
fn wrong_plan_shape_precision_mapping_and_capacity_refuse_without_effects() {
    let fixture = Fixture::new();
    let host = host();
    let source = fixture.source(&host);
    let original = program(&source, NUMERICAL, 1e-6);
    let prepared = CpuRmsProvider
        .prepare_region_blocking(original.closed_region(1..2).unwrap())
        .unwrap();
    let other = program(&source, NUMERICAL, 1e-6);
    let foreign_call = invocation(&other, 1);
    assert!(
        prepared
            .execute(
                foreign_call.call(InvocationPhase::Prefill).unwrap(),
                &[1.; WIDTH]
            )
            .is_err()
    );
    let current = invocation(&original, 1);
    let call = current.call(InvocationPhase::Prefill).unwrap();
    assert!(prepared.execute(call, &[1.; WIDTH - 1]).is_err());
    let mut bad = vec![1.; WIDTH];
    bad[0] = 1.00001;
    assert!(prepared.execute(call, &bad).is_err());
    bad[0] = f32::NAN;
    assert!(prepared.execute(call, &bad).is_err());
    assert!(prepared.contract().bind_observed(call).is_err());
    assert!(
        CpuRmsProvider
            .prepare_region_blocking(original.closed_region(0..1).unwrap())
            .is_err()
    );
    assert!(
        CpuRmsProvider
            .prepare_region_blocking(original.closed_region(2..3).unwrap())
            .is_err()
    );
    let wrong_profile = program(&source, NumericalContract::CudaSm86Bf16ReferenceV1, 1e-6);
    assert!(
        CpuRmsProvider
            .prepare_region_blocking(wrong_profile.closed_region(1..2).unwrap())
            .is_err()
    );
    let wrong_epsilon = program(&source, NUMERICAL, 1e-5);
    assert!(
        CpuRmsProvider
            .prepare_region_blocking(wrong_epsilon.closed_region(1..2).unwrap())
            .is_err()
    );
    let whole =
        RegionExecutionProvider::prepare(&CpuRmsProvider, program(&source, NUMERICAL, 1e-6));
    let mut whole = std::pin::pin!(whole);
    let whole = std::future::Future::poll(
        whole.as_mut(),
        &mut std::task::Context::from_waker(std::task::Waker::noop()),
    );
    assert!(matches!(
        whole,
        std::task::Poll::Ready(Err(Error::Unsupported(_)))
    ));
    let before = host.arbiter.snapshot(&host.resource).unwrap().reserved;
    let blocked = host
        .arbiter
        .admit(
            &host.resource,
            ResourceOwner::new("blocker", "scratch").unwrap(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: host.arbiter.snapshot(&host.resource).unwrap().remaining,
            }],
        )
        .unwrap();
    assert!(prepared.execute(call, &[1.; WIDTH]).is_err());
    drop(blocked);
    assert_eq!(
        host.arbiter.snapshot(&host.resource).unwrap().reserved,
        before
    );
    let result = prepared.execute(call, &[1.; WIDTH]).unwrap();
    drop(result);
    assert_eq!(output_bytes(&host), 0);
}
